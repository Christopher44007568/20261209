//! 并发正确性测试：多线程获取 / 释放 / 扩容交错时，
//! 任何时刻同一个槽位不得被分配给两个持有者。

use fixed_pool::FixedPool;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Default)]
struct Obj {
    payload: [u64; 8],
}

/// 用位图声明槽位占用：若某槽位已被占用则检测到重复分配。
struct ClaimSet {
    bits: Vec<AtomicU64>,
}

impl ClaimSet {
    fn new(capacity: usize) -> Self {
        Self {
            bits: (0..capacity.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
        }
    }

    /// 返回 false 表示该槽位已被他人持有（重复分配）。
    fn claim(&self, idx: usize) -> bool {
        let word = &self.bits[idx / 64];
        let mask = 1u64 << (idx % 64);
        loop {
            let cur = word.load(Ordering::Acquire);
            if cur & mask != 0 {
                return false;
            }
            if word
                .compare_exchange_weak(cur, cur | mask, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return true;
            }
        }
    }

    fn release(&self, idx: usize) {
        let word = &self.bits[idx / 64];
        word.fetch_and(!(1u64 << (idx % 64)), Ordering::AcqRel);
    }
}

#[test]
fn no_duplicate_allocation_under_concurrency() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 2_000;
    const BATCH: usize = 32; // 每线程同时持有的句柄数
    const SEG_CAP: usize = 64; // 小段，强制频繁扩容

    let pool = Arc::new(FixedPool::<Obj>::with_segment_cap(SEG_CAP, SEG_CAP));
    // 位图容量覆盖：峰值在用 + 一次扩容余量。
    let max_slots = THREADS * BATCH + SEG_CAP * 4;
    let claims = Arc::new(ClaimSet::new(max_slots));
    let violation = Arc::new(AtomicBool::new(false));

    std::thread::scope(|s| {
        for _ in 0..THREADS {
            let pool = &pool;
            let claims = &claims;
            let violation = &violation;
            s.spawn(move || {
                let mut held = Vec::with_capacity(BATCH);
                for round in 0..ROUNDS {
                    let h = pool.acquire();
                    let idx = h.index();
                    assert!(idx < max_slots, "下标越界: {idx}");
                    if !claims.claim(idx) {
                        violation.store(true, Ordering::Release);
                    }
                    // 写入独占数据，验证没有别名。
                    let mut h = h;
                    h.payload[0] = (idx as u64) << 32 | round as u64;
                    held.push(h);
                    if held.len() == BATCH {
                        for h in held.drain(..) {
                            let idx = h.index();
                            assert_eq!((h.payload[0] >> 32) as usize, idx, "数据被串改");
                            claims.release(idx);
                            drop(h);
                        }
                    }
                }
                for h in held.drain(..) {
                    let idx = h.index();
                    claims.release(idx);
                    drop(h);
                }
            });
        }
    });

    assert!(
        !violation.load(Ordering::Acquire),
        "检测到重复分配：同一槽位被多个持有者同时占用"
    );
    assert_eq!(pool.in_use(), 0, "所有句柄应已归还");
    assert_eq!(
        pool.free_count(),
        pool.capacity(),
        "归还后空闲槽位应等于总容量（无泄漏、无重复入栈）"
    );
}

#[test]
fn growth_preserves_uniqueness() {
    // 初始为空池，全部容量来自并发扩容。
    let pool = Arc::new(FixedPool::<Obj>::with_segment_cap(0, 128));
    let claims = Arc::new(ClaimSet::new(128 * 32));
    let violation = Arc::new(AtomicBool::new(false));

    std::thread::scope(|s| {
        for _ in 0..4 {
            let pool = &pool;
            let claims = &claims;
            let violation = &violation;
            s.spawn(move || {
                for _ in 0..500 {
                    let h = pool.acquire();
                    if !claims.claim(h.index()) {
                        violation.store(true, Ordering::Release);
                    }
                    let idx = h.index();
                    claims.release(idx);
                    drop(h);
                }
            });
        }
    });

    assert!(!violation.load(Ordering::Acquire), "扩容期间出现重复分配");
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.free_count(), pool.capacity());
}

#[test]
fn try_acquire_never_grows() {
    let pool = FixedPool::<Obj>::with_segment_cap(64, 64);
    let cap = pool.capacity();
    let mut held: Vec<_> = (0..cap).map(|_| pool.try_acquire().unwrap()).collect();
    assert!(
        pool.try_acquire().is_none(),
        "容量耗尽后 try_acquire 应返回 None"
    );
    assert_eq!(pool.capacity(), cap, "try_acquire 不应触发扩容");
    held.clear();
    assert_eq!(pool.free_count(), cap);
}
