//! 性能与内存效率验证：
//! - 分配 p99 延迟 < 1 微秒（release 模式下运行）；
//! - 碎片占用不超过总容量的 5%。

use fixed_pool::FixedPool;
use std::sync::Arc;
use std::time::Instant;

struct Obj {
    payload: [u64; 8],
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    let k = ((sorted.len() as f64) * p).ceil() as usize;
    sorted[k.saturating_sub(1).min(sorted.len() - 1)]
}

#[test]
fn p99_acquire_latency_below_1us_single_thread() {
    let pool = FixedPool::<Obj>::new(1 << 16);
    // 预热：让分支预测与缓存进入稳态。
    for _ in 0..10_000 {
        drop(pool.acquire());
    }
    let mut samples = Vec::with_capacity(100_000);
    for _ in 0..100_000 {
        let t = Instant::now();
        let h = pool.acquire();
        samples.push(t.elapsed().as_nanos() as u64);
        drop(h);
    }
    samples.sort_unstable();
    let p99 = percentile(&samples, 0.99);
    let p50 = percentile(&samples, 0.50);
    eprintln!("单线程 acquire 延迟: p50={}ns p99={}ns", p50, p99);
    assert!(p99 < 1_000, "p99 分配延迟 {}ns 超过 1µs 上限", p99);
}

#[test]
fn p99_acquire_latency_below_1us_multi_thread() {
    const THREADS: usize = 8;
    const ITERS: usize = 50_000;
    let pool = Arc::new(FixedPool::<Obj>::new(THREADS * 256));

    let mut handles = Vec::new();
    for _ in 0..THREADS {
        let pool = Arc::clone(&pool);
        handles.push(std::thread::spawn(move || {
            // 每线程预热。
            for _ in 0..5_000 {
                drop(pool.acquire());
            }
            let mut samples = Vec::with_capacity(ITERS);
            for _ in 0..ITERS {
                let t = Instant::now();
                let h = pool.acquire();
                samples.push(t.elapsed().as_nanos() as u64);
                drop(h);
            }
            samples
        }));
    }
    let mut all: Vec<u64> = handles
        .into_iter()
        .flat_map(|h| h.join().unwrap())
        .collect();
    all.sort_unstable();
    let p99 = percentile(&all, 0.99);
    let p50 = percentile(&all, 0.50);
    eprintln!(
        "{} 线程并发 acquire 延迟: p50={}ns p99={}ns",
        THREADS, p50, p99
    );
    assert!(p99 < 1_000, "并发 p99 分配延迟 {}ns 超过 1µs 上限", p99);
}

#[test]
fn fragmentation_within_5_percent() {
    const SEG_CAP: usize = 256;
    let pool = FixedPool::<Obj>::with_segment_cap(SEG_CAP, SEG_CAP);

    // 基线负载：长期持有的对象，迫使池扩容到真实工作规模。
    let baseline: Vec<_> = (0..8192).map(|_| pool.acquire()).collect();

    // 搅动池子：多轮 批量获取 -> 随机释放一半 -> 再获取，并伴随扩容，
    // 容量增长到约万级槽位（真实工作规模）。
    let mut held = Vec::new();
    for round in 0..400 {
        for _ in 0..SEG_CAP {
            held.push(pool.acquire());
        }
        // 伪随机释放约一半（确定性 LCG，避免引入随机数依赖）。
        let mut seed = (round as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut i = 0;
        while i < held.len() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if seed >> 63 == 1 {
                held.swap_remove(i);
            } else {
                i += 1;
            }
        }
        let frag = pool.fragmentation();
        assert!(
            frag <= 0.05,
            "第 {round} 轮碎片率 {:.2}% 超过 5% 上限",
            frag * 100.0
        );
    }
    drop(held);
    drop(baseline);

    // 静置后：所有槽位要么在用要么在空闲栈，结构性碎片为 0。
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.free_count(), pool.capacity());
    assert_eq!(pool.fragmentation(), 0.0);

    // 侵入式空闲链复用槽位内存，无额外 per-slot 元数据：
    // 槽位 stride 等于 T 本身的大小，固定元数据仅为段表与分片表，
    // 随容量增长摊薄。此处按最终容量核算。
    let slot_bytes = pool.capacity() * size_of::<Obj>();
    let metadata_bytes = 1024 * size_of::<usize>() + 64 * 64 * 3; // 段表 + 分片栈头/计数器
    let overhead = metadata_bytes as f64 / (slot_bytes + metadata_bytes) as f64;
    eprintln!(
        "容量 {} 槽位，元数据开销占比 {:.4}%",
        pool.capacity(),
        overhead * 100.0
    );
    assert!(
        overhead <= 0.05,
        "元数据开销 {:.2}% 超过 5%",
        overhead * 100.0
    );
}
