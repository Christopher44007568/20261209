use ordered_message_buffer::{ReorderBuffer, Seq};
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::Instant;

const TOTAL: usize = 100_000;
const BATCH: usize = 1_000;
const LIMIT_50_MS_US: u128 = 50_000;

#[allow(dead_code)]
struct Message {
    seq: Seq,
    payload: [u8; 128],
}

fn main() {
    let mut buffer = ReorderBuffer::<Message>::new(NonZeroUsize::new(TOTAL).unwrap());
    let mut order: Vec<u32> = (0..TOTAL as u32).collect();
    let mut ordered = Vec::with_capacity(BATCH);
    let mut latencies_us = Vec::with_capacity(TOTAL / BATCH);
    let mut emitted = 0usize;

    deterministic_shuffle(&mut order);

    for batch in order.chunks(BATCH) {
        let start = Instant::now();
        for seq in batch {
            let message = Message {
                seq: Seq::from(*seq),
                payload: [0; 128],
            };
            buffer.try_push(message.seq, black_box(message)).unwrap();
        }
        let drained = buffer.drain_into(&mut ordered);
        latencies_us.push(start.elapsed().as_micros());

        for (offset, message) in ordered.iter().enumerate() {
            assert_eq!(message.seq, (emitted + offset) as Seq);
        }
        emitted += drained;
        ordered.clear();
    }

    latencies_us.sort_unstable();
    let p95 = percentile(&latencies_us, 95);
    let p99 = percentile(&latencies_us, 99);
    let max = *latencies_us.last().unwrap();

    assert_eq!(emitted, TOTAL);
    assert_eq!(buffer.expected_seq(), TOTAL as Seq);
    assert!(p95 < LIMIT_50_MS_US, "p95={p95}us");
    assert!(buffer.slot_bytes() < 32 * 1024 * 1024);
    if let Some(peak_rss_kib) = peak_rss_kib() {
        assert!(
            peak_rss_kib < 32 * 1024,
            "process peak RSS {peak_rss_kib} KiB exceeds 32 MiB"
        );
    }

    println!("batches={}", latencies_us.len());
    println!("p95_batch_latency_us={p95}");
    println!("p99_batch_latency_us={p99}");
    println!("max_batch_latency_us={max}");
    println!("fixed_slot_bytes={}", buffer.slot_bytes());
    println!("process_peak_rss_kib={}", peak_rss_kib().unwrap());
}

fn percentile(sorted: &[u128], percent: usize) -> u128 {
    let index = (sorted.len() * percent / 100).min(sorted.len() - 1);
    sorted[index]
}

fn peak_rss_kib() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(value) = line.strip_prefix("VmHWM:") {
            return value.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

fn deterministic_shuffle(values: &mut [u32]) {
    let mut state = 0x0f1e_2d3c_4b5a_6978_u64;

    for index in (1..values.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let swap_index = state as usize % (index + 1);
        values.swap(index, swap_index);
    }
}
