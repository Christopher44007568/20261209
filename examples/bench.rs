//! Throughput benchmark: chunked feeding vs. whole-buffer processing.
//!
//! Run with: cargo run --release --example bench

use jsonstream::{Event, Parser};
use std::time::Instant;

/// Build a deterministic, representative JSON document of ~`target` bytes:
/// an array of objects mixing strings (with escapes and UTF-8), numbers,
/// booleans, nulls and nesting.
fn build_doc(target: usize) -> Vec<u8> {
    let mut s = String::with_capacity(target + 1024);
    s.push('[');
    let mut i = 0u64;
    while s.len() < target {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"id\":{},\"name\":\"user-{}-é中\\u0041\",\"active\":{},\"score\":{}.{}e{},\"tags\":[\"alpha\",\"beta\\n\",\"𝄞\"],\"addr\":{{\"zip\":\"{:05}\",\"geo\":[{}.{}]}}}}",
            i,
            i % 997,
            i.is_multiple_of(2),
            i % 13,
            (i * 7) % 1_000_000,
            i % 5,
            i % 100_000,
            i % 89,
            (i * 31) % 9973,
        ));
        i += 1;
    }
    s.push(']');
    s.into_bytes()
}

fn sink(events: &mut Vec<Event>, consumed: &mut usize) {
    for e in events.drain(..) {
        // Touch the payload so nothing is optimized away.
        *consumed += match &e {
            Event::Key(s) | Event::Str(s) | Event::Number(s) => s.len(),
            _ => 1,
        };
    }
}

/// Parse `data` in chunks of `chunk` bytes; returns events consumed.
fn run(data: &[u8], chunk: usize) -> usize {
    let mut p = Parser::new();
    let mut events: Vec<Event> = Vec::new();
    let mut consumed = 0usize;
    for c in data.chunks(chunk.max(1)) {
        p.feed_into(c, &mut events).unwrap();
        sink(&mut events, &mut consumed);
    }
    let mut tail = p.finish().unwrap();
    sink(&mut tail, &mut consumed);
    consumed
}

/// Burst pattern: alternate 1-byte and 256 KiB chunks.
fn run_burst(data: &[u8]) -> usize {
    let mut p = Parser::new();
    let mut events: Vec<Event> = Vec::new();
    let mut consumed = 0usize;
    let mut i = 0;
    let mut small = true;
    while i < data.len() {
        let n = if small { 1 } else { 256 * 1024 }.min(data.len() - i);
        p.feed_into(&data[i..i + n], &mut events).unwrap();
        sink(&mut events, &mut consumed);
        i += n;
        small = !small;
    }
    p.finish().unwrap();
    consumed
}

fn bench<F: Fn() -> usize>(label: &str, bytes: usize, f: F) -> (f64, usize) {
    // warmup
    let sink = f();
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        let s = f();
        let dt = t.elapsed().as_secs_f64();
        assert_eq!(s, sink, "event sink mismatch for {label}");
        best = best.min(dt);
    }
    let mbps = bytes as f64 / best / 1e6;
    (mbps, sink)
}

fn main() {
    let mib: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(32);
    let data = build_doc(mib * 1024 * 1024);
    let n = data.len();
    println!("document: {:.1} MiB", n as f64 / 1048576.0);

    let (whole, sink) = bench("whole", n, || run(&data, n));
    println!("{:<12} {:>10.1} MB/s   (reference, 100%)", "whole", whole);

    for chunk in [1 << 20, 64 << 10, 16 << 10, 4 << 10, 1024, 256, 64, 1] {
        let (mbps, _) = bench(&format!("{chunk}B"), n, || run(&data, chunk));
        println!(
            "{:<12} {:>10.1} MB/s   ({:.1}% of whole)",
            format!("{chunk}B"),
            mbps,
            100.0 * mbps / whole
        );
    }
    let (mbps, _) = bench("burst", n, || run_burst(&data));
    println!(
        "{:<12} {:>10.1} MB/s   ({:.1}% of whole)",
        "burst",
        mbps,
        100.0 * mbps / whole
    );
    println!("event sink: {sink}");
}
