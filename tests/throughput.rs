//! Throughput guarantee: chunked feeding sustains >= 80% of whole-buffer
//! throughput on a single core. Ignored by default (timing-sensitive);
//! run explicitly in release mode:
//!
//!   cargo test --release --test throughput -- --ignored --nocapture

mod common;

use common::*;
use jsonstream::{Event, Parser};
use std::time::Instant;

fn build_stream(target: usize) -> Vec<u8> {
    let mut rng = Rng(0xBE4C);
    let mut s = String::new();
    while s.len() < target {
        s.push_str(&gen_json(&mut rng, 5, 1));
        s.push('\n');
    }
    s.into_bytes()
}

fn consume(events: &mut Vec<Event>, sink: &mut usize) {
    for e in events.drain(..) {
        *sink += match &e {
            Event::Key(s) | Event::Str(s) | Event::Number(s) => s.len(),
            _ => 1,
        };
    }
}

fn parse_timed(data: &[u8], chunks: &[&[u8]]) -> (f64, usize) {
    let mut best = f64::INFINITY;
    let mut sink_out = 0;
    for _ in 0..3 {
        let mut p = Parser::new();
        let mut events = Vec::new();
        let mut sink = 0usize;
        let t = Instant::now();
        for c in chunks {
            p.feed_into(c, &mut events).unwrap();
            consume(&mut events, &mut sink);
        }
        let mut tail = p.finish().unwrap();
        consume(&mut tail, &mut sink);
        let dt = t.elapsed().as_secs_f64();
        best = best.min(dt);
        sink_out = sink;
    }
    (data.len() as f64 / best / 1e6, sink_out)
}

#[test]
#[ignore]
fn chunked_throughput_within_80_percent_of_whole() {
    let data = build_stream(8 * 1024 * 1024);
    let (whole, sink) = parse_timed(&data, &[&data]);
    println!("whole: {whole:.1} MB/s");

    let mut rng = Rng(99);
    let cases: Vec<(&str, Vec<&[u8]>)> = vec![
        ("64KiB", fixed_chunks(&data, 64 << 10)),
        ("4KiB", fixed_chunks(&data, 4 << 10)),
        ("1KiB", fixed_chunks(&data, 1024)),
        ("1B", fixed_chunks(&data, 1)),
        ("random", random_chunks(&data, &mut rng, 8192)),
        ("burst", burst_chunks(&data, 256 << 10)),
    ];
    for (name, chunks) in cases {
        let (mbps, s) = parse_timed(&data, &chunks);
        let ratio = mbps / whole;
        println!("{name}: {mbps:.1} MB/s ({:.1}% of whole)", 100.0 * ratio);
        assert_eq!(s, sink, "event mismatch for chunking {name}");
        assert!(
            ratio >= 0.80,
            "chunking {name} at {:.1}% of whole-buffer throughput (< 80%)",
            100.0 * ratio
        );
    }
}
