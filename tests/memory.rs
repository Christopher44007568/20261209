//! Memory-stability test: RSS must stay bounded while parsing a long
//! stream. Ignored by default; run in release mode:
//!
//!   cargo test --release --test memory -- --ignored --nocapture
//!
//! For the full 6-hour soak, run: cargo run --release --example soak -- 21600

mod common;

use common::*;
use jsonstream::{Event, Parser};

fn rss_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse()
                .unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

#[test]
#[ignore]
fn rss_stable_over_long_stream() {
    // One reusable ~1 MiB document, re-fed as a concatenated stream.
    let mut rng = Rng(0xE5);
    let mut doc = String::new();
    while doc.len() < 1 << 20 {
        doc.push_str(&gen_json(&mut rng, 5, 1));
        doc.push('\n');
    }
    let doc = doc.into_bytes();

    let mut p = Parser::new();
    let mut events: Vec<Event> = Vec::new();
    let mut sink = 0u64;

    fn feed_all(doc: &[u8], p: &mut Parser, events: &mut Vec<Event>, sink: &mut u64) {
        for c in doc.chunks(4096) {
            p.feed_into(c, events).unwrap();
            for e in events.drain(..) {
                *sink += match &e {
                    Event::Key(s) | Event::Str(s) | Event::Number(s) => s.len() as u64,
                    _ => 1,
                };
            }
        }
    }

    // Warmup: let all buffers reach steady-state capacity.
    for _ in 0..8 {
        feed_all(&doc, &mut p, &mut events, &mut sink);
    }
    let baseline = rss_bytes();
    let mut max_rss = baseline;

    // ~256 MiB more through the same parser instance.
    for _ in 0..256 {
        feed_all(&doc, &mut p, &mut events, &mut sink);
        max_rss = max_rss.max(rss_bytes());
    }

    let growth = max_rss as i64 - baseline as i64;
    println!(
        "baseline {:.1} MiB, max {:.1} MiB, growth {} KiB, sink {}",
        baseline as f64 / 1048576.0,
        max_rss as f64 / 1048576.0,
        growth / 1024,
        sink
    );
    assert!(
        growth < 16 * 1024 * 1024,
        "RSS grew {} KiB over the run",
        growth / 1024
    );
}
