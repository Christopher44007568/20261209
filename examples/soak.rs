//! Memory-stability soak: parse an endless JSON stream and monitor RSS.
//!
//! Usage: cargo run --release --example soak -- [seconds] [chunk_bytes]
//! For the 6-hour run: cargo run --release --example soak -- 21600
//!
//! Exits non-zero if RSS grows more than 8 MiB above the post-warmup
//! baseline at any sample.

use jsonstream::{Event, Parser};
use std::time::{Duration, Instant};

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

/// One reusable ~64 KiB JSON document; fed repeatedly as a stream of
/// top-level values (the parser accepts concatenated documents).
fn build_doc() -> Vec<u8> {
    let mut s = String::new();
    let mut i = 0u64;
    while s.len() < 64 * 1024 {
        s.push_str(&format!(
            "{{\"id\":{},\"name\":\"user-{}-é中\",\"ok\":{},\"v\":{}.{}e{},\"t\":[\"a\",\"b\\n\",\"𝄞\"]}}\n",
            i,
            i % 997,
            i.is_multiple_of(2),
            i % 13,
            (i * 7) % 1_000_000,
            i % 5,
        ));
        i += 1;
    }
    s.into_bytes()
}

fn main() {
    let secs: u64 = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(600);
    let chunk: usize = std::env::args()
        .nth(2)
        .and_then(|a| a.parse().ok())
        .unwrap_or(4096);

    let doc = build_doc();
    let mut p = Parser::new();
    let mut events: Vec<Event> = Vec::new();
    let mut consumed = 0u64;
    let mut fed = 0u64;

    let start = Instant::now();
    let warmup = Duration::from_secs((secs / 10).clamp(5, 60));
    let mut baseline = 0u64;
    let mut max_growth = 0i64;
    let mut next_sample = Duration::ZERO;

    println!("soak: {}s, chunk={}B, doc={}B", secs, chunk, doc.len());
    println!(
        "{:>8} {:>12} {:>12} {:>12}",
        "t(s)", "fed(MB)", "rss(MB)", "growth(KB)"
    );

    while start.elapsed() < Duration::from_secs(secs) {
        for c in doc.chunks(chunk) {
            p.feed_into(c, &mut events).unwrap();
            for e in events.drain(..) {
                consumed += match &e {
                    Event::Key(s) | Event::Str(s) | Event::Number(s) => s.len() as u64,
                    _ => 1,
                };
            }
            fed += c.len() as u64;
        }
        let t = start.elapsed();
        if t >= next_sample {
            next_sample = t + Duration::from_secs(5);
            let rss = rss_bytes();
            if t >= warmup {
                if baseline == 0 {
                    baseline = rss;
                    println!("(baseline set after {:?} warmup)", warmup);
                }
                let growth = rss as i64 - baseline as i64;
                max_growth = max_growth.max(growth);
                println!(
                    "{:>8.0} {:>12.0} {:>12.1} {:>12}",
                    t.as_secs_f64(),
                    fed as f64 / 1e6,
                    rss as f64 / 1048576.0,
                    growth / 1024
                );
            }
        }
    }

    println!(
        "done: fed {:.1} MB, sink {}, max RSS growth after warmup: {} KiB",
        fed as f64 / 1e6,
        consumed,
        max_growth / 1024
    );
    if max_growth > 8 * 1024 * 1024 {
        eprintln!("FAIL: RSS grew more than 8 MiB after warmup");
        std::process::exit(1);
    }
    println!("PASS: memory stable");
}
