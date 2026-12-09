use resp3_stream::{Event, Options, Parser};
use std::hint::black_box;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkMode {
    Fixed,
    Random,
    OneByte,
}

#[derive(Debug, Clone)]
struct BenchArgs {
    bytes: usize,
    chunk: usize,
    runs: usize,
    mode: ChunkMode,
    check_input_rate_mibs: f64,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            bytes: 64 * 1024 * 1024,
            chunk: 4096,
            runs: 3,
            mode: ChunkMode::Random,
            check_input_rate_mibs: 0.0,
        }
    }
}

fn parse_args() -> BenchArgs {
    let mut args = BenchArgs::default();
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--bytes" => args.bytes = iter.next().unwrap().parse().unwrap(),
            "--chunk" => args.chunk = iter.next().unwrap().parse().unwrap(),
            "--runs" => args.runs = iter.next().unwrap().parse().unwrap(),
            "--mode" => {
                args.mode = match iter.next().unwrap().as_str() {
                    "fixed" => ChunkMode::Fixed,
                    "random" => ChunkMode::Random,
                    "one" => ChunkMode::OneByte,
                    other => panic!("unknown mode {other}"),
                }
            }
            "--check-input-rate-mibs" => {
                args.check_input_rate_mibs = iter.next().unwrap().parse().unwrap()
            }
            "--help" | "-h" => {
                println!("usage: resp3-bench [--bytes N] [--chunk N] [--runs N] [--mode fixed|random|one] [--check-input-rate-mibs R]");
                std::process::exit(0);
            }
            other => panic!("unknown argument {other}"),
        }
    }
    args
}

fn bulk(bytes: &[u8]) -> Vec<u8> {
    let mut frame = format!("${}\r\n", bytes.len()).into_bytes();
    frame.extend_from_slice(bytes);
    frame.extend_from_slice(b"\r\n");
    frame
}

fn simple(text: &str) -> Vec<u8> {
    format!("+{text}\r\n").into_bytes()
}

fn integer(value: i64) -> Vec<u8> {
    format!(":{value}\r\n").into_bytes()
}

fn array(children: &[Vec<u8>]) -> Vec<u8> {
    let mut frame = format!("*{}\r\n", children.len()).into_bytes();
    for child in children {
        frame.extend_from_slice(child);
    }
    frame
}

fn map(entries: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
    let mut frame = format!("%{}\r\n", entries.len()).into_bytes();
    for (key, value) in entries {
        frame.extend_from_slice(key);
        frame.extend_from_slice(value);
    }
    frame
}

fn push(children: &[Vec<u8>]) -> Vec<u8> {
    let mut frame = format!(">{}\r\n", children.len()).into_bytes();
    for child in children {
        frame.extend_from_slice(child);
    }
    frame
}

fn build_template() -> Vec<u8> {
    let large_payload: Vec<u8> = (0..64 * 1024)
        .map(|index| ((index * 17 + (index >> 5)) & 0xff) as u8)
        .collect();
    let mut template = Vec::with_capacity(72 * 1024);
    template.extend_from_slice(&array(&[
        bulk(b"command"),
        bulk(b"SET"),
        bulk(b"bench:key"),
        bulk(&large_payload),
    ]));
    template.extend_from_slice(&push(&[
        bulk(b"invalidate"),
        bulk(b"bench:key"),
        integer(7),
    ]));
    let mut attributed = b"|1\r\n".to_vec();
    attributed.extend_from_slice(&bulk(b"trace-id"));
    attributed.extend_from_slice(&bulk(b"benchmark-trace"));
    attributed.extend_from_slice(&map(&[(simple("status"), integer(200))]));
    template.extend_from_slice(&attributed);
    for index in 0..32 {
        template.extend_from_slice(&array(&[
            integer(index),
            simple(&format!("repeat-{index}")),
            bulk(&[index as u8; 64]),
        ]));
    }
    template
}

fn build_workload(target_bytes: usize) -> Vec<u8> {
    let template = build_template();
    let repeats = target_bytes.div_ceil(template.len()).max(1);
    let mut workload = Vec::with_capacity(repeats * template.len());
    for _ in 0..repeats {
        workload.extend_from_slice(&template);
    }
    workload
}

fn main() {
    let args = parse_args();
    let workload = build_workload(args.bytes);
    let _ = black_box(&workload);
    let total_bytes = workload.len();

    let mut best: Option<Duration> = None;
    let mut result = ParseResult::default();
    for run in 0..args.runs.max(1) {
        let started = Instant::now();
        result = parse_workload(&workload, &args);
        let elapsed = started.elapsed();
        best = Some(best.map_or(elapsed, |current| current.min(elapsed)));
        println!(
            "run {run}: {:.3} ms, {:.1} MiB/s",
            elapsed.as_secs_f64() * 1000.0,
            workload.len() as f64 / elapsed.as_secs_f64() / (1024.0 * 1024.0)
        );
    }

    let elapsed = best.unwrap_or_default();
    let mebibytes = total_bytes as f64 / (1024.0 * 1024.0);
    let throughput_mib_s = mebibytes / elapsed.as_secs_f64();
    println!(
        "bytes={} mode={:?} chunk_cap={} messages={} errors={} best={:.3} ms throughput={:.1} MiB/s ({:.2} GB/s)",
        total_bytes,
        args.mode,
        args.chunk,
        result.messages,
        result.errors,
        elapsed.as_secs_f64() * 1000.0,
        throughput_mib_s,
        throughput_mib_s * 1024.0 * 1024.0 / 1_000_000.0
    );
    if args.check_input_rate_mibs > 0.0 {
        let required = args.check_input_rate_mibs * 4.0;
        if throughput_mib_s < required {
            eprintln!(
                "FAIL: throughput {throughput_mib_s:.1} MiB/s < 4x input rate {required:.1} MiB/s"
            );
            std::process::exit(1);
        }
        println!(
            "PASS: throughput is at least 4x {:.1} MiB/s input rate",
            args.check_input_rate_mibs
        );
    }
}

#[derive(Debug, Default)]
struct ParseResult {
    messages: u64,
    errors: u64,
    checksum: u64,
}

fn parse_workload(data: &[u8], args: &BenchArgs) -> ParseResult {
    let mut parser = Parser::with_options(Options::default());
    let mut result = ParseResult::default();
    let mut position = 0usize;
    let mut rng = 0x9e37_79b9u32;

    while position < data.len() {
        let remaining = data.len() - position;
        let size = match args.mode {
            ChunkMode::OneByte => 1,
            ChunkMode::Fixed => args.chunk.min(remaining).max(1),
            ChunkMode::Random => {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let maximum = args.chunk.min(remaining).max(1);
                1 + (rng as usize % maximum)
            }
        };
        let end = position + size;
        let report = parser.feed(&data[position..end]);
        for event in report.events {
            match event {
                Event::Message(message) => {
                    result.messages += 1;
                    result.checksum = result
                        .checksum
                        .wrapping_add(message.start_offset)
                        .wrapping_add(message.end_offset);
                    if let Some(bytes) = message.value.as_bytes() {
                        if let Some(first) = bytes.first() {
                            result.checksum ^= u64::from(*first);
                        }
                    }
                    black_box(&message.value);
                }
                Event::Error(error) => {
                    result.errors += 1;
                    eprintln!("unexpected benchmark error: {error}");
                }
            }
        }
        position = end;
    }

    parser
        .finish()
        .expect("benchmark workload must be complete");
    black_box(result.checksum);
    result
}
