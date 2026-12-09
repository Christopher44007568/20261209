use rust_rollsum::{RollingHash, DEFAULT_SEED};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn fill_bytes(len: usize) -> Vec<u8> {
    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut data = vec![0u8; len];
    for chunk in data.chunks_mut(8) {
        let value = splitmix(&mut state).to_le_bytes();
        chunk.copy_from_slice(&value[..chunk.len()]);
    }
    data
}

fn argument(name: &str, default: usize) -> usize {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == name {
            return args
                .next()
                .and_then(|value| value.parse().ok())
                .unwrap_or(default);
        }
    }
    default
}

fn main() {
    let bytes = argument("--bytes", 256 * 1024 * 1024);
    let passes = argument("--passes", 5).max(1);
    let threshold = 1.5e9f64;
    let data = fill_bytes(bytes);

    let mut hasher = RollingHash::new(DEFAULT_SEED);
    let mut expected = None;
    let mut total = Duration::ZERO;
    let mut slowest = f64::INFINITY;

    for pass in 0..passes {
        hasher.reset();
        let started = Instant::now();
        hasher.update(black_box(&data));
        let elapsed = started.elapsed();
        let digest = black_box(hasher.digest());
        total += elapsed;
        let rate = bytes as f64 / elapsed.as_secs_f64();
        slowest = slowest.min(rate);
        let seconds = elapsed.as_secs_f64();
        println!(
            "pass {:>2}: {:>8.1} MB/s  digest={digest:#018x}  elapsed={seconds:.3}s",
            pass + 1,
            rate / 1e6
        );
        match expected {
            Some(value) if value != digest => {
                eprintln!("hash drift detected: expected {value:#018x}, got {digest:#018x}");
                std::process::exit(1);
            }
            None => expected = Some(digest),
            _ => {}
        }
    }

    let average = (bytes as f64 * passes as f64) / total.as_secs_f64();
    println!(
        "bytes={bytes} avg={:.1} MB/s slowest={:.1} MB/s minimum={:.1} MB/s",
        average / 1e6,
        slowest / 1e6,
        threshold / 1e6
    );

    if slowest < threshold {
        eprintln!(
            "throughput gate failed: {:.1} MB/s < {:.1} MB/s",
            slowest / 1e6,
            threshold / 1e6
        );
        std::process::exit(1);
    }
}
