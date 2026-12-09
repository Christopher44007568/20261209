//! Throughput benchmark: streaming event decoder vs. baseline DOM parser.
//!
//! Run with: cargo run --release --bin bench
use std::time::Instant;

use cbor_stream::baseline;
use cbor_stream::Decoder;

/// Deterministic xorshift for reproducible corpora.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// One mixed record: definite map with scalars, an indefinite array of
/// ints, an indefinite text string, and a nested definite array.
fn emit_record(buf: &mut Vec<u8>, rng: &mut Rng, i: u64) {
    buf.push(0xa5); // map(5)
    buf.extend_from_slice(b"\x62id");
    buf.push(0x1b);
    buf.extend_from_slice(&i.to_be_bytes());
    buf.extend_from_slice(b"\x64name");
    buf.push(0x68); // text(8)
    buf.extend_from_slice(b"user-000");
    buf.extend_from_slice(b"\x63seq");
    buf.push(0x9f); // [_ ... ]
    for _ in 0..8 {
        let v = rng.next();
        buf.push(0x1b);
        buf.extend_from_slice(&v.to_be_bytes());
    }
    buf.push(0xff);
    buf.extend_from_slice(b"\x64desc");
    buf.push(0x7f); // (_ ... )
    for _ in 0..4 {
        buf.push(0x65); // text(5)
        buf.extend_from_slice(b"chunk");
    }
    buf.push(0xff);
    buf.extend_from_slice(b"\x65extra");
    buf.push(0x84); // array(4)
    buf.extend_from_slice(&[0xf5, 0xf6, 0xfa]);
    buf.extend_from_slice(&3.5f32.to_be_bytes());
    buf.push(0x20); // -1
}

fn corpus(n: usize) -> Vec<u8> {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    let mut buf = Vec::with_capacity(n * 128);
    for i in 0..n as u64 {
        emit_record(&mut buf, &mut rng, i);
    }
    buf
}

fn bench_baseline(data: &[u8]) -> (usize, f64) {
    let start = Instant::now();
    let values = baseline::parse_stream(data).expect("baseline parse");
    let secs = start.elapsed().as_secs_f64();
    (values.len(), secs)
}

fn bench_streaming(data: &[u8]) -> (usize, f64) {
    let start = Instant::now();
    let mut dec = Decoder::new();
    let mut events = 0usize;
    let mut slice = data;
    while let Some(ev) = dec.next(&mut slice).expect("decode") {
        events += 1;
        std::hint::black_box(&ev);
    }
    dec.finish().expect("finish");
    let secs = start.elapsed().as_secs_f64();
    (events, secs)
}

fn main() {
    let records: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);
    let data = corpus(records);
    let mib = data.len() as f64 / (1024.0 * 1024.0);
    println!(
        "corpus: {records} records, {:.1} MiB, {} bytes",
        mib,
        data.len()
    );

    // Warm up both paths once.
    bench_baseline(&data);
    bench_streaming(&data);

    let mut base_best = f64::MAX;
    let mut stream_best = f64::MAX;
    for _ in 0..5 {
        let (_, t) = bench_baseline(&data);
        base_best = base_best.min(t);
        let (_, t) = bench_streaming(&data);
        stream_best = stream_best.min(t);
    }

    let base_mbs = mib / base_best;
    let stream_mbs = mib / stream_best;
    let ratio = base_best / stream_best;
    println!("baseline DOM parser : {base_mbs:8.1} MiB/s  (best {base_best:.3}s)");
    println!("streaming decoder   : {stream_mbs:8.1} MiB/s  (best {stream_best:.3}s)");
    println!("speedup             : {ratio:.2}x");
    if ratio >= 1.5 {
        println!("PASS: streaming throughput >= 1.5x baseline");
    } else {
        println!("FAIL: streaming throughput below 1.5x baseline");
        std::process::exit(1);
    }
}
