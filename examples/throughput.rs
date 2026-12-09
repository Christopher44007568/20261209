//! Throughput benchmark: parses a stream of length-prefixed messages and
//! compares parse rate against the simulated input (arrival) rate.
//!
//! Usage: cargo run --release --example throughput -- --total-mib 512

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use lpparse::Parser;

const PAYLOAD_LEN: usize = 1024;
const CHUNK_BYTES: usize = 64 * 1024;
const MESSAGE_LIMIT: u64 = 1 << 20;
const REQUIRED_SPEEDUP: f64 = 4.0;

/// Counting allocator tracking live bytes and peak live bytes.
struct Counting {
    inner: System,
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl Counting {
    const fn new() -> Self {
        Counting {
            inner: System,
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }
    fn reset(&self) {
        self.live.store(0, Ordering::SeqCst);
        self.peak.store(0, Ordering::SeqCst);
    }
    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = self.inner.alloc(layout);
        if !ptr.is_null() {
            let live = self.live.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            self.peak.fetch_max(live, Ordering::SeqCst);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.live.fetch_sub(layout.size(), Ordering::SeqCst);
        self.inner.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOC: Counting = Counting::new();

fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            return;
        }
    }
}

fn arg_value(name: &str, default: usize) -> usize {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == name {
            return args.next().and_then(|v| v.parse().ok()).unwrap_or(default);
        }
    }
    default
}

fn main() {
    let total_mib = arg_value("--total-mib", 512);
    let total_bytes = total_mib * 1024 * 1024 + 4; // +4: unaligned tail

    // Build the input stream: consecutive varint-len + payload messages,
    // filled byte by byte the way a producer would serialize them.
    // The build rate is the input (arrival) rate the parser must outpace.
    let build_start = Instant::now();
    let mut stream = Vec::with_capacity(total_bytes + 16);
    let mut messages = 0usize;
    while stream.len() < total_bytes {
        encode_varint(PAYLOAD_LEN as u64, &mut stream);
        let base = stream.len();
        stream.resize(base + PAYLOAD_LEN, 0);
        for i in 0..PAYLOAD_LEN {
            stream[base + i] = (base.wrapping_add(i) & 0xff) as u8;
        }
        messages += 1;
    }
    let build_secs = build_start.elapsed().as_secs_f64();
    let total_bytes = stream.len();

    // Parse rate: feed the stream to the parser in CHUNK_BYTES pieces.
    ALLOC.reset();
    let mut parser = Parser::new(MESSAGE_LIMIT);
    let mut committed = 0usize;
    let mut checksum = 0u64;
    let parse_start = Instant::now();
    let mut pos = 0;
    while pos < stream.len() {
        let end = (pos + CHUNK_BYTES).min(stream.len());
        parser
            .feed(&stream[pos..end], &mut |m: &[u8]| {
                committed += 1;
                checksum = checksum.wrapping_add(m[0] as u64 + m[m.len() - 1] as u64);
                
            })
            .expect("parse failed");
        pos = end;
    }
    parser.finish().expect("truncated stream");
    let parse_secs = parse_start.elapsed().as_secs_f64();
    let parse_peak = ALLOC.peak();
    black_box(checksum);
    assert_eq!(committed, messages, "each message committed exactly once");

    let mib = total_bytes as f64 / (1024.0 * 1024.0);
    let input_rate = mib / build_secs;
    let parse_rate = mib / parse_secs;
    let speedup = parse_rate / input_rate;
    let state_capacity = parser.state_capacity();
    let limit_ok = parse_peak <= MESSAGE_LIMIT as usize
        && state_capacity <= MESSAGE_LIMIT as usize;
    let pass = speedup >= REQUIRED_SPEEDUP && limit_ok;

    println!("{{");
    println!("  \"workload\": {{");
    println!("    \"total_bytes\": {total_bytes},");
    println!("    \"payload_len\": {PAYLOAD_LEN},");
    println!("    \"chunk_bytes\": {CHUNK_BYTES},");
    println!("    \"message_limit\": {MESSAGE_LIMIT},");
    println!("    \"messages\": {messages}");
    println!("  }},");
    println!("  \"throughput\": {{");
    println!("    \"input_rate_mib_s\": {input_rate:.2},");
    println!("    \"parse_rate_mib_s\": {parse_rate:.2},");
    println!("    \"speedup_vs_input\": {speedup:.2},");
    println!("    \"required_speedup\": {REQUIRED_SPEEDUP},");
    println!("    \"build_seconds\": {build_secs:.6},");
    println!("    \"parse_seconds\": {parse_secs:.6}");
    println!("  }},");
    println!("  \"memory\": {{");
    println!("    \"state_capacity_bytes\": {state_capacity},");
    println!("    \"parse_alloc_peak_bytes\": {parse_peak},");
    println!("    \"limit_ok\": {limit_ok}");
    println!("  }},");
    println!("  \"result\": \"{}\"", if pass { "pass" } else { "fail" });
    println!("}}");
    if !pass {
        std::process::exit(1);
    }
}
