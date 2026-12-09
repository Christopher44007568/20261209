//! Native benchmark: generate a large columnar file, then measure scan
//! throughput and peak RSS.
//!
//! Usage: colfilter_bench <path> <rows>
use std::time::Instant;

use colfilter_core::format::{self, ColumnInput, DType};
use colfilter_core::scan::{self, Op, Threshold};

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "/tmp/colfilter_bench.colf".into());
    let rows: usize = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300_000_000);
    let path = std::path::Path::new(&path);

    if !path.exists() {
        println!("generating {rows} rows ...");
        let t = Instant::now();
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut data: Vec<i64> = Vec::with_capacity(rows);
        data.extend((0..rows).map(|_| xorshift(&mut state) as i64));
        let cols = [ColumnInput {
            name: "v",
            dtype: DType::I64,
            data: unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, rows * 8) },
            validity: None,
        }];
        format::write_file(path, rows as u64, &cols)?;
        println!("wrote {:.2} GB in {:.2?}", rows as f64 * 8.0 / 1e9, t.elapsed());
    }

    let file_bytes = std::fs::metadata(path)?.len();
    println!("file size: {:.3} GB", file_bytes as f64 / 1e9);

    let cases: &[(&str, Op, Threshold)] = &[
        ("sel~50%  (v < 0)", Op::Lt, Threshold::Int(0)),
        ("sel~100% (v >= min)", Op::Ge, Threshold::Int(i64::MIN)),
        ("sel~0%   (v < min)", Op::Lt, Threshold::Int(i64::MIN)),
        ("sel~25%  (v < q)", Op::Lt, Threshold::Int(i64::MIN / 2)),
    ];

    for (label, op, thr) in cases {
        let t = Instant::now();
        let out = scan::scan_column(path, "v", *op, *thr, false)?;
        let elapsed = t.elapsed();
        let gbps = out.bytes_scanned as f64 / elapsed.as_secs_f64() / 1e9;
        println!(
            "{label}: count={:>12}  time={:>7.3?}  throughput={:6.2} GB/s  peakRSS={} MB",
            out.count,
            elapsed,
            gbps,
            peak_rss_kb() / 1024
        );
    }

    let t = Instant::now();
    let out = scan::scan_column(path, "v", Op::Lt, Threshold::Int(0), true)?;
    let elapsed = t.elapsed();
    let gbps = out.bytes_scanned as f64 / elapsed.as_secs_f64() / 1e9;
    println!(
        "collect indices @50%: hits={}  time={:.3?}  throughput={:.2} GB/s  peakRSS={} MB",
        out.indices.as_ref().map_or(0, Vec::len),
        elapsed,
        gbps,
        peak_rss_kb() / 1024
    );
    Ok(())
}
