use std::time::Instant;

use yaml_stream::{parse_str_with_stats, MAX_ACTIVE_DOCUMENTS};

fn main() {
    let megabytes = std::env::args()
        .nth(1)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(64);

    run_blob_workload(megabytes);
    run_record_workload(megabytes.min(16));
}

fn run_blob_workload(megabytes: usize) {
    let mut source = String::with_capacity(megabytes * 1_000_000 + 128);
    let payload = "x".repeat(4_000);
    let mut index = 0usize;
    while source.len() < megabytes * 1_000_000 {
        source.push_str("---\nid: ");
        source.push_str(&index.to_string());
        source.push_str("\nblob: |\n  ");
        source.push_str(&payload);
        source.push('\n');
        index += 1;
    }
    report("bulk-scalar", &source);
}

fn run_record_workload(megabytes: usize) {
    let mut source = String::with_capacity(megabytes * 1_000_000 + 128);
    let mut index = 0usize;
    while source.len() < megabytes * 1_000_000 {
        source.push_str("---\nservice: api-");
        source.push_str(&index.to_string());
        source.push_str("\nitems:\n  - alpha\n  - beta\n  - gamma\n");
        index += 1;
    }
    report("small-records", &source);
}

fn report(label: &str, source: &str) {
    let started = Instant::now();
    let (documents, stats) = parse_str_with_stats(source).unwrap();
    let elapsed = started.elapsed();
    println!(
        "{label}: {} documents, {} bytes, {} workers, max active {}, {:.1} MB/s ({:?})",
        documents.len(),
        stats.input_bytes,
        stats.workers,
        stats.max_active_documents,
        source.len() as f64 / elapsed.as_secs_f64() / 1_000_000.0,
        stats.elapsed
    );
    assert!(stats.max_active_documents <= MAX_ACTIVE_DOCUMENTS);
    assert_eq!(stats.documents, documents.len());
}
