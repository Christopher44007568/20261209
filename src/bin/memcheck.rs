use resp3_stream::{Options, Parser};

const KIB: usize = 1024;
const LIMIT: usize = 128 * KIB;
const DEPTH: usize = 2048;
const BULK_LEN: usize = 16 * 1024 * KIB;

fn main() {
    let options = Options::new().max_depth(DEPTH).max_header_bytes(8 * KIB);
    let mut parser = Parser::with_options(options);

    let nested_headers = b"*1\r\n".repeat(DEPTH);
    let report = parser.feed(&nested_headers);
    assert!(report.events.is_empty());
    let deep_auxiliary = parser.auxiliary_bytes();
    println!(
        "depth={DEPTH} auxiliary_bytes={deep_auxiliary} ({:.2} KiB)",
        deep_auxiliary as f64 / KIB as f64
    );
    assert!(
        deep_auxiliary < LIMIT,
        "deep parser auxiliary set {deep_auxiliary} >= {LIMIT}"
    );

    parser.feed(format!("${BULK_LEN}\r\n").as_bytes());
    let payload = vec![0x5a_u8; BULK_LEN];
    let report = parser.feed(&payload);
    assert!(report.events.is_empty());

    let bulk_auxiliary = parser.auxiliary_bytes();
    let bulk_capacity = parser.current_bulk_buffer_bytes();
    println!(
        "bulk_len={BULK_LEN} auxiliary_bytes={bulk_auxiliary} ({:.2} KiB), payload_buffer_capacity={bulk_capacity}",
        bulk_auxiliary as f64 / KIB as f64
    );
    assert!(bulk_auxiliary < LIMIT);
    assert!(bulk_capacity >= BULK_LEN);

    let completed = parser.feed(b"\r\n");
    assert_eq!(completed.messages().count(), 1);
    parser.finish().unwrap();

    drop(payload);
    drop(completed);
    println!("PASS: parser auxiliary working set remains below 128 KiB");
}
