use resp3_stream::{Options, Parser};

const KIB: usize = 1024;
const LIMIT: usize = 128 * KIB;

#[test]
fn parser_auxiliary_working_set_is_bounded_without_message_payload() {
    let options = Options::new().max_depth(2048).max_header_bytes(8 * KIB);
    let mut parser = Parser::with_options(options);

    let nested_headers = b"*1\r\n".repeat(2048);
    let report = parser.feed(&nested_headers);
    assert!(report.events.is_empty());

    let auxiliary = parser.auxiliary_bytes();
    assert!(
        auxiliary < LIMIT,
        "parser auxiliary working set {auxiliary} bytes exceeds {LIMIT}"
    );

    let bulk_header = b"$1048576\r\n";
    parser.feed(bulk_header);
    parser.feed(&vec![0xABu8; 64 * KIB]);
    let auxiliary_during_bulk = parser.auxiliary_bytes();
    assert!(
        auxiliary_during_bulk < LIMIT,
        "auxiliary state during bulk {auxiliary_during_bulk} exceeds {LIMIT}"
    );
    assert!(parser.current_bulk_buffer_bytes() >= 64 * KIB);
}

#[test]
fn parser_returns_to_small_auxiliary_state_after_messages() {
    let mut parser = Parser::new();
    let stream = b"*2\r\n$3\r\nfoo\r\n$3\r\nbar\r\n".repeat(256);
    let report = parser.feed(&stream);
    assert_eq!(report.into_messages().len(), 256);
    parser.finish().unwrap();

    let auxiliary = parser.auxiliary_bytes();
    assert!(
        auxiliary < 16 * KIB,
        "idle parser auxiliary state {auxiliary} exceeds 16 KiB"
    );
}
