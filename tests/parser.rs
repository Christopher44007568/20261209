use lpparse::{ErrorKind, Parser};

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

fn message(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_varint(payload.len() as u64, &mut out);
    out.extend_from_slice(payload);
    out
}

/// Feed `stream` to a parser in chunks of `chunk` bytes, collecting messages.
fn collect(stream: &[u8], chunk: usize, limit: u64) -> Vec<Vec<u8>> {
    let mut parser = Parser::new(limit);
    let mut got: Vec<Vec<u8>> = Vec::new();
    let mut pos = 0;
    while pos < stream.len() {
        let end = (pos + chunk).min(stream.len());
        parser
            .feed(&stream[pos..end], &mut |m: &[u8]| got.push(m.to_vec()))
            .unwrap();
        pos = end;
    }
    parser.finish().unwrap();
    got
}

#[test]
fn consecutive_messages_single_chunk() {
    let payloads: Vec<Vec<u8>> = (0..50).map(|i| vec![i as u8; i * 37 % 500]).collect();
    let mut stream = Vec::new();
    for p in &payloads {
        stream.extend_from_slice(&message(p));
    }
    assert_eq!(collect(&stream, usize::MAX, 1 << 20), payloads);
}

#[test]
fn byte_at_a_time_matches_whole() {
    let payloads: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"a".to_vec(),
        vec![0xAB; 300],    // 2-byte varint header
        vec![0xCD; 70_000], // 3-byte varint header
        b"tail".to_vec(),
    ];
    let mut stream = Vec::new();
    for p in &payloads {
        stream.extend_from_slice(&message(p));
    }
    assert_eq!(collect(&stream, usize::MAX, 1 << 20), payloads);
    assert_eq!(collect(&stream, 1, 1 << 20), payloads);
}

#[test]
fn random_chunkings_all_match() {
    // xorshift for deterministic pseudo-random chunk sizes.
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let payloads: Vec<Vec<u8>> = (0..30)
        .map(|_| {
            let len = (rand() % 300) as usize;
            (0..len).map(|_| (rand() % 256) as u8).collect()
        })
        .collect();
    let mut stream = Vec::new();
    for p in &payloads {
        stream.extend_from_slice(&message(p));
    }
    for _ in 0..20 {
        let chunk = 1 + (rand() % 977) as usize;
        assert_eq!(collect(&stream, chunk, 1 << 20), payloads, "chunk {chunk}");
    }
}

#[test]
fn split_varint_header() {
    let payload = vec![7u8; 200]; // header is 2 bytes: 0xC8 0x01
    let stream = message(&payload);
    assert_eq!(&stream[..2], &[0xC8, 0x01]);
    let mut parser = Parser::new(1 << 20);
    let mut got = Vec::new();
    parser
        .feed(&stream[..1], &mut |m: &[u8]| got.push(m.to_vec()))
        .unwrap();
    assert!(got.is_empty());
    parser
        .feed(&stream[1..2], &mut |m: &[u8]| got.push(m.to_vec()))
        .unwrap();
    assert!(got.is_empty());
    parser
        .feed(&stream[2..], &mut |m: &[u8]| got.push(m.to_vec()))
        .unwrap();
    assert_eq!(got, vec![payload]);
}

#[test]
fn each_message_committed_exactly_once() {
    let payloads: Vec<Vec<u8>> = (0..100).map(|i| vec![i as u8; 64]).collect();
    let mut stream = Vec::new();
    for p in &payloads {
        stream.extend_from_slice(&message(p));
    }
    for chunk in [1, 2, 3, 63, 64, 65, 4096, usize::MAX] {
        let mut count = 0usize;
        let mut parser = Parser::new(1 << 20);
        let mut pos = 0;
        while pos < stream.len() {
            let end = (pos + chunk).min(stream.len());
            parser.feed(&stream[pos..end], &mut |_| count += 1).unwrap();
            pos = end;
        }
        parser.finish().unwrap();
        assert_eq!(count, payloads.len(), "chunk {chunk}");
    }
}

/// Feed `stream` in chunks of `chunk` bytes and return the first error.
fn first_error(stream: &[u8], chunk: usize, limit: u64) -> lpparse::ParseError {
    let mut parser = Parser::new(limit);
    let mut pos = 0;
    loop {
        let end = (pos + chunk).min(stream.len());
        match parser.feed(&stream[pos..end], &mut |_| {}) {
            Err(err) => return err,
            Ok(()) if end == stream.len() => {
                return parser.finish().unwrap_err();
            }
            Ok(()) => pos = end,
        }
    }
}

#[test]
fn length_too_large_offset_is_chunking_independent() {
    // One good 10-byte message, then a header declaring 1_000_000 bytes.
    let mut stream = message(&[0x55; 10]);
    let bad_header_at = stream.len() as u64;
    encode_varint(1_000_000, &mut stream);
    stream.extend_from_slice(&[0u8; 64]);
    let limit = 1 << 16;
    let reference = first_error(&stream, usize::MAX, limit);
    assert_eq!(reference.kind, ErrorKind::LengthTooLarge);
    // Offset points at the first payload byte of the offending message.
    assert_eq!(reference.offset, bad_header_at + 3); // 3-byte varint
    assert_eq!(reference.length, 1_000_000);
    for chunk in 1..stream.len() {
        assert_eq!(first_error(&stream, chunk, limit), reference, "chunk {chunk}");
    }
}

#[test]
fn varint_overflow_offset_is_chunking_independent() {
    let mut stream = message(&[1, 2, 3]);
    let bad_at = stream.len() as u64;
    stream.extend_from_slice(&[0xFF; 10]); // 10 continuation bytes, then more
    stream.push(0x01);
    let reference = first_error(&stream, usize::MAX, 1 << 20);
    assert_eq!(reference.kind, ErrorKind::VarintOverflow);
    // The 10th varint byte (index 9) has its payload bits > 1.
    assert_eq!(reference.offset, bad_at + 9);
    for chunk in 1..stream.len() {
        assert_eq!(
            first_error(&stream, chunk, 1 << 20),
            reference,
            "chunk {chunk}"
        );
    }
}

#[test]
fn parser_is_poisoned_after_error() {
    let mut stream = Vec::new();
    encode_varint(1_000_000, &mut stream);
    stream.extend_from_slice(&message(b"later"));
    let mut parser = Parser::new(1024);
    let first = parser.feed(&stream, &mut |_| {}).unwrap_err();
    let second = parser.feed(&stream, &mut |_| {}).unwrap_err();
    assert_eq!(first, second);
    assert_eq!(parser.finish().unwrap_err(), first);
}

#[test]
fn finish_reports_truncated_stream() {
    let stream = message(&[0xAA; 100]);
    let cut = stream.len() - 30;
    let mut parser = Parser::new(1 << 20);
    parser.feed(&stream[..cut], &mut |_| {}).unwrap();
    let err = parser.finish().unwrap_err();
    assert_eq!(err.kind, ErrorKind::UnexpectedEof);
    assert_eq!(err.offset, cut as u64);
}

#[test]
fn state_memory_never_exceeds_message_limit() {
    let limit: u64 = 1 << 16;
    let big = vec![0x5Au8; limit as usize];
    let mut stream = Vec::new();
    for _ in 0..4 {
        stream.extend_from_slice(&message(&big));
    }
    // Feed in odd-sized chunks to force reassembly of every message.
    let mut parser = Parser::new(limit);
    let mut count = 0usize;
    let mut pos = 0;
    while pos < stream.len() {
        let end = (pos + 999).min(stream.len());
        parser.feed(&stream[pos..end], &mut |_| count += 1).unwrap();
        assert!(parser.state_capacity() <= limit as usize + lpparse::MAX_VARINT_LEN);
        pos = end;
    }
    parser.finish().unwrap();
    assert_eq!(count, 4);
    // A message at the limit must parse; one byte over must fail.
    let mut over = Vec::new();
    encode_varint(limit + 1, &mut over);
    let mut parser = Parser::new(limit);
    let err = parser.feed(&over, &mut |_| {}).unwrap_err();
    assert_eq!(err.kind, ErrorKind::LengthTooLarge);
}
