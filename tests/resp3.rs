use resp3_stream::{parse_all, Attribute, Event, Message, Options, Parser, Value, ValueKind};

fn simple(text: &str) -> Vec<u8> {
    format!("+{text}\r\n").into_bytes()
}

fn error_frame(text: &str) -> Vec<u8> {
    format!("-{text}\r\n").into_bytes()
}

fn integer(value: i64) -> Vec<u8> {
    format!(":{value}\r\n").into_bytes()
}

fn bulk(bytes: &[u8]) -> Vec<u8> {
    let mut frame = format!("${}\r\n", bytes.len()).into_bytes();
    frame.extend_from_slice(bytes);
    frame.extend_from_slice(b"\r\n");
    frame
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

fn all_messages(events: Vec<Event>) -> Vec<resp3_stream::Message> {
    events.into_iter().filter_map(Event::message).collect()
}

fn feed_chunks(data: &[u8], chunk_size: usize, options: Options) -> Vec<Event> {
    let mut parser = Parser::with_options(options);
    let mut events = Vec::new();
    for chunk in data.chunks(chunk_size) {
        events.extend(parser.feed(chunk).events);
    }
    parser.finish().expect("stream should be complete");
    events
}

fn feed_one_byte(data: &[u8]) -> Vec<Event> {
    feed_chunks(data, 1, Options::default())
}

fn deterministic_chunks(data: &[u8]) -> Vec<Event> {
    let mut parser = Parser::new();
    let mut events = Vec::new();
    let mut state = 0x1234_5678u32;
    let mut offset = 0;
    while offset < data.len() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let size = 1 + (state as usize % 23);
        let end = (offset + size).min(data.len());
        events.extend(parser.feed(&data[offset..end]).events);
        offset = end;
    }
    parser.finish().unwrap();
    events
}

#[test]
fn decodes_all_line_and_bulk_scalar_types() {
    let mut stream = Vec::new();
    stream.extend_from_slice(&simple("OK"));
    stream.extend_from_slice(&error_frame("ERR boom"));
    stream.extend_from_slice(&integer(42));
    stream.extend_from_slice(&integer(-7));
    stream.extend_from_slice(b",1.25\r\n");
    stream.extend_from_slice(b"#t\r\n#f\r\n_\r\n");
    stream.extend_from_slice(b"(123456789012345678901234567890\r\n");
    stream.extend_from_slice(&bulk(b""));
    stream.extend_from_slice(&bulk(b"hello\r\nworld"));
    stream.extend_from_slice(b"=15\r\ntxt:Hello World\r\n");
    stream.extend_from_slice(b"$-1\r\n");

    let messages = parse_all(&stream).unwrap();
    assert_eq!(messages.len(), 13);
    assert_eq!(
        messages[0].value.kind,
        ValueKind::SimpleString(b"OK".to_vec())
    );
    assert_eq!(
        messages[1].value.kind,
        ValueKind::Error(b"ERR boom".to_vec())
    );
    assert_eq!(messages[2].value.kind, ValueKind::Integer(42));
    assert_eq!(messages[3].value.kind, ValueKind::Integer(-7));
    assert_eq!(messages[4].value.kind, ValueKind::Double(1.25));
    assert_eq!(messages[5].value.kind, ValueKind::Boolean(true));
    assert_eq!(messages[6].value.kind, ValueKind::Boolean(false));
    assert!(matches!(messages[7].value.kind, ValueKind::Null));
    assert!(matches!(messages[8].value.kind, ValueKind::BigNumber(_)));
    assert_eq!(messages[9].value.kind, ValueKind::BulkString(Vec::new()));
    assert_eq!(
        messages[10].value.kind,
        ValueKind::BulkString(b"hello\r\nworld".to_vec())
    );
    assert_eq!(
        messages[11].value.kind,
        ValueKind::VerbatimString {
            encoding: b"txt".to_vec(),
            text: b"Hello World".to_vec()
        }
    );
    assert!(matches!(messages[12].value.kind, ValueKind::Null));
    assert_eq!(messages.last().unwrap().end_offset as usize, stream.len());
}

#[test]
fn decodes_arrays_maps_sets_pushes_and_attributes() {
    let attributed_array = {
        let mut frame = b"|1\r\n".to_vec();
        frame.extend_from_slice(&bulk(b"user"));
        frame.extend_from_slice(&bulk(b"ada"));
        frame.extend_from_slice(&array(&[bulk(b"a"), bulk(b"b")]));
        frame
    };
    let map_frame = map(&[
        (simple("name"), bulk(b"Ada")),
        (integer(1), b"#t\r\n".to_vec()),
    ]);
    let mut set_frame = b"~1\r\n".to_vec();
    set_frame.extend_from_slice(&simple("member"));
    let push_frame = push(&[bulk(b"invalidate"), integer(7), simple("cache")]);
    let empty_attrs = b"|0\r\n+ready\r\n".to_vec();

    let mut stream = Vec::new();
    stream.extend_from_slice(&attributed_array);
    stream.extend_from_slice(&map_frame);
    stream.extend_from_slice(&set_frame);
    stream.extend_from_slice(&push_frame);
    stream.extend_from_slice(&empty_attrs);

    let messages = parse_all(&stream).unwrap();
    assert_eq!(messages.len(), 5);

    let expected_attributes = vec![Attribute::new(Value::bulk(b"user"), Value::bulk(b"ada"))];
    assert_eq!(messages[0].value.attributes, expected_attributes);
    assert_eq!(
        messages[0].value.kind,
        ValueKind::Array(vec![Value::bulk(b"a"), Value::bulk(b"b")])
    );
    assert_eq!(messages[0].start_offset, 0);

    match &messages[1].value.kind {
        ValueKind::Map(entries) => {
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[0].0, Value::simple("name"));
            assert_eq!(entries[0].1, Value::bulk(b"Ada"));
            assert_eq!(entries[1].0, Value::integer(1));
            assert_eq!(entries[1].1, Value::new(ValueKind::Boolean(true)));
        }
        other => panic!("expected map, got {other:?}"),
    }

    assert_eq!(
        messages[2].value.kind,
        ValueKind::Set(vec![Value::simple("member")])
    );
    assert!(messages[3].is_push());
    assert_eq!(
        messages[3].value.kind,
        ValueKind::Push(vec![
            Value::bulk(b"invalidate"),
            Value::integer(7),
            Value::simple("cache")
        ])
    );
    assert_eq!(messages[4].value.attributes, Vec::new());
    assert_eq!(
        messages[4].value.kind,
        ValueKind::SimpleString(b"ready".to_vec())
    );
}

#[test]
fn empty_containers_and_deep_nesting_keep_boundaries() {
    let empty_stream = b"*0\r\n%0\r\n~0\r\n>0\r\n".to_vec();
    let messages = parse_all(&empty_stream).unwrap();
    assert_eq!(messages.len(), 4);
    assert!(matches!(&messages[0].value.kind, ValueKind::Array(items) if items.is_empty()));
    assert!(matches!(&messages[1].value.kind, ValueKind::Map(entries) if entries.is_empty()));
    assert!(matches!(&messages[2].value.kind, ValueKind::Set(items) if items.is_empty()));
    assert!(matches!(&messages[3].value.kind, ValueKind::Push(items) if items.is_empty()));

    let depth = 1024usize;
    let mut deep = Vec::new();
    for _ in 0..depth {
        deep.extend_from_slice(b"*1\r\n");
    }
    deep.extend_from_slice(&integer(42));

    let options = Options::new().max_depth(2048);
    let events = feed_chunks(&deep, 37, options);
    let messages = all_messages(events);
    assert_eq!(messages.len(), 1);
    let mut current = &messages[0].value;
    for level in 0..depth {
        match &current.kind {
            ValueKind::Array(items) => {
                assert_eq!(items.len(), 1, "level {level}");
                current = &items[0];
            }
            other => panic!("expected nested array at level {level}, got {other:?}"),
        }
    }
    assert_eq!(current.kind, ValueKind::Integer(42));
    assert_eq!(messages[0].end_offset as usize, deep.len());
}

#[test]
fn every_chunking_schedule_produces_identical_messages() {
    let corpus = build_complex_corpus(128 * 1024);
    let reference = all_messages(Parser::new().feed(&corpus).events);
    assert_eq!(reference.len(), 22);

    for size in [1usize, 2, 3, 5, 8, 13, 64, 4096] {
        let events = feed_chunks(&corpus, size, Options::default());
        let messages = all_messages(events);
        assert_eq!(messages, reference, "chunk size {size}");
    }
    let random_events = deterministic_chunks(&corpus);
    assert_eq!(all_messages(random_events), reference);
}

#[test]
fn large_bulk_survives_byte_wise_fragmentation() {
    let len = 2_000_003usize;
    let payload: Vec<u8> = (0..len)
        .map(|index| ((index * 31 + (index >> 8) + (index % 7)) & 0xff) as u8)
        .collect();
    let frame = bulk(&payload);

    let one_shot = parse_all(&frame).unwrap();
    assert_eq!(one_shot.len(), 1);
    assert_eq!(one_shot[0].value.as_bytes().unwrap(), payload);

    let events = feed_one_byte(&frame);
    let messages = all_messages(events);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].value.as_bytes().unwrap(), payload);
    assert_eq!(messages[0].start_offset, 0);
    assert_eq!(messages[0].end_offset as usize, frame.len());

    let mut parser = Parser::new();
    let mut collected = Vec::new();
    for chunk in frame.chunks(4096) {
        collected.extend(parser.feed(chunk).events);
    }
    parser.finish().unwrap();
    let messages = all_messages(collected);
    assert_eq!(messages[0].value.as_bytes().unwrap(), payload);
}

#[test]
fn repeated_frames_are_delivered_exactly_once_in_order() {
    let frame = array(&[bulk(b"foo"), bulk(b"bar")]);
    let mut stream = Vec::new();
    let count = 500usize;
    for _ in 0..count {
        stream.extend_from_slice(&frame);
    }

    for chunk_size in [1usize, 17, 4096] {
        let events = feed_chunks(&stream, chunk_size, Options::default());
        let messages = all_messages(events);
        assert_eq!(messages.len(), count, "chunk size {chunk_size}");
        for (index, message) in messages.iter().enumerate() {
            assert_eq!(
                message.value.kind,
                ValueKind::Array(vec![Value::bulk(b"foo"), Value::bulk(b"bar")])
            );
            assert_eq!(message.start_offset as usize, index * frame.len());
            assert_eq!(message.end_offset as usize, (index + 1) * frame.len());
        }
    }
}

fn build_complex_corpus(large_bulk_len: usize) -> Vec<u8> {
    let mut corpus = Vec::new();
    corpus.extend_from_slice(&array(&[
        bulk(b"command"),
        bulk(b"SET"),
        bulk(b"key"),
        bulk(&[0u8, 1, 2, 255, b'\r', b'\n', 7]),
    ]));
    corpus.extend_from_slice(&push(&[bulk(b"channel"), bulk(b"news"), bulk(b"payload")]));
    let mut attrs = b"|2\r\n".to_vec();
    attrs.extend_from_slice(&bulk(b"trace-id"));
    attrs.extend_from_slice(&bulk(b"abc-123"));
    attrs.extend_from_slice(&bulk(b"deadline"));
    attrs.extend_from_slice(&integer(123_456));
    attrs.extend_from_slice(&map(&[(simple("status"), integer(200))]));
    corpus.extend_from_slice(&attrs);

    let payload: Vec<u8> = (0..large_bulk_len)
        .map(|index| ((index * 31 + (index >> 8)) & 0xff) as u8)
        .collect();
    corpus.extend_from_slice(&bulk(&payload));

    for index in 0..18 {
        corpus.extend_from_slice(&array(&[
            integer(index as i64),
            simple(&format!("repeat-{index}")),
            bulk(&[index as u8; 17]),
        ]));
    }
    corpus
}

#[test]
fn invalid_marker_is_located_and_next_frame_is_delivered() {
    let data = b"Xbad\r\n+OK\r\n";
    let report = Parser::new().feed(data);
    assert_eq!(report.events.len(), 2);

    let error = report.errors().next().expect("one error");
    assert_eq!(error.offset, 0);
    assert_eq!(error.frame_start, 0);
    assert!(matches!(
        error.kind,
        resp3_stream::ErrorKind::InvalidMarker { byte: b'X' }
    ));

    let message = report.messages().next().expect("recovered message");
    assert_eq!(message.value.kind, ValueKind::SimpleString(b"OK".to_vec()));
    assert_eq!(message.start_offset, 6);
    assert_eq!(message.end_offset, 11);
}

#[test]
fn malformed_bulk_ending_uses_deterministic_resume_point() {
    let data = b"$3\r\nabcX\n+OK\r\n";
    let report = Parser::new().feed(data);
    let error = report.errors().next().expect("bulk ending error");
    assert!(matches!(
        error.kind,
        resp3_stream::ErrorKind::InvalidBulkEnding
    ));
    assert_eq!(error.offset, 7);
    assert_eq!(error.resume_offset, Some(9));

    let message = report.messages().next().expect("next valid frame");
    assert_eq!(message.value.kind, ValueKind::SimpleString(b"OK".to_vec()));
    assert_eq!(message.start_offset, 9);
    assert_eq!(message.end_offset, 14);
}

#[test]
fn error_offsets_are_stable_under_byte_wise_fragmentation() {
    let data = b"bad\r\n:xx\r\n$2\r\nab!\n+ok\r\n";
    let one_shot = Parser::new().feed(data).into_errors();
    let byte_wise = feed_one_byte(data)
        .into_iter()
        .filter_map(Event::error)
        .collect::<Vec<_>>();

    assert_eq!(one_shot.len(), 3);
    assert_eq!(byte_wise, one_shot);
    assert_eq!(
        one_shot
            .iter()
            .map(|error| error.offset)
            .collect::<Vec<_>>(),
        vec![0, 6, 16]
    );
    assert!(matches!(
        one_shot[0].kind,
        resp3_stream::ErrorKind::InvalidMarker { byte: b'b' }
    ));
    assert!(matches!(
        one_shot[1].kind,
        resp3_stream::ErrorKind::InvalidNumber { .. }
    ));
    assert!(matches!(
        one_shot[2].kind,
        resp3_stream::ErrorKind::InvalidBulkEnding
    ));

    let recovered = Parser::new().feed(data).into_messages();
    assert_eq!(
        recovered,
        vec![Message::new(Value::simple("ok"), 18, data.len() as u64)]
    );
}

#[test]
fn malformed_nested_child_discards_partial_container_and_continues() {
    let data = b"*2\r\n+OK\r\nXbad\r\n+NEXT\r\n";
    let report = Parser::new().feed(data);
    assert_eq!(report.errors().count(), 1);
    let error = report.errors().next().unwrap();
    assert_eq!(error.offset, 9);
    assert!(matches!(
        error.kind,
        resp3_stream::ErrorKind::InvalidMarker { byte: b'X' }
    ));

    let messages = report.into_messages();
    assert_eq!(messages.len(), 1);
    assert_eq!(
        messages[0].value.kind,
        ValueKind::SimpleString(b"NEXT".to_vec())
    );
    assert_eq!(messages[0].start_offset, 15);
}

#[test]
fn unfinished_frames_are_reported_as_truncated_without_messages() {
    let cases = [
        b"*2\r\n$3\r\nabc\r\n".as_slice(),
        b"$10\r\nabc".as_slice(),
        b"+partial".as_slice(),
        b"*3\r\n:1\r\n:2\r\n".as_slice(),
    ];
    for data in cases {
        let mut parser = Parser::new();
        let report = parser.feed(data);
        assert!(report.messages().next().is_none(), "data: {data:?}");
        let error = parser.finish().expect_err("truncation must fail");
        assert!(matches!(
            error.kind,
            resp3_stream::ErrorKind::Truncated { .. }
        ));
    }
}

#[test]
fn clean_eof_after_reported_bad_frame_is_not_truncated() {
    let mut parser = Parser::new();
    let report = parser.feed(b"Xbad\r\n");
    assert_eq!(report.errors().count(), 1);
    parser.finish().unwrap();
}

#[test]
fn attributes_attach_to_nested_container_and_scalar() {
    let mut attributed_empty_array = b"|1\r\n".to_vec();
    attributed_empty_array.extend_from_slice(&bulk(b"k1"));
    attributed_empty_array.extend_from_slice(&bulk(b"v1"));
    attributed_empty_array.extend_from_slice(&array(&[]));

    let mut attributed_bulk = b"|1\r\n".to_vec();
    attributed_bulk.extend_from_slice(&bulk(b"k2"));
    attributed_bulk.extend_from_slice(&bulk(b"v2"));
    attributed_bulk.extend_from_slice(&bulk(b"x"));

    let stream = array(&[attributed_empty_array, attributed_bulk]);
    let messages = parse_all(&stream).unwrap();
    assert_eq!(messages.len(), 1);

    let outer = &messages[0].value;
    assert!(outer.attributes.is_empty());
    let items = match &outer.kind {
        ValueKind::Array(items) => items,
        other => panic!("expected outer array, got {other:?}"),
    };

    assert_eq!(
        items[0].attributes,
        vec![Attribute::new(Value::bulk(b"k1"), Value::bulk(b"v1"))]
    );
    assert!(matches!(items[0].kind, ValueKind::Array(ref empty) if empty.is_empty()));
    assert_eq!(
        items[1].attributes,
        vec![Attribute::new(Value::bulk(b"k2"), Value::bulk(b"v2"))]
    );
    assert_eq!(items[1].kind, ValueKind::BulkString(b"x".to_vec()));

    let bytewise = all_messages(feed_one_byte(&stream));
    assert_eq!(bytewise, messages);
}
