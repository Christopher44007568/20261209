use cbor_stream::{Decoder, Error, Event, Options};

/// The same error must surface regardless of how input is chunked.
fn assert_err_stable(data: &[u8], want: &Error) {
    for chunk in [1, 2, 3, 5, data.len().max(1)] {
        let mut dec = Decoder::new();
        let mut pos = 0usize; // next unconsumed byte
        let mut end = chunk.min(data.len());
        let mut got = None;
        'outer: while pos < data.len() {
            let mut slice = &data[pos..end];
            loop {
                match dec.next(&mut slice) {
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(e) => {
                        got = Some(e);
                        break 'outer;
                    }
                }
            }
            let consumed = end - pos - slice.len();
            pos += consumed;
            if consumed == 0 {
                if end == data.len() {
                    break; // window exhausted; fall through to finish()
                }
                // Re-feed the unconsumed tail with a larger window.
                end = (end + chunk).min(data.len());
            } else {
                end = (pos + chunk).min(data.len());
            }
        }
        let got = got.unwrap_or_else(|| dec.finish().unwrap_err());
        assert_eq!(&got, want, "chunk size {chunk}");
    }
}

#[test]
fn break_at_top_level() {
    assert_err_stable(&[0xff], &Error::UnexpectedBreak { offset: 0 });
}

#[test]
fn break_after_complete_value() {
    assert_err_stable(&[0x01, 0xff], &Error::UnexpectedBreak { offset: 1 });
}

#[test]
fn break_inside_definite_array() {
    assert_err_stable(
        &[0x82, 0x01, 0xff, 0x02],
        &Error::UnexpectedBreak { offset: 2 },
    );
}

#[test]
fn break_inside_definite_map() {
    assert_err_stable(
        &[0xa1, 0x61, b'a', 0xff],
        &Error::UnexpectedBreak { offset: 3 },
    );
}

#[test]
fn break_at_map_value_position() {
    assert_err_stable(
        &[0xbf, 0x61, b'a', 0xff],
        &Error::UnexpectedBreak { offset: 3 },
    );
}

#[test]
fn break_inside_definite_bytes_payload_is_data() {
    // 0xff inside a definite byte string is payload, not a break.
    let mut dec = Decoder::new();
    let data = [0x42, 0xff, 0x00];
    let mut slice = &data[..];
    match dec.next(&mut slice) {
        Ok(Some(Event::Bytes(b))) => assert_eq!(b, &[0xff, 0x00]),
        other => panic!("unexpected {other:?}"),
    }
    assert!(dec.finish().is_ok());
}

#[test]
fn double_break_closes_nested_indefinite() {
    // [_ [_ ] ] — both breaks legal.
    let mut dec = Decoder::new();
    let data = [0x9f, 0x9f, 0xff, 0xff];
    let mut slice = &data[..];
    let mut ends = 0;
    while let Ok(Some(ev)) = dec.next(&mut slice) {
        if ev == Event::ContainerEnd {
            ends += 1;
        }
    }
    assert_eq!(ends, 2);
    assert!(dec.finish().is_ok());
}

#[test]
fn truncated_inputs() {
    // Offset is where decoding stalled (bytes successfully consumed).
    assert_err_stable(&[0x18], &Error::Truncated { offset: 0 });
    assert_err_stable(&[0x1b, 0x00, 0x00], &Error::Truncated { offset: 0 });
    assert_err_stable(&[0x43, 0x01, 0x02], &Error::Truncated { offset: 0 });
    assert_err_stable(&[0x9f, 0x01], &Error::Truncated { offset: 2 });
    assert_err_stable(&[0x82, 0x01], &Error::Truncated { offset: 2 });
    assert_err_stable(&[0x5f, 0x41, 0x00], &Error::Truncated { offset: 3 });
}

#[test]
fn reserved_additional_information() {
    assert_err_stable(&[0x1c], &Error::InvalidAdditional { offset: 0 });
    assert_err_stable(&[0x3d], &Error::InvalidAdditional { offset: 0 });
    assert_err_stable(&[0x5e], &Error::InvalidAdditional { offset: 0 });
    // Indefinite-length marker on major types 0, 1, 6.
    assert_err_stable(&[0x1f], &Error::InvalidAdditional { offset: 0 });
    assert_err_stable(&[0x3f], &Error::InvalidAdditional { offset: 0 });
    assert_err_stable(&[0xdf], &Error::InvalidAdditional { offset: 0 });
}

#[test]
fn invalid_indefinite_string_chunks() {
    // Text chunk inside indefinite byte string.
    assert_err_stable(
        &[0x5f, 0x61, b'a', 0xff],
        &Error::InvalidChunk { offset: 1 },
    );
    // Nested indefinite-length string.
    assert_err_stable(
        &[0x5f, 0x5f, 0xff, 0xff],
        &Error::InvalidChunk { offset: 1 },
    );
    // Array inside indefinite text string.
    assert_err_stable(&[0x7f, 0x80, 0xff], &Error::InvalidChunk { offset: 1 });
}

#[test]
fn invalid_utf8_text() {
    assert_err_stable(&[0x61, 0xff], &Error::InvalidUtf8 { offset: 1 });
    // Invalid UTF-8 inside an indefinite text chunk.
    assert_err_stable(
        &[0x7f, 0x62, 0xff, 0xff, 0xff],
        &Error::InvalidUtf8 { offset: 2 },
    );
}

#[test]
fn depth_limit_enforced() {
    let mut data = vec![0x81u8; 200]; // 200 nested arrays
    data.push(0x00);
    let mut dec = Decoder::new(); // default max_depth = 128
    let mut slice = &data[..];
    let mut err = None;
    loop {
        match dec.next(&mut slice) {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    assert_eq!(err, Some(Error::DepthLimit { offset: 128 }));

    // Configurable limit: 5 nested arrays with max_depth 4.
    let mut dec = Decoder::with_options(Options { max_depth: 4 });
    let data = [0x81, 0x81, 0x81, 0x81, 0x81, 0x00];
    let mut slice = &data[..];
    let mut err = None;
    loop {
        match dec.next(&mut slice) {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    assert_eq!(err, Some(Error::DepthLimit { offset: 4 }));
}

#[test]
fn error_display_is_stable() {
    let e = Error::UnexpectedBreak { offset: 42 };
    assert_eq!(e.to_string(), "unexpected break stop code at offset 42");
    assert_eq!(e.offset(), 42);
}
