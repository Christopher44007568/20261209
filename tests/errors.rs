//! Error detection: kind, absolute offset, and chunk-invariance of errors.

mod common;

use common::*;
use jsonstream::{Error, ErrorKind, Event, Parser};

fn err_of(doc: &[u8]) -> Error {
    match parse_chunks(&[doc]) {
        Ok(ev) => panic!("expected error, got {ev:?}"),
        Err(e) => e,
    }
}

#[test]
fn error_kinds_and_offsets() {
    use ErrorKind::*;
    let cases: Vec<(&[u8], ErrorKind, u64)> = vec![
        (b"x", UnexpectedChar, 0),
        (b"[1,]", UnexpectedChar, 3),
        (b"{a:1}", UnexpectedChar, 1),
        (b"{\"a\" 1}", UnexpectedChar, 5),
        (b"{\"a\":1", UnexpectedEof, 6),
        (b"[1", UnexpectedEof, 2),
        (b"\"abc", UnexpectedEof, 4),
        (b"tru", UnexpectedEof, 3),
        (b"trux", UnexpectedChar, 3),
        (b"nulL", UnexpectedChar, 3),
        (b"[01]", InvalidNumber, 2),
        (b"1.", InvalidNumber, 2),
        (b"1e", InvalidNumber, 2),
        (b"1e+", InvalidNumber, 3),
        (b"-", InvalidNumber, 1),
        (b"[1.]", InvalidNumber, 3),
        (b"\"\\q\"", InvalidEscape, 2),
        (b"\"\\u12zz\"", InvalidUnicodeEscape, 5),
        (b"\"\\uD800\"", LoneSurrogate, 7),
        (b"\"\\uDC00\"", LoneSurrogate, 7),
        (b"\"\\uD800\\u0041\"", LoneSurrogate, 13),
        (b"\"a\x01b\"", ControlCharInString, 2),
        (b"\"\xff\"", InvalidUtf8, 1),
        (b"\"\xc3", UnexpectedEof, 1), // incomplete UTF-8 then EOF
        (b"\"\xc3\"", InvalidUtf8, 1), // 0xc3 followed by non-continuation
        (b"\"\xc3x\"", InvalidUtf8, 1),
        (b"\xff", UnexpectedChar, 0),
    ];
    for (doc, kind, offset) in cases {
        let e = err_of(doc);
        assert_eq!(
            (e.kind, e.offset),
            (kind, offset),
            "doc {:?}",
            String::from_utf8_lossy(doc)
        );
    }
}

#[test]
fn leading_zero_is_rejected() {
    // RFC 8259 forbids leading zeros; "01" is not two adjacent values.
    let e = err_of(b"01");
    assert_eq!((e.kind, e.offset), (ErrorKind::InvalidNumber, 1));
    let e = err_of(b"[-0.5, 01]");
    assert_eq!(e.kind, ErrorKind::InvalidNumber);
}

#[test]
fn single_document_mode_rejects_trailing_data() {
    let mut p = Parser::with_options(jsonstream::Options {
        allow_multiple_top_level: false,
        ..Default::default()
    });
    p.feed(b"{} ").unwrap();
    let e = p.feed(b"[]").unwrap_err();
    assert_eq!(e.kind, ErrorKind::TrailingData);
    assert_eq!(e.offset, 3);
}

#[test]
fn error_is_chunk_invariant() {
    // The same invalid document must fail with the same error no matter how
    // it is chunked.
    let docs: Vec<&[u8]> = vec![
        b"[1, {\"a\": truX}, 2]",
        b"\"valid\" \"bad\x02\"",
        b"{\"k\": [1, 2, }]}",
        b"123 45x",
        b"\"\\uD83Dx\"",
    ];
    let mut rng = Rng(7);
    for doc in docs {
        let want = err_of(doc);
        for chunks in [
            fixed_chunks(doc, 1),
            fixed_chunks(doc, 3),
            random_chunks(doc, &mut rng, 11),
            burst_chunks(doc, 64),
        ] {
            match parse_chunks(&chunks) {
                Ok(ev) => panic!("expected error for {doc:?}, got {ev:?}"),
                Err(got) => assert_eq!(got, want, "chunked error mismatch for {doc:?}"),
            }
        }
    }
}

#[test]
fn depth_limit_enforced() {
    let mut p = Parser::with_options(jsonstream::Options {
        max_depth: 4,
        ..Default::default()
    });
    let e = p.feed(b"[[[[[").unwrap_err();
    assert_eq!(e.kind, ErrorKind::DepthLimit);
    assert_eq!(e.offset, 4);
}

#[test]
fn token_limit_enforced() {
    let mut p = Parser::with_options(jsonstream::Options {
        max_token: 8,
        ..Default::default()
    });
    let e = p.feed(b"\"0123456789\"").unwrap_err();
    assert_eq!(e.kind, ErrorKind::TokenLimit);
}

#[test]
fn offsets_are_absolute_across_feeds() {
    let mut p = Parser::new();
    p.feed(b"[1, 2, ").unwrap();
    let e = p.feed(b"3, x]").unwrap_err();
    assert_eq!(e.kind, ErrorKind::UnexpectedChar);
    assert_eq!(e.offset, 10);
}

#[test]
fn reset_recovers_after_error() {
    let mut p = Parser::new();
    assert!(p.feed(b"[1,").is_ok());
    assert!(p.feed(b"]]]").is_err());
    p.reset();
    let ev = p.feed(b"[true]").unwrap();
    assert_eq!(
        ev,
        vec![Event::StartArray, Event::Bool(true), Event::EndArray]
    );
    assert!(p.finish().unwrap().is_empty());
}
