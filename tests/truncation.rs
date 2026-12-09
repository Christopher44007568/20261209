//! Exact-prompt coverage: half strings, half numbers, truncated EOF and
//! arbitrary chunk boundaries must produce the same event/error report.

mod common;

use common::{Rng, burst_chunks, fixed_chunks, random_chunks};
use jsonstream::{Error, ErrorKind, Event, Parser};

#[derive(Debug, PartialEq)]
struct Report {
    events: Vec<Event>,
    error: Option<Error>,
}

fn report(chunks: &[&[u8]]) -> Report {
    let mut parser = Parser::new();
    let mut events = Vec::new();
    let mut error = None;

    for chunk in chunks {
        if let Err(kind) = parser.feed_into(chunk, &mut events) {
            error = Some(kind);
            break;
        }
    }

    if error.is_none()
        && let Err(finish_error) = parser.finish_into(&mut events)
    {
        error = Some(finish_error);
    }

    Report { events, error }
}

const DOCUMENTS: &[&str] = &[
    r#"{"name":"半字符串-é𝄞","count":-123.456e+7,"ok":true,"null":null,"tags":["a","b"]}"#,
    r#""\uD83D\uDE00\n\t\"end-中文""#,
    "[-0.5e-3, 0, 12345678901234567890, {\"x\":[true,false,null]}]",
    "{\"a\":{\"b\":[1,2,{\"c\":\"deep\"}]}}",
    "12345678901234567890.0000001e-12",
];

const TRUNCATED: &[&str] = &[
    r#"{"name":"half-string-é"#,
    r#"{"score":-123.45e"#,
    r#"[1,2,{"key":"\uD83D\uDE00"#,
    r#""\uD83D\uDE00\u0041"#,
    r#"{"a":[1,2,"#,
    "[true,false,nul",
    "\"unterminated\\n",
    "{\"a\":12",
    "[1, {\"b\": \"x",
];

#[test]
fn every_prefix_has_chunk_invariant_report() {
    for document in DOCUMENTS {
        let data = document.as_bytes();
        for cut in 0..=data.len() {
            let prefix = &data[..cut];
            let expected = report(&[prefix]);
            let mut rng = Rng(0x5151_0000 ^ cut as u64);

            let patterns: Vec<(&str, Vec<&[u8]>)> = vec![
                ("byte", fixed_chunks(prefix, 1)),
                ("3-byte", fixed_chunks(prefix, 3)),
                ("random", random_chunks(prefix, &mut rng, 7)),
                ("burst", burst_chunks(prefix, 16)),
            ];

            for (name, chunks) in patterns {
                let actual = report(&chunks);
                assert_eq!(
                    actual,
                    expected,
                    "prefix {cut}/{len} of {document:?} changed under {name}",
                    len = data.len()
                );
            }
        }
    }
}

#[test]
fn every_split_of_truncated_input_matches_whole_report() {
    for document in TRUNCATED {
        let data = document.as_bytes();
        let expected = report(&[data]);

        for cut in 0..=data.len() {
            let chunks = [&data[..cut], &data[cut..]];
            let actual = report(&chunks);
            assert_eq!(
                actual, expected,
                "split {cut} of truncated document {document:?} changed"
            );
        }
    }
}

#[test]
fn completed_half_number_is_published_before_eof_error() {
    let mut parser = Parser::new();
    let mut events = Vec::new();

    parser.feed_into(b"{\"a\":12", &mut events).unwrap();
    let error = parser.finish_into(&mut events).unwrap_err();

    assert_eq!(error.kind, ErrorKind::UnexpectedEof);
    assert_eq!(error.offset, 7);
    assert_eq!(
        events,
        vec![
            Event::StartObject,
            Event::Key("a".to_owned()),
            Event::Number("12".to_owned()),
        ]
    );
}

#[test]
fn half_string_and_key_remain_before_truncated_eof() {
    let mut parser = Parser::new();
    let mut events = Vec::new();

    parser.feed_into(b"{\"a\":\"xy", &mut events).unwrap();
    let error = parser.finish_into(&mut events).unwrap_err();

    assert_eq!(error.kind, ErrorKind::UnexpectedEof);
    assert_eq!(error.offset, 8);
    assert_eq!(events, vec![Event::StartObject, Event::Key("a".to_owned())]);
}
