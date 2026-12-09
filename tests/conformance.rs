//! Chunk-invariance and oracle conformance tests.

mod common;

use common::refparse::reference_parse;
use common::*;

/// A fixed corpus of tricky documents.
fn corpus() -> Vec<String> {
    vec![
        String::new(),
        "   \t\r\n  ".into(),
        "null".into(),
        "true false null".into(),
        "0".into(),
        "-0".into(),
        "1".into(),
        "-1.5e+10".into(),
        "3.141592653589793".into(),
        "1e-324".into(),
        "123456789012345678901234567890".into(),
        "0.1 0.2 0.3".into(),
        "\"\"".into(),
        "\"hello\"".into(),
        "\"a\\nb\\t\\r\\b\\f\\/\\\\\\\"\"".into(),
        "\"\\u0000\\u001f\\u007f\\uD7FF\\uE000\\uFFFF\"".into(),
        "\"\\uD83D\\uDE00 emoji\"".into(),
        "\"中文日本語 éè 𝄞\"".into(),
        "[]".into(),
        "{}".into(),
        "[[]]".into(),
        "[1,[2,[3,[4,[5]]]]]".into(),
        "{\"a\":1}".into(),
        "{\"a\":{\"b\":{\"c\":[true,false,null]}}}".into(),
        " { \"key\" : [ 1 , 2.5 , \"x\" , null ] } ".into(),
        "[{\"k\":\"v\"},{},[]]".into(),
        "{\"\":\"\",\"\":\"\"}".into(),
        "\"line1\\nline2\" \"second\"".into(),
        // JSON Lines style stream
        "{\"a\":1}\n{\"a\":2}\n{\"a\":3}\n".into(),
        // deeply nested within default depth limit
        "[".repeat(100) + &"]".repeat(100),
        // long string token
        format!("\"{}\"", "x".repeat(100_000)),
        // number with many digits
        format!("{}1", "9".repeat(1000)),
    ]
}

fn chunkings(data: &[u8], seed: u64) -> Vec<(&'static str, Vec<&[u8]>)> {
    let mut rng = Rng(seed);
    vec![
        ("whole", vec![data]),
        ("byte", fixed_chunks(data, 1)),
        ("3byte", fixed_chunks(data, 3)),
        ("page", fixed_chunks(data, 4096)),
        ("random", random_chunks(data, &mut rng, 97)),
        ("burst", burst_chunks(data, 65536)),
    ]
}

#[test]
fn chunk_invariance_fixed_corpus() {
    for doc in corpus() {
        let data = doc.as_bytes();
        let reference =
            reference_parse(data).unwrap_or_else(|e| panic!("ref failed on {doc:?}: {e}"));
        for (name, chunks) in chunkings(data, 42) {
            let got = parse_chunks(&chunks)
                .unwrap_or_else(|e| panic!("streaming failed on {doc:?} ({name}): {e}"));
            assert_eq!(got, reference, "mismatch on {doc:?} with chunking {name}");
        }
    }
}

#[test]
fn chunk_invariance_random_docs() {
    let mut rng = Rng(0xC0FFEE);
    for case in 0..200 {
        let top = 1 + rng.below(3);
        let doc = gen_json(&mut rng, 6, top);
        let data = doc.as_bytes();
        let reference = match reference_parse(data) {
            Ok(r) => r,
            Err(e) => panic!("ref failed on generated doc {case}: {e}\n{doc}"),
        };
        for (name, chunks) in chunkings(data, 1000 + case) {
            let got = parse_chunks(&chunks)
                .unwrap_or_else(|e| panic!("streaming failed on doc {case} ({name}): {e}\n{doc}"));
            assert_eq!(
                got, reference,
                "mismatch on doc {case} with chunking {name}\n{doc}"
            );
        }
    }
}

#[test]
fn every_two_way_split_matches_whole() {
    // Split at every single byte position; covers tokens interrupted at
    // every possible boundary (escapes, surrogates, UTF-8, numbers...).
    let docs = [
        "\"a\\uD83D\\uDE00b\\n\\u0041𝄞中\"",
        "[-1.5e+10,true,false,null,{\"k\":\"v\"}]",
        "{\"a\":[{\"b\":null}],\"c\":\"\\t\"}",
        "0.000001e-6",
    ];
    for doc in docs {
        let data = doc.as_bytes();
        let whole = parse_chunks(&[data]).unwrap();
        for cut in 0..=data.len() {
            let got = parse_chunks(&[&data[..cut], &data[cut..]])
                .unwrap_or_else(|e| panic!("split {cut} of {doc:?}: {e}"));
            assert_eq!(got, whole, "split {cut} of {doc:?}");
        }
    }
}

#[test]
fn events_arrive_before_input_ends() {
    // Events must be produced incrementally: feeding the first half of a
    // document already yields events without finish().
    let mut p = jsonstream::Parser::new();
    let ev = p.feed(b"{\"key\": [1, 2").unwrap();
    // "2" is still pending: a number is only finalized by a delimiter.
    assert_eq!(
        ev,
        vec![
            jsonstream::Event::StartObject,
            jsonstream::Event::Key("key".into()),
            jsonstream::Event::StartArray,
            jsonstream::Event::Number("1".into()),
        ]
    );
    let ev = p.feed(b", 3]}").unwrap();
    assert_eq!(
        ev,
        vec![
            jsonstream::Event::Number("2".into()),
            jsonstream::Event::Number("3".into()),
            jsonstream::Event::EndArray,
            jsonstream::Event::EndObject,
        ]
    );
    assert!(p.finish().unwrap().is_empty());
}

#[test]
fn trailing_number_flushed_on_finish() {
    let mut p = jsonstream::Parser::new();
    assert!(p.feed(b"123").unwrap().is_empty());
    assert_eq!(
        p.finish().unwrap(),
        vec![jsonstream::Event::Number("123".into())]
    );
}

#[test]
fn empty_and_ws_only_streams_are_valid() {
    assert_eq!(parse_chunks(&[b""]).unwrap(), vec![]);
    assert_eq!(parse_chunks(&[b"  \n\t "]).unwrap(), vec![]);
}
