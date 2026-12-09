//! The streaming decoder + `ValueBuilder` must produce exactly the same
//! DOM as the baseline recursive parser, for both definite and
//! indefinite-length encodings.
use cbor_stream::baseline;
use cbor_stream::value::{Value, ValueBuilder};
use cbor_stream::Decoder;

fn streaming_values(data: &[u8]) -> Vec<Value> {
    let mut dec = Decoder::new();
    let mut builder = ValueBuilder::new();
    let mut out = Vec::new();
    let mut slice = &data[..];
    while let Ok(Some(ev)) = dec.next(&mut slice) {
        if let Some(v) = builder.push(&ev) {
            out.push(v);
        }
    }
    dec.finish().expect("finish");
    out
}

fn assert_equivalent(data: &[u8]) {
    let want = baseline::parse_stream(data).expect("baseline parse");
    let got = streaming_values(data);
    assert_eq!(got, want);
}

#[test]
fn equivalent_on_mixed_document() {
    // {"id": 42, "name": "cbor", "tags": [_ "x", "y"], "blob": (_ 0x01, 0x02),
    //  "nested": [[1, 2], {"k": -1}], "pi": 3.5, "ok": true, "nil": null,
    //  "when": tag(1) 1363896240}
    let mut data = vec![0xa8];
    data.extend_from_slice(&[0x62, b'i', b'd', 0x18, 0x2a]);
    data.extend_from_slice(&[0x64, b'n', b'a', b'm', b'e', 0x64, b'c', b'b', b'o', b'r']);
    data.extend_from_slice(&[
        0x64, b't', b'a', b'g', b's', 0x9f, 0x61, b'x', 0x61, b'y', 0xff,
    ]);
    data.extend_from_slice(&[
        0x64, b'b', b'l', b'o', b'b', 0x5f, 0x41, 0x01, 0x41, 0x02, 0xff,
    ]);
    data.extend_from_slice(&[0x66, b'n', b'e', b's', b't', b'e', b'd']);
    data.extend_from_slice(&[0x82, 0x82, 0x01, 0x02, 0xa1, 0x61, b'k', 0x20]);
    data.extend_from_slice(&[0x62, b'p', b'i', 0xfa, 0x40, 0x60, 0x00, 0x00]);
    data.extend_from_slice(&[0x62, b'o', b'k', 0xf5]);
    data.extend_from_slice(&[0x63, b'n', b'i', b'l', 0xf6]);
    data.extend_from_slice(&[
        0x64, b'w', b'h', b'e', b'n', 0xc1, 0x1a, 0x51, 0x4b, 0x67, 0xb0,
    ]);
    assert_equivalent(&data);
}

#[test]
fn equivalent_on_indefinite_only() {
    // [_ [_ 1, 2], {_ "a": (_ "b", "c")}]
    let data = [
        0x9f, 0x9f, 0x01, 0x02, 0xff, 0xbf, 0x61, b'a', 0x7f, 0x61, b'b', 0x61, b'c', 0xff, 0xff,
        0xff,
    ];
    assert_equivalent(&data);
}

#[test]
fn equivalent_on_scalar_stream() {
    let mut data = Vec::new();
    for i in 0..500u64 {
        data.extend_from_slice(&[0x1a]);
        data.extend_from_slice(&(i as u32).to_be_bytes());
        data.extend_from_slice(&[0xf9, 0x3c, 0x00]); // 1.0f16
        data.extend_from_slice(&[0x60]); // ""
    }
    assert_equivalent(&data);
}

#[test]
fn baseline_and_streaming_agree_on_roundtrip() {
    let data = [0x83, 0x01, 0x82, 0x02, 0x03, 0x9f, 0xff];
    let (v, n) = baseline::parse(&data).expect("parse");
    assert_eq!(n, data.len());
    let got = streaming_values(&data);
    assert_eq!(got, vec![v]);
}
