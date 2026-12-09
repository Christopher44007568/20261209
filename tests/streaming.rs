use cbor_stream::{Decoder, Event};

fn own(ev: Event<'_>) -> Event<'static> {
    match ev {
        Event::Uint(n) => Event::Uint(n),
        Event::Nint(n) => Event::Nint(n),
        Event::Bytes(b) => Event::Bytes(Box::leak(b.to_vec().into_boxed_slice())),
        Event::BytesStartIndef => Event::BytesStartIndef,
        Event::BytesChunk(b) => Event::BytesChunk(Box::leak(b.to_vec().into_boxed_slice())),
        Event::Text(t) => Event::Text(Box::leak(t.to_owned().into_boxed_str())),
        Event::TextStartIndef => Event::TextStartIndef,
        Event::TextChunk(t) => Event::TextChunk(Box::leak(t.to_owned().into_boxed_str())),
        Event::ArrayStart(n) => Event::ArrayStart(n),
        Event::ArrayStartIndef => Event::ArrayStartIndef,
        Event::MapStart(n) => Event::MapStart(n),
        Event::MapStartIndef => Event::MapStartIndef,
        Event::ContainerEnd => Event::ContainerEnd,
        Event::Tag(n) => Event::Tag(n),
        Event::Simple(v) => Event::Simple(v),
        Event::Bool(b) => Event::Bool(b),
        Event::Null => Event::Null,
        Event::Undefined => Event::Undefined,
        Event::Float16(f) => Event::Float16(f),
        Event::Float32(f) => Event::Float32(f),
        Event::Float64(f) => Event::Float64(f),
    }
}

/// Decode `data` fed in chunks of `chunk` bytes; collect owned events.
fn decode_chunked(data: &[u8], chunk: usize) -> Vec<Event<'static>> {
    let mut dec = Decoder::new();
    let mut out: Vec<Event<'static>> = Vec::new();
    let mut pos = 0usize; // next unconsumed byte
    let mut end = chunk.min(data.len());
    loop {
        let mut slice = &data[pos..end];
        while let Some(ev) = dec.next(&mut slice).expect("decode") {
            out.push(own(ev));
        }
        let consumed = end - pos - slice.len();
        pos += consumed;
        if pos == data.len() {
            break;
        }
        if consumed == 0 {
            // Decoder needs more bytes than the window holds: grow it.
            let grown = (end + chunk).min(data.len());
            if grown == end {
                panic!("decoder stuck with {} bytes buffered", end - pos);
            }
            end = grown;
        } else {
            end = (pos + chunk).min(data.len());
        }
    }
    dec.finish().expect("finish");
    out
}

/// Assert every chunking of `data` yields the same event stream.
fn assert_stable(data: &[u8], want: &[Event<'static>]) {
    for chunk in [1, 2, 3, 7, 64, data.len().max(1)] {
        let got = decode_chunked(data, chunk);
        assert_eq!(got, want, "chunk size {chunk}");
    }
}

#[test]
fn rfc8949_appendix_a_integers() {
    assert_stable(&[0x00], &[Event::Uint(0)]);
    assert_stable(&[0x17], &[Event::Uint(23)]);
    assert_stable(&[0x18, 0x18], &[Event::Uint(24)]);
    assert_stable(&[0x19, 0x03, 0xe8], &[Event::Uint(1000)]);
    assert_stable(
        &[0x1b, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
        &[Event::Uint(u64::MAX)],
    );
    assert_stable(&[0x20], &[Event::Nint(0)]);
    assert_stable(&[0x38, 0x63], &[Event::Nint(99)]);
}

#[test]
fn rfc8949_appendix_a_strings_and_floats() {
    assert_stable(&[0x40], &[Event::Bytes(b"")]);
    assert_stable(&[0x44, 1, 2, 3, 4], &[Event::Bytes(&[1, 2, 3, 4])]);
    assert_stable(&[0x60], &[Event::Text("")]);
    assert_stable(&[0x61, 0x61], &[Event::Text("a")]);
    assert_stable(&[0xf9, 0x3c, 0x00], &[Event::Float16(1.0)]);
    assert_stable(&[0xfa, 0x47, 0xc3, 0x50, 0x00], &[Event::Float32(100000.0)]);
    assert_stable(
        &[0xfb, 0x7e, 0x37, 0xe4, 0x3c, 0x88, 0x00, 0x75, 0x9c],
        &[Event::Float64(1.0e+300)],
    );
    assert_stable(&[0xf4], &[Event::Bool(false)]);
    assert_stable(&[0xf5], &[Event::Bool(true)]);
    assert_stable(&[0xf6], &[Event::Null]);
    assert_stable(&[0xf7], &[Event::Undefined]);
    assert_stable(&[0xf0], &[Event::Simple(16)]);
    assert_stable(&[0xf8, 0xff], &[Event::Simple(255)]);
}

#[test]
fn rfc8949_appendix_a_containers() {
    assert_stable(&[0x80], &[Event::ArrayStart(0), Event::ContainerEnd]);
    assert_stable(
        &[0x83, 0x01, 0x02, 0x03],
        &[
            Event::ArrayStart(3),
            Event::Uint(1),
            Event::Uint(2),
            Event::Uint(3),
            Event::ContainerEnd,
        ],
    );
    // [1, [2, 3], [4, 5]]
    assert_stable(
        &[0x83, 0x01, 0x82, 0x02, 0x03, 0x82, 0x04, 0x05],
        &[
            Event::ArrayStart(3),
            Event::Uint(1),
            Event::ArrayStart(2),
            Event::Uint(2),
            Event::Uint(3),
            Event::ContainerEnd,
            Event::ArrayStart(2),
            Event::Uint(4),
            Event::Uint(5),
            Event::ContainerEnd,
            Event::ContainerEnd,
        ],
    );
    // {"a": 1, "b": [2, 3]}
    assert_stable(
        &[0xa2, 0x61, 0x61, 0x01, 0x61, 0x62, 0x82, 0x02, 0x03],
        &[
            Event::MapStart(2),
            Event::Text("a"),
            Event::Uint(1),
            Event::Text("b"),
            Event::ArrayStart(2),
            Event::Uint(2),
            Event::Uint(3),
            Event::ContainerEnd,
            Event::ContainerEnd,
        ],
    );
    // tag(1) 1363896240.5
    assert_stable(
        &[0xc1, 0xfb, 0x41, 0xd4, 0x52, 0xd9, 0xec, 0x20, 0x00, 0x00],
        &[Event::Tag(1), Event::Float64(1363896240.5)],
    );
}

#[test]
fn indefinite_length_containers() {
    // [_ 1, [2, 3], [_ 4, 5]]
    assert_stable(
        &[0x9f, 0x01, 0x82, 0x02, 0x03, 0x9f, 0x04, 0x05, 0xff, 0xff],
        &[
            Event::ArrayStartIndef,
            Event::Uint(1),
            Event::ArrayStart(2),
            Event::Uint(2),
            Event::Uint(3),
            Event::ContainerEnd,
            Event::ArrayStartIndef,
            Event::Uint(4),
            Event::Uint(5),
            Event::ContainerEnd,
            Event::ContainerEnd,
        ],
    );
    // {_ "a": 1, "b": [_ 2, 3]}
    assert_stable(
        &[
            0xbf, 0x61, 0x61, 0x01, 0x61, 0x62, 0x9f, 0x02, 0x03, 0xff, 0xff,
        ],
        &[
            Event::MapStartIndef,
            Event::Text("a"),
            Event::Uint(1),
            Event::Text("b"),
            Event::ArrayStartIndef,
            Event::Uint(2),
            Event::Uint(3),
            Event::ContainerEnd,
            Event::ContainerEnd,
        ],
    );
}

#[test]
fn indefinite_length_strings() {
    // (_ 0x0102, 0x030405)
    assert_stable(
        &[0x5f, 0x42, 0x01, 0x02, 0x43, 0x03, 0x04, 0x05, 0xff],
        &[
            Event::BytesStartIndef,
            Event::BytesChunk(&[1, 2]),
            Event::BytesChunk(&[3, 4, 5]),
            Event::ContainerEnd,
        ],
    );
    // (_ "strea", "ming")
    assert_stable(
        &[
            0x7f, 0x65, b's', b't', b'r', b'e', b'a', 0x64, b'm', b'i', b'n', b'g', 0xff,
        ],
        &[
            Event::TextStartIndef,
            Event::TextChunk("strea"),
            Event::TextChunk("ming"),
            Event::ContainerEnd,
        ],
    );
    // Empty indefinite strings.
    assert_stable(
        &[0x5f, 0xff],
        &[Event::BytesStartIndef, Event::ContainerEnd],
    );
}

#[test]
fn stream_of_top_level_values() {
    let data = [0x01, 0x02, 0x61, b'x', 0x9f, 0xff];
    assert_stable(
        &data,
        &[
            Event::Uint(1),
            Event::Uint(2),
            Event::Text("x"),
            Event::ArrayStartIndef,
            Event::ContainerEnd,
        ],
    );
}

#[test]
fn deep_nesting_within_limit() {
    // 100 nested definite arrays, each holding one item.
    let mut data = vec![0x81u8; 100];
    data.push(0x00);
    let mut want = vec![Event::ArrayStart(1); 100];
    want.push(Event::Uint(0));
    want.extend(std::iter::repeat(Event::ContainerEnd).take(100));
    assert_stable(&data, &want);
}

#[test]
fn offset_tracks_absolute_position() {
    let data = [0x01, 0x02, 0x03];
    let mut dec = Decoder::new();
    let mut slice = &data[..];
    assert_eq!(dec.offset(), 0);
    dec.next(&mut slice).unwrap();
    assert_eq!(dec.offset(), 1);
    dec.next(&mut slice).unwrap();
    dec.next(&mut slice).unwrap();
    assert_eq!(dec.offset(), 3);
    assert!(dec.next(&mut slice).unwrap().is_none());
}
