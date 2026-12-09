//! Deterministic random-byte differential coverage.

mod common;

use common::{Rng, fixed_chunks, parse_chunks, random_chunks};

#[test]
fn random_byte_streams_have_chunk_invariant_outcome() {
    let mut source = Rng(0xF00D_5EED);

    for case in 0..2_000 {
        let len = source.below(192);
        let data: Vec<u8> = (0..len).map(|_| source.next() as u8).collect();

        let whole = parse_chunks(&[&data]);
        let byte_by_byte = parse_chunks(&fixed_chunks(&data, 1));
        assert_eq!(
            byte_by_byte, whole,
            "byte chunking diverged on case {case}: {data:?}"
        );

        let mut chunk_rng = Rng(0x1234_0000 ^ case as u64);
        let chunks = random_chunks(&data, &mut chunk_rng, 13);
        let random = parse_chunks(&chunks);
        assert_eq!(
            random, whole,
            "random chunking diverged on case {case}: {data:?}"
        );
    }
}

#[test]
fn structured_mutations_never_panic_and_stay_chunk_invariant() {
    let seeds = [
        b"{\"a\":[1,2.5e-3,true,null],\"b\":\"\\uD83D\\uDE00\"}".to_vec(),
        b"[\"\xc3\xa9\",-0.0001,{\"k\":\"v\"}]".to_vec(),
        b"{\"x\":\"half".to_vec(),
    ];
    let mut rng = Rng(0xBEEF);

    for base in seeds {
        for mutation in 0..500 {
            let mut data = base.clone();
            for _ in 0..rng.below(4) {
                if !data.is_empty() {
                    let at = rng.below(data.len());
                    match rng.below(3) {
                        0 => data[at] = rng.next() as u8,
                        1 => data.insert(at, rng.next() as u8),
                        _ => {
                            if data.len() > 1 {
                                data.remove(at);
                            }
                        }
                    }
                }
            }

            let whole = parse_chunks(&[&data]);
            let byte = parse_chunks(&fixed_chunks(&data, 1));
            assert_eq!(byte, whole, "mutation {mutation} diverged: {data:?}");
        }
    }
}
