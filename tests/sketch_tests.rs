use distinct_summary::{FastSketch, PackedSketch, FAST_ENCODED_BYTES, PACKED_ENCODED_BYTES};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[test]
fn encoded_sizes_within_limit() {
    assert!(FAST_ENCODED_BYTES <= 8192);
    assert!(PACKED_ENCODED_BYTES <= 8192);
    assert_eq!(FastSketch::new().encode().len(), FAST_ENCODED_BYTES);
    assert_eq!(PackedSketch::new().encode().len(), PACKED_ENCODED_BYTES);
}

#[test]
fn merge_is_order_invariant() {
    let mut rng = Rng(42);
    let shards: Vec<FastSketch> = (0..8)
        .map(|_| {
            let mut s = FastSketch::new();
            for _ in 0..5000 {
                s.add_u64(rng.next());
            }
            s
        })
        .collect();
    let mut forward = FastSketch::new();
    for s in &shards {
        forward.merge(s);
    }
    let mut reverse = FastSketch::new();
    for s in shards.iter().rev() {
        reverse.merge(s);
    }
    assert_eq!(forward.registers(), reverse.registers());
    assert_eq!(forward.estimate(), reverse.estimate());
}

#[test]
fn duplicates_and_self_merge_are_noops() {
    let mut s = FastSketch::new();
    for i in 0..10000u64 {
        s.add_u64(i);
    }
    let before = *s.registers();
    for i in 0..10000u64 {
        s.add_u64(i);
    }
    assert_eq!(*s.registers(), before);
    let snapshot = s.clone();
    s.merge(&snapshot);
    assert_eq!(*s.registers(), before);
}

#[test]
fn packed_and_fast_registers_match() {
    let mut rng = Rng(7);
    let mut fast = FastSketch::new();
    let mut packed = PackedSketch::new();
    for _ in 0..50000 {
        let h = rng.next();
        fast.add_u64(h);
        packed.add_u64(h);
    }
    assert_eq!(*fast.registers(), packed.to_registers());
    assert_eq!(fast.estimate(), packed.estimate());
}

#[test]
fn encode_decode_roundtrip() {
    let mut s = FastSketch::new();
    for i in 0..1000u64 {
        s.add_u64(i);
    }
    let decoded = FastSketch::decode(&s.encode()).expect("decode");
    assert_eq!(decoded.registers(), s.registers());
    let mut corrupted = s.encode();
    corrupted[100] ^= 0xff;
    assert!(FastSketch::decode(&corrupted).is_none());
}

#[test]
fn accuracy_sanity() {
    for &n in &[1000u64, 20000, 100000] {
        let mut s = FastSketch::new();
        for i in 0..n {
            s.add_u64(i);
        }
        let est = s.estimate() as f64;
        let err = (est - n as f64).abs() / n as f64;
        assert!(err < 0.05, "n={n} est={est} err={err}");
    }
    assert_eq!(FastSketch::new().estimate(), 0);
}
