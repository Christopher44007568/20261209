//! Cross-check scan results against naive per-row references.
use colfilter_core::format::{self, ColumnInput, DType};
use colfilter_core::scan::{self, Op, Threshold};

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn tmpfile(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("colfilter_test_{tag}_{}.colf", std::process::id()))
}

struct Cleanup(std::path::PathBuf);

impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn write_i64(path: &std::path::Path, data: &[i64]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    format::write_file(
        path,
        data.len() as u64,
        &[ColumnInput {
            name: "v",
            dtype: DType::I64,
            data: bytes,
            validity: None,
        }],
    )
    .unwrap();
}

/// Naive exact reference: compare i64 v against real-valued threshold t.
fn ref_cmp_i64(op: Op, v: i64, t: f64) -> bool {
    if t.is_nan() {
        return op == Op::Ne;
    }
    let two63 = 9.223372036854776e18f64;
    // Classify v vs t without precision loss.
    let (less, greater) = if t >= two63 {
        (true, false)
    } else if t < -two63 {
        (false, true)
    } else {
        let fl = t.floor();
        let fl_i = fl as i64;
        if t == fl {
            (v < fl_i, v > fl_i)
        } else {
            // Fractional: v < t iff v <= floor(t); v > t iff v > floor(t).
            (v <= fl_i, v > fl_i)
        }
    };
    match op {
        Op::Lt => less,
        Op::Le => less || (!less && !greater),
        Op::Gt => greater,
        Op::Ge => greater || (!less && !greater),
        Op::Eq => !less && !greater,
        Op::Ne => less || greater,
    }
}

#[test]
fn int_column_matches_reference() {
    let path = tmpfile("i64");
    let _g = Cleanup(path.clone());
    let mut state = 0xDEADBEEFu64;
    let data: Vec<i64> = (0..100_000)
        .map(|_| (xorshift(&mut state) % 2000) as i64 - 1000)
        .collect();
    write_i64(&path, &data);

    let thresholds = [
        Threshold::Float(-1000.0),
        Threshold::Float(-0.5),
        Threshold::Float(0.0),
        Threshold::Float(0.5),
        Threshold::Float(999.5),
        Threshold::Float(1000.0),
        Threshold::Float(1e30),
        Threshold::Float(-1e30),
        Threshold::Float(f64::NAN),
        Threshold::Int(-1000),
        Threshold::Int(0),
        Threshold::Int(999),
        Threshold::BigPos,
        Threshold::BigNeg,
    ];
    for op in [Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge] {
        for &thr in &thresholds {
            let t = match thr {
                Threshold::Float(f) => f,
                Threshold::Int(i) => i as f64,
                Threshold::BigPos => f64::INFINITY,
                Threshold::BigNeg => f64::NEG_INFINITY,
            };
            let want: Vec<u64> = (0..data.len())
                .filter(|&i| ref_cmp_i64(op, data[i], t))
                .map(|i| i as u64)
                .collect();
            let out = scan::scan_column(&path, "v", op, thr, true).unwrap();
            assert_eq!(out.count as usize, want.len(), "count op={op:?} thr={thr:?}");
            assert_eq!(out.indices.unwrap(), want, "indices op={op:?} thr={thr:?}");
        }
    }
}

#[test]
fn int_threshold_above_2pow53_is_exact() {
    // Values near 2^53 where f64 cannot distinguish adjacent integers.
    let path = tmpfile("big");
    let _g = Cleanup(path.clone());
    let base: i64 = 1 << 53;
    let data: Vec<i64> = vec![base - 1, base, base + 1, base + 2, i64::MAX, i64::MIN, 0];
    write_i64(&path, &data);

    let out = scan::scan_column(&path, "v", Op::Eq, Threshold::Int(base + 1), true).unwrap();
    assert_eq!(out.indices.unwrap(), vec![2]);
    let out = scan::scan_column(&path, "v", Op::Le, Threshold::Int(base + 1), true).unwrap();
    assert_eq!(out.indices.unwrap(), vec![0, 1, 2, 5, 6]);
    let out = scan::scan_column(&path, "v", Op::Eq, Threshold::Int(i64::MAX), true).unwrap();
    assert_eq!(out.indices.unwrap(), vec![4]);
    let out = scan::scan_column(&path, "v", Op::Ge, Threshold::Int(i64::MAX), true).unwrap();
    assert_eq!(out.indices.unwrap(), vec![4]);
    let out = scan::scan_column(&path, "v", Op::Lt, Threshold::BigPos, true).unwrap();
    assert_eq!(out.count as usize, data.len());
    let out = scan::scan_column(&path, "v", Op::Gt, Threshold::BigNeg, true).unwrap();
    assert_eq!(out.count as usize, data.len());
    let out = scan::scan_column(&path, "v", Op::Eq, Threshold::BigPos, true).unwrap();
    assert_eq!(out.count, 0);
}

#[test]
fn f64_column_int_threshold_exact() {
    let path = tmpfile("f64");
    let _g = Cleanup(path.clone());
    let data: Vec<f64> = vec![
        0.5,
        1.0,
        1.5,
        2.0,
        9.007199254740992e15, // 2^53
        9.007199254740994e15, // 2^53 + 2 (2^53 + 1 is not representable)
        f64::NAN,
        f64::INFINITY,
        -3.5,
    ];
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    format::write_file(
        &path,
        data.len() as u64,
        &[ColumnInput {
            name: "f",
            dtype: DType::F64,
            data: bytes,
            validity: None,
        }],
    )
    .unwrap();

    // 2^53+1 as integer threshold: exact compare must distinguish it
    // from 2^53 and 2^53+2 (an f64 threshold rounds it to 2^53).
    let t = Threshold::Int((1i64 << 53) + 1);
    let out = scan::scan_column(&path, "f", Op::Eq, t, true).unwrap();
    assert_eq!(out.indices.unwrap(), Vec::<u64>::new());
    let out = scan::scan_column(&path, "f", Op::Lt, t, true).unwrap();
    assert_eq!(out.indices.unwrap(), vec![0, 1, 2, 3, 4, 8]);
    let out = scan::scan_column(&path, "f", Op::Ge, t, true).unwrap();
    assert_eq!(out.indices.unwrap(), vec![5, 7]);
    // 2^53+2 is exactly representable and must match.
    let out = scan::scan_column(&path, "f", Op::Eq, Threshold::Int((1i64 << 53) + 2), true).unwrap();
    assert_eq!(out.indices.unwrap(), vec![5]);
    // NaN matches !=; only the exact 1.0 row is excluded.
    let out = scan::scan_column(&path, "f", Op::Ne, Threshold::Int(1), true).unwrap();
    assert_eq!(out.count as usize, data.len() - 1);
    let out = scan::scan_column(&path, "f", Op::Eq, Threshold::Float(f64::NAN), true).unwrap();
    assert_eq!(out.count, 0);
}

#[test]
fn scan_into_truncation_and_validity() {
    let path = tmpfile("into");
    let _g = Cleanup(path.clone());
    let data: Vec<i64> = (0..1000).collect();
    // Null out every even row.
    let mut validity = vec![0u8; 1000usize.div_ceil(8)];
    for i in 0..1000usize {
        if i % 2 == 1 {
            validity[i / 8] |= 1 << (i % 8);
        }
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    format::write_file(
        &path,
        1000,
        &[ColumnInput {
            name: "v",
            dtype: DType::I64,
            data: bytes,
            validity: Some(&validity),
        }],
    )
    .unwrap();

    // Only odd rows are valid; v < 10 matches odds 1,3,5,7,9.
    let mut buf = [0u64; 3];
    let count = scan::scan_column_into(&path, "v", Op::Lt, Threshold::Int(10), &mut buf).unwrap();
    assert_eq!(count, 5); // true count even though buffer holds 3
    assert_eq!(buf, [1, 3, 5]);

    let mut big = [0u64; 8];
    let count = scan::scan_column_into(&path, "v", Op::Lt, Threshold::Int(10), &mut big).unwrap();
    assert_eq!(count, 5);
    assert_eq!(&big[..5], [1, 3, 5, 7, 9]);
}

#[test]
fn empty_column_scans_empty() {
    let path = tmpfile("empty");
    let _g = Cleanup(path.clone());
    format::write_file(
        &path,
        0,
        &[ColumnInput {
            name: "e",
            dtype: DType::I64,
            data: &[],
            validity: None,
        }],
    )
    .unwrap();
    let out = scan::scan_column(&path, "e", Op::Ge, Threshold::Int(i64::MIN), true).unwrap();
    assert_eq!(out.count, 0);
    assert_eq!(out.indices.unwrap(), Vec::<u64>::new());
}
