//! Chunked streaming scan kernels with exact predicate semantics.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use crate::format::{self, ColumnMeta, DType};

/// Rows per streaming chunk. Multiple of 64 so validity bitmap reads stay
/// byte-aligned. 1<<19 i64 elements = 4 MiB per chunk buffer.
pub const CHUNK_ROWS: usize = 1 << 19;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Op {
    pub fn parse(s: &str) -> io::Result<Op> {
        match s {
            "==" | "eq" => Ok(Op::Eq),
            "!=" | "ne" => Ok(Op::Ne),
            "<" | "lt" => Ok(Op::Lt),
            "<=" | "le" => Ok(Op::Le),
            ">" | "gt" => Ok(Op::Gt),
            ">=" | "ge" => Ok(Op::Ge),
            _ => Err(format::invalid_input(format!("unknown operator {s:?}"))),
        }
    }
}

/// Scan threshold. Integer thresholds stay exact (no f64 round-trip);
/// Python ints outside i64 become `BigPos`/`BigNeg` sentinels.
#[derive(Clone, Copy, Debug)]
pub enum Threshold {
    Int(i64),
    /// Integer larger than i64::MAX.
    BigPos,
    /// Integer smaller than i64::MIN.
    BigNeg,
    Float(f64),
}

/// Predicate over integer columns, resolved once so per-row comparisons
/// stay in the exact integer domain.
#[derive(Clone, Copy, Debug)]
pub enum IntPred {
    Eq(i64),
    Ne(i64),
    Lt(i64),
    Le(i64),
    Gt(i64),
    Ge(i64),
    All,
    None,
}

/// Resolve `op`/`threshold` for an integer column with element range
/// `[type_min, type_max]` into an exact integer predicate.
pub fn resolve_int_pred(op: Op, threshold: Threshold, type_min: i64, type_max: i64) -> IntPred {
    match threshold {
        Threshold::Int(t) => resolve_int_pred_int(op, t, type_min, type_max),
        Threshold::BigPos => match op {
            Op::Lt | Op::Le | Op::Ne => IntPred::All,
            Op::Gt | Op::Ge | Op::Eq => IntPred::None,
        },
        Threshold::BigNeg => match op {
            Op::Lt | Op::Le | Op::Eq => IntPred::None,
            Op::Gt | Op::Ge | Op::Ne => IntPred::All,
        },
        Threshold::Float(value) => resolve_int_pred_float(op, value, type_min, type_max),
    }
}

fn resolve_int_pred_int(op: Op, t: i64, type_min: i64, type_max: i64) -> IntPred {
    if t < type_min {
        return match op {
            Op::Lt | Op::Le | Op::Eq => IntPred::None,
            Op::Gt | Op::Ge | Op::Ne => IntPred::All,
        };
    }
    if t > type_max {
        return match op {
            Op::Lt | Op::Le | Op::Ne => IntPred::All,
            Op::Gt | Op::Ge | Op::Eq => IntPred::None,
        };
    }
    match op {
        Op::Eq => IntPred::Eq(t),
        Op::Ne => IntPred::Ne(t),
        Op::Lt => IntPred::Lt(t),
        Op::Le => IntPred::Le(t),
        Op::Gt => IntPred::Gt(t),
        Op::Ge => IntPred::Ge(t),
    }
}

fn resolve_int_pred_float(op: Op, value: f64, type_min: i64, type_max: i64) -> IntPred {
    if value.is_nan() {
        return match op {
            Op::Ne => IntPred::All,
            _ => IntPred::None,
        };
    }
    let lo = type_min as f64; // exact for i32/u8; -2^63 exact for i64
    let hi = type_max as f64; // exact for i32/u8; rounds to 2^63 for i64
    if value < lo {
        return match op {
            Op::Lt | Op::Le | Op::Eq => IntPred::None,
            Op::Gt | Op::Ge | Op::Ne => IntPred::All,
        };
    }
    if value >= hi {
        // value >= 2^63 (i64) or > type_max: every element is < value.
        let above = value > hi || type_max == i64::MAX;
        if above {
            return match op {
                Op::Lt | Op::Le | Op::Ne => IntPred::All,
                Op::Gt | Op::Ge | Op::Eq => IntPred::None,
            };
        }
        // value == type_max exactly (i32/u8 only): integral, handled below.
    }
    let floor = value.floor();
    let f = floor as i64;
    let integral = floor == value;
    if integral {
        let f = f.clamp(type_min, type_max);
        return match op {
            Op::Eq => IntPred::Eq(f),
            Op::Ne => IntPred::Ne(f),
            Op::Lt => IntPred::Lt(f),
            Op::Le => IntPred::Le(f),
            Op::Gt => IntPred::Gt(f),
            Op::Ge => IntPred::Ge(f),
        };
    }
    // Fractional threshold: v < t <=> v <= floor(t); v > t <=> v >= floor(t)+1.
    match op {
        Op::Eq => IntPred::None,
        Op::Ne => IntPred::All,
        Op::Lt | Op::Le => {
            if f < type_min {
                IntPred::None
            } else {
                IntPred::Le(f.min(type_max))
            }
        }
        Op::Gt | Op::Ge => {
            if f >= type_max {
                IntPred::None
            } else {
                IntPred::Ge((f + 1).max(type_min))
            }
        }
    }
}

impl IntPred {
    #[inline(always)]
    fn test<T: Into<i64> + Copy>(self, v: T) -> bool {
        let x = v.into();
        match self {
            IntPred::Eq(t) => x == t,
            IntPred::Ne(t) => x != t,
            IntPred::Lt(t) => x < t,
            IntPred::Le(t) => x <= t,
            IntPred::Gt(t) => x > t,
            IntPred::Ge(t) => x >= t,
            IntPred::All => true,
            IntPred::None => false,
        }
    }
}

/// Predicate over f64 columns. Integer thresholds are compared exactly
/// (no precision loss for |t| > 2^53); NaN rows never match except `!=`.
#[derive(Clone, Copy, Debug)]
pub enum FloatPred {
    Eq(f64),
    Ne(f64),
    Lt(f64),
    Le(f64),
    Gt(f64),
    Ge(f64),
    IntEq(i64),
    IntNe(i64),
    IntLt(i64),
    IntLe(i64),
    IntGt(i64),
    IntGe(i64),
    All,
    None,
    /// Matches every non-NaN value (used for huge integer thresholds).
    NotNaN,
}

const TWO63: f64 = 9.223372036854776e18; // 2^63, exact

impl FloatPred {
    pub fn new(op: Op, threshold: Threshold) -> FloatPred {
        match threshold {
            Threshold::Float(value) => match op {
                Op::Eq => FloatPred::Eq(value),
                Op::Ne => FloatPred::Ne(value),
                Op::Lt => FloatPred::Lt(value),
                Op::Le => FloatPred::Le(value),
                Op::Gt => FloatPred::Gt(value),
                Op::Ge => FloatPred::Ge(value),
            },
            Threshold::Int(t) => match op {
                Op::Eq => FloatPred::IntEq(t),
                Op::Ne => FloatPred::IntNe(t),
                Op::Lt => FloatPred::IntLt(t),
                Op::Le => FloatPred::IntLe(t),
                Op::Gt => FloatPred::IntGt(t),
                Op::Ge => FloatPred::IntGe(t),
            },
            Threshold::BigPos => match op {
                Op::Lt | Op::Le => FloatPred::NotNaN,
                Op::Ne => FloatPred::All,
                Op::Gt | Op::Ge | Op::Eq => FloatPred::None,
            },
            Threshold::BigNeg => match op {
                Op::Gt | Op::Ge => FloatPred::NotNaN,
                Op::Ne => FloatPred::All,
                Op::Lt | Op::Le | Op::Eq => FloatPred::None,
            },
        }
    }

    #[inline(always)]
    fn test(self, v: f64) -> bool {
        match self {
            FloatPred::Eq(t) => v == t,
            FloatPred::Ne(t) => v != t,
            FloatPred::Lt(t) => v < t,
            FloatPred::Le(t) => v <= t,
            FloatPred::Gt(t) => v > t,
            FloatPred::Ge(t) => v >= t,
            FloatPred::IntEq(t) => {
                v >= -TWO63 && v < TWO63 && v.fract() == 0.0 && (v as i64) == t
            }
            FloatPred::IntNe(t) => {
                !(v >= -TWO63 && v < TWO63 && v.fract() == 0.0 && (v as i64) == t)
            }
            FloatPred::IntLt(t) => {
                if v < -TWO63 {
                    true
                } else if v >= TWO63 || v.is_nan() {
                    false
                } else {
                    (v.floor() as i64) < t
                }
            }
            FloatPred::IntLe(t) => {
                if v < -TWO63 {
                    true
                } else if v >= TWO63 || v.is_nan() {
                    false
                } else {
                    (v.ceil() as i64) <= t
                }
            }
            FloatPred::IntGt(t) => {
                if v >= TWO63 {
                    true
                } else if v < -TWO63 || v.is_nan() {
                    false
                } else {
                    (v.ceil() as i64) > t
                }
            }
            FloatPred::IntGe(t) => {
                if v >= TWO63 {
                    true
                } else if v < -TWO63 || v.is_nan() {
                    false
                } else {
                    (v.floor() as i64) >= t
                }
            }
            FloatPred::All => true,
            FloatPred::None => false,
            FloatPred::NotNaN => !v.is_nan(),
        }
    }
}

pub struct ScanOutcome {
    pub count: u64,
    /// Matching row indices, only populated when `collect` was requested.
    pub indices: Option<Vec<u64>>,
    /// Total payload bytes read from disk (for throughput reporting).
    pub bytes_scanned: u64,
}

/// Destination for matching row indices.
enum IndexSink<'a> {
    /// Growable result vector (chunk capacity reserved up front).
    Vec(&'a mut Vec<u64>),
    /// Caller-provided fixed buffer; overflow rows are counted but not
    /// written (excess writes land on a scratch slot, never out of bounds).
    Slice(&'a mut [u64]),
}

impl IndexSink<'_> {
    /// Returns (write pointer, writable capacity from that pointer).
    #[inline(always)]
    fn ptr_cap(&mut self) -> (*mut u64, usize) {
        match self {
            IndexSink::Vec(v) => {
                let used = v.len();
                let cap = v.capacity();
                (unsafe { v.as_mut_ptr().add(used) }, cap - used)
            }
            IndexSink::Slice(s) => (s.as_mut_ptr(), s.len()),
        }
    }

    #[inline(always)]
    fn commit(&mut self, written: usize) {
        match self {
            IndexSink::Vec(v) => {
                debug_assert!(v.len() + written <= v.capacity());
                unsafe { v.set_len(v.len() + written) };
            }
            IndexSink::Slice(s) => {
                let keep = written.min(s.len());
                let tmp = std::mem::take(s);
                *s = &mut tmp[keep..];
            }
        }
    }
}

/// Scan one column of `path` with `op`/`value`, streaming in fixed-size
/// chunks so resident memory stays bounded regardless of file size.
pub fn scan_column(
    path: &Path,
    column: &str,
    op: Op,
    threshold: Threshold,
    collect: bool,
) -> io::Result<ScanOutcome> {
    let mut indices = collect.then(Vec::new);
    let (count, bytes_scanned) = match indices.as_mut() {
        Some(v) => scan_impl(path, column, op, threshold, Some(IndexSink::Vec(v)))?,
        None => scan_impl(path, column, op, threshold, None)?,
    };
    Ok(ScanOutcome {
        count,
        indices,
        bytes_scanned,
    })
}

/// Scan like [`scan_column`], writing matching row indices into a
/// caller-provided buffer. Returns the total hit count; when it exceeds
/// `out.len()`, the buffer holds only the first `out.len()` indices.
pub fn scan_column_into(
    path: &Path,
    column: &str,
    op: Op,
    threshold: Threshold,
    out: &mut [u64],
) -> io::Result<u64> {
    let (count, _) = scan_impl(path, column, op, threshold, Some(IndexSink::Slice(out)))?;
    Ok(count)
}

fn scan_impl(
    path: &Path,
    column: &str,
    op: Op,
    threshold: Threshold,
    mut sink: Option<IndexSink>,
) -> io::Result<(u64, u64)> {
    let mut file = File::open(path)?;
    let header = format::read_header(&mut file)?;
    let meta = header
        .columns
        .iter()
        .find(|c| c.name == column)
        .ok_or_else(|| format::invalid_input(format!("no column named {column:?}")))?
        .clone();

    // Empty columns (zero payload) never produce hits.
    let num_rows = if meta.data_len == 0 {
        0
    } else {
        header.num_rows as usize
    };
    let bytes_scanned = meta.data_len + meta.valid_len;
    if num_rows == 0 {
        return Ok((0, bytes_scanned));
    }
    let mut count = 0u64;

    // Fixed chunk size (multiple of 64) keeps validity reads byte-aligned;
    // only the final chunk may be shorter.
    let chunk_rows = CHUNK_ROWS;
    let mut valid_buf = if meta.has_validity() {
        vec![0u8; chunk_rows / 8]
    } else {
        Vec::new()
    };

    macro_rules! run {
        ($ty:ty, $pred:expr) => {
            scan_typed::<$ty>(
                &mut file,
                &meta,
                num_rows,
                chunk_rows,
                &mut valid_buf,
                $pred,
                &mut count,
                &mut sink,
            )?;
        };
    }

    match meta.dtype {
        DType::I64 => {
            let p = resolve_int_pred(op, threshold, i64::MIN, i64::MAX);
            run!(i64, move |v: i64| p.test(v));
        }
        DType::I32 => {
            let p = resolve_int_pred(op, threshold, i32::MIN as i64, i32::MAX as i64);
            run!(i32, move |v: i32| p.test(v));
        }
        DType::U8 => {
            let p = resolve_int_pred(op, threshold, u8::MIN as i64, u8::MAX as i64);
            run!(u8, move |v: u8| p.test(v));
        }
        DType::F64 => {
            let p = FloatPred::new(op, threshold);
            run!(f64, move |v: f64| p.test(v));
        }
    }
    Ok((count, bytes_scanned))
}

fn scan_typed<T: Copy + Default>(
    file: &mut File,
    meta: &ColumnMeta,
    num_rows: usize,
    chunk_rows: usize,
    valid_buf: &mut [u8],
    pred: impl Fn(T) -> bool,
    count: &mut u64,
    sink: &mut Option<IndexSink>,
) -> io::Result<()> {
    let elem = std::mem::size_of::<T>();
    // Typed buffer: correct alignment for T, allocated once and reused.
    let mut buf: Vec<T> = vec![T::default(); chunk_rows];
    let mut row0 = 0usize;
    while row0 < num_rows {
        let rows = chunk_rows.min(num_rows - row0);
        file.seek(SeekFrom::Start(meta.data_off + (row0 * elem) as u64))?;
        let byte_view =
            unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, rows * elem) };
        file.read_exact(byte_view)?;
        let typed: &[T] = &buf[..rows];

        if meta.has_validity() {
            let vbytes = rows.div_ceil(8);
            let valid = &mut valid_buf[..vbytes];
            file.seek(SeekFrom::Start(meta.valid_off + (row0 / 8) as u64))?;
            file.read_exact(valid)?;
            process_chunk_valid(typed, valid, row0 as u64, &pred, count, sink);
        } else {
            process_chunk(typed, row0 as u64, &pred, count, sink);
        }
        row0 += rows;
    }
    Ok(())
}

fn process_chunk<T: Copy>(
    data: &[T],
    base: u64,
    pred: &impl Fn(T) -> bool,
    count: &mut u64,
    sink: &mut Option<IndexSink>,
) {
    let mut hits = 0usize;
    if let Some(sink) = sink.as_mut() {
        if let IndexSink::Vec(v) = sink {
            v.reserve(data.len());
        }
        let (ptr, cap) = sink.ptr_cap();
        if cap >= data.len() {
            // Fast path: room for every row, write unconditionally.
            for (i, &v) in data.iter().enumerate() {
                unsafe { ptr.add(hits).write(base + i as u64) };
                hits += pred(v) as usize;
            }
        } else {
            // Overflow path: excess writes go to a scratch slot so the
            // stored prefix stays intact; hits keeps the true count.
            let mut dummy = 0u64;
            for (i, &v) in data.iter().enumerate() {
                let dst = if hits < cap { unsafe { ptr.add(hits) } } else { &mut dummy };
                unsafe { dst.write(base + i as u64) };
                hits += pred(v) as usize;
            }
        }
        sink.commit(hits);
    } else {
        for &v in data {
            hits += pred(v) as usize;
        }
    }
    *count += hits as u64;
}

fn process_chunk_valid<T: Copy>(
    data: &[T],
    valid: &[u8],
    base: u64,
    pred: &impl Fn(T) -> bool,
    count: &mut u64,
    sink: &mut Option<IndexSink>,
) {
    let mut hits = 0usize;
    if let Some(sink) = sink.as_mut() {
        if let IndexSink::Vec(v) = sink {
            v.reserve(data.len());
        }
        let (ptr, cap) = sink.ptr_cap();
        if cap >= data.len() {
            for (i, &v) in data.iter().enumerate() {
                let is_valid = valid[i / 8] >> (i % 8) & 1 != 0;
                unsafe { ptr.add(hits).write(base + i as u64) };
                hits += (is_valid && pred(v)) as usize;
            }
        } else {
            let mut dummy = 0u64;
            for (i, &v) in data.iter().enumerate() {
                let is_valid = valid[i / 8] >> (i % 8) & 1 != 0;
                let dst = if hits < cap { unsafe { ptr.add(hits) } } else { &mut dummy };
                unsafe { dst.write(base + i as u64) };
                hits += (is_valid && pred(v)) as usize;
            }
        }
        sink.commit(hits);
    } else {
        for (i, &v) in data.iter().enumerate() {
            let is_valid = valid[i / 8] >> (i % 8) & 1 != 0;
            hits += (is_valid && pred(v)) as usize;
        }
    }
    *count += hits as u64;
}
