//! On-disk columnar format.
//!
//! Layout (all little-endian):
//!   Header:   magic[8] | version u32 | flags u32 | num_rows u64 | num_cols u64 | data_start u64
//!   Records:  num_cols x COLUMN_RECORD_SIZE bytes
//!   Payload:  per-column data blobs and optional validity bitmaps

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"CLFLT001";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 40;
pub const COLUMN_RECORD_SIZE: usize = 96;
pub const MAX_NAME_LEN: usize = 55;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DType {
    I64 = 1,
    F64 = 2,
    I32 = 3,
    U8 = 4,
}

impl DType {
    pub fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            1 => Ok(DType::I64),
            2 => Ok(DType::F64),
            3 => Ok(DType::I32),
            4 => Ok(DType::U8),
            _ => Err(invalid(format!("unknown dtype tag {v}"))),
        }
    }

    pub fn size(self) -> usize {
        match self {
            DType::I64 | DType::F64 => 8,
            DType::I32 => 4,
            DType::U8 => 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ColumnMeta {
    pub name: String,
    pub dtype: DType,
    pub data_off: u64,
    pub data_len: u64,
    pub valid_off: u64, // 0 when no validity bitmap
    pub valid_len: u64,
}

impl ColumnMeta {
    pub fn has_validity(&self) -> bool {
        self.valid_len > 0
    }
}

#[derive(Clone, Debug)]
pub struct FileHeader {
    pub num_rows: u64,
    pub columns: Vec<ColumnMeta>,
}

pub fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub fn invalid_input(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

/// Column payload handed to the writer as a byte slice plus dtype.
pub struct ColumnInput<'a> {
    pub name: &'a str,
    pub dtype: DType,
    /// Raw little-endian element bytes; len must be num_rows * dtype.size().
    pub data: &'a [u8],
    /// Optional validity bitmap, ceil(num_rows / 8) bytes; 0 bit = null.
    pub validity: Option<&'a [u8]>,
}

pub fn write_file(path: &Path, num_rows: u64, columns: &[ColumnInput]) -> io::Result<()> {
    let num_cols = columns.len() as u64;
    let data_start = (HEADER_SIZE + columns.len() * COLUMN_RECORD_SIZE) as u64;

    let mut metas: Vec<ColumnMeta> = Vec::with_capacity(columns.len());
    let mut offset = data_start;
    for col in columns {
        if col.name.len() > MAX_NAME_LEN {
            return Err(invalid_input(format!(
                "column name {:?} exceeds {MAX_NAME_LEN} bytes",
                col.name
            )));
        }
        let expect = num_rows * col.dtype.size() as u64;
        // A zero-length payload is allowed: it marks an "empty column"
        // that contributes no rows to any scan.
        if col.data.len() as u64 != expect && !col.data.is_empty() {
            return Err(invalid_input(format!(
                "column {:?}: data is {} bytes, expected {expect} for {num_rows} rows (or 0 for an empty column)",
                col.name,
                col.data.len()
            )));
        }
        let (valid_off, valid_len) = match col.validity {
            Some(bits) => {
                let expect_bits = num_rows.div_ceil(8);
                if bits.len() as u64 != expect_bits {
                    return Err(invalid_input(format!(
                        "column {:?}: validity is {} bytes, expected {expect_bits}",
                        col.name,
                        bits.len()
                    )));
                }
                let off = offset;
                offset += bits.len() as u64;
                (off, bits.len() as u64)
            }
            None => (0, 0),
        };
        let data_off = offset;
        offset += col.data.len() as u64;
        metas.push(ColumnMeta {
            name: col.name.to_string(),
            dtype: col.dtype,
            data_off,
            data_len: col.data.len() as u64,
            valid_off,
            valid_len,
        });
    }

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&0u32.to_le_bytes())?;
    w.write_all(&num_rows.to_le_bytes())?;
    w.write_all(&num_cols.to_le_bytes())?;
    w.write_all(&data_start.to_le_bytes())?;

    for (col, meta) in columns.iter().zip(metas.iter()) {
        let mut rec = [0u8; COLUMN_RECORD_SIZE];
        rec[0..4].copy_from_slice(&(col.name.len() as u32).to_le_bytes());
        rec[4] = col.dtype as u8;
        rec[5] = u8::from(meta.has_validity());
        rec[8..16].copy_from_slice(&meta.data_off.to_le_bytes());
        rec[16..24].copy_from_slice(&meta.data_len.to_le_bytes());
        rec[24..32].copy_from_slice(&meta.valid_off.to_le_bytes());
        rec[32..40].copy_from_slice(&meta.valid_len.to_le_bytes());
        rec[40..40 + col.name.len()].copy_from_slice(col.name.as_bytes());
        w.write_all(&rec)?;
    }

    for (col, meta) in columns.iter().zip(metas.iter()) {
        if let Some(bits) = col.validity {
            w.write_all(bits)?;
        }
        let _ = meta;
        w.write_all(col.data)?;
    }
    w.flush()?;
    Ok(())
}

pub fn read_header(file: &mut File) -> io::Result<FileHeader> {
    file.seek(SeekFrom::Start(0))?;
    let mut head = [0u8; HEADER_SIZE];
    file.read_exact(&mut head)?;
    if &head[0..8] != MAGIC {
        return Err(invalid("bad magic: not a colfilter file".into()));
    }
    let version = u32::from_le_bytes(head[8..12].try_into().unwrap());
    if version != VERSION {
        return Err(invalid(format!("unsupported version {version}")));
    }
    let num_rows = u64::from_le_bytes(head[16..24].try_into().unwrap());
    let num_cols = u64::from_le_bytes(head[24..32].try_into().unwrap());
    if num_cols > 1_000_000 {
        return Err(invalid(format!("implausible column count {num_cols}")));
    }

    let mut columns = Vec::with_capacity(num_cols as usize);
    let mut rec = [0u8; COLUMN_RECORD_SIZE];
    for _ in 0..num_cols {
        file.read_exact(&mut rec)?;
        let name_len = u32::from_le_bytes(rec[0..4].try_into().unwrap()) as usize;
        if name_len > MAX_NAME_LEN {
            return Err(invalid(format!("column name length {name_len} out of range")));
        }
        let dtype = DType::from_u8(rec[4])?;
        let has_validity = rec[5] & 1 != 0;
        let data_off = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        let data_len = u64::from_le_bytes(rec[16..24].try_into().unwrap());
        let valid_off = u64::from_le_bytes(rec[24..32].try_into().unwrap());
        let valid_len = u64::from_le_bytes(rec[32..40].try_into().unwrap());
        if data_len != num_rows * dtype.size() as u64 && data_len != 0 {
            return Err(invalid("column data length does not match row count".into()));
        }
        let name = std::str::from_utf8(&rec[40..40 + name_len])
            .map_err(|_| invalid("column name is not valid UTF-8".into()))?
            .to_string();
        columns.push(ColumnMeta {
            name,
            dtype,
            data_off,
            data_len,
            valid_off: if has_validity { valid_off } else { 0 },
            valid_len: if has_validity { valid_len } else { 0 },
        });
    }
    Ok(FileHeader { num_rows, columns })
}
