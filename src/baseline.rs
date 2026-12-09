//! Baseline: a straightforward recursive DOM parser.
//!
//! This is the reference implementation used as the throughput baseline.
//! It builds an owned [`Value`] tree, allocating for every string, array,
//! and map — exactly the work the streaming decoder avoids.

use crate::error::Error;
use crate::value::Value;

const MAX_DEPTH: usize = 128;

/// Parse one CBOR item from the front of `data`.
/// Returns the value and the number of bytes consumed.
pub fn parse(data: &[u8]) -> Result<(Value, usize), Error> {
    parse_at(data, 0, 0)
}

/// Parse a stream of top-level items until `data` is exhausted.
pub fn parse_stream(data: &[u8]) -> Result<Vec<Value>, Error> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let (v, n) = parse_at(&data[pos..], pos as u64, 0)?;
        pos += n;
        out.push(v);
    }
    Ok(out)
}

fn parse_at(buf: &[u8], base: u64, depth: usize) -> Result<(Value, usize), Error> {
    if depth > MAX_DEPTH {
        return Err(Error::DepthLimit { offset: base });
    }
    if buf.is_empty() {
        return Err(Error::Truncated { offset: base });
    }
    let initial = buf[0];
    if initial == 0xff {
        return Err(Error::UnexpectedBreak { offset: base });
    }
    let major = initial >> 5;
    let ai = initial & 0x1f;
    let (arg, hlen) = read_arg(buf, ai, base)?;
    match major {
        0 => Ok((
            Value::Uint(arg.ok_or(Error::InvalidAdditional { offset: base })?),
            hlen,
        )),
        1 => Ok((
            Value::Nint(arg.ok_or(Error::InvalidAdditional { offset: base })?),
            hlen,
        )),
        2 => match arg {
            Some(n) => {
                let (data, len) = take(buf, hlen, n, base)?;
                Ok((Value::Bytes(data.to_vec()), len))
            }
            None => {
                let mut acc = Vec::new();
                let mut pos = hlen;
                loop {
                    let (chunk, n) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                    pos += n;
                    match chunk {
                        Value::Bytes(b) => acc.extend_from_slice(&b),
                        _ => {
                            return Err(Error::InvalidChunk {
                                offset: base + pos as u64,
                            })
                        }
                    }
                    if buf.get(pos) == Some(&0xff) {
                        return Ok((Value::Bytes(acc), pos + 1));
                    }
                }
            }
        },
        3 => match arg {
            Some(n) => {
                let (data, len) = take(buf, hlen, n, base)?;
                let text = std::str::from_utf8(data)
                    .map_err(|_| Error::InvalidUtf8 {
                        offset: base + hlen as u64,
                    })?
                    .to_owned();
                Ok((Value::Text(text), len))
            }
            None => {
                let mut acc = String::new();
                let mut pos = hlen;
                loop {
                    let (chunk, n) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                    pos += n;
                    match chunk {
                        Value::Text(t) => acc.push_str(&t),
                        _ => {
                            return Err(Error::InvalidChunk {
                                offset: base + pos as u64,
                            })
                        }
                    }
                    if buf.get(pos) == Some(&0xff) {
                        return Ok((Value::Text(acc), pos + 1));
                    }
                }
            }
        },
        4 => {
            let mut items = Vec::new();
            let mut pos = hlen;
            match arg {
                Some(n) => {
                    for _ in 0..n {
                        let (v, used) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                        pos += used;
                        items.push(v);
                    }
                }
                None => loop {
                    if buf.get(pos) == Some(&0xff) {
                        pos += 1;
                        break;
                    }
                    let (v, used) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                    pos += used;
                    items.push(v);
                },
            }
            Ok((Value::Array(items), pos))
        }
        5 => {
            let mut pairs = Vec::new();
            let mut pos = hlen;
            match arg {
                Some(n) => {
                    for _ in 0..n {
                        let (k, ku) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                        pos += ku;
                        let (v, vu) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                        pos += vu;
                        pairs.push((k, v));
                    }
                }
                None => loop {
                    if buf.get(pos) == Some(&0xff) {
                        pos += 1;
                        break;
                    }
                    let (k, ku) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                    pos += ku;
                    if buf.get(pos) == Some(&0xff) {
                        return Err(Error::UnexpectedBreak {
                            offset: base + pos as u64,
                        });
                    }
                    let (v, vu) = parse_at(&buf[pos..], base + pos as u64, depth + 1)?;
                    pos += vu;
                    pairs.push((k, v));
                },
            }
            Ok((Value::Map(pairs), pos))
        }
        6 => {
            let n = arg.ok_or(Error::InvalidAdditional { offset: base })?;
            let (inner, used) = parse_at(&buf[hlen..], base + hlen as u64, depth + 1)?;
            Ok((Value::Tag(n, Box::new(inner)), hlen + used))
        }
        7 => {
            let v = match ai {
                20 => Value::Bool(false),
                21 => Value::Bool(true),
                22 => Value::Null,
                23 => Value::Undefined,
                24 => Value::Simple(buf[1]),
                25 => Value::Float(half(&buf[1..3]) as f64),
                26 => Value::Float(f32::from_be_bytes(buf[1..5].try_into().unwrap()) as f64),
                27 => Value::Float(f64::from_be_bytes(buf[1..9].try_into().unwrap())),
                0..=19 => Value::Simple(ai),
                _ => return Err(Error::InvalidAdditional { offset: base }),
            };
            Ok((v, hlen))
        }
        _ => unreachable!(),
    }
}

fn read_arg(buf: &[u8], ai: u8, base: u64) -> Result<(Option<u64>, usize), Error> {
    let need = match ai {
        0..=23 => return Ok((Some(ai as u64), 1)),
        24 => 2,
        25 => 3,
        26 => 5,
        27 => 9,
        31 => return Ok((None, 1)),
        _ => return Err(Error::InvalidAdditional { offset: base }),
    };
    if buf.len() < need {
        return Err(Error::Truncated { offset: base });
    }
    let mut b = [0u8; 8];
    b[8 - (need - 1)..].copy_from_slice(&buf[1..need]);
    Ok((Some(u64::from_be_bytes(b)), need))
}

fn take(buf: &[u8], hlen: usize, n: u64, base: u64) -> Result<(&[u8], usize), Error> {
    let n = usize::try_from(n).map_err(|_| Error::LengthOverflow { offset: base })?;
    let total = hlen + n;
    if buf.len() < total {
        return Err(Error::Truncated { offset: base });
    }
    Ok((&buf[hlen..total], total))
}

fn half(b: &[u8]) -> f32 {
    let h = u16::from_be_bytes([b[0], b[1]]);
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x03ff) as f32;
    let v = match exp {
        0 => mant * f32::powi(2.0, -24),
        31 => {
            if mant == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1024.0 + mant) * f32::powi(2.0, exp as i32 - 25),
    };
    if sign == 1 {
        -v
    } else {
        v
    }
}
