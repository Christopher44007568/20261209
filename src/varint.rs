//! Unsigned LEB128 varint decoding (u64, at most 10 bytes).

/// Maximum encoded length of a u64 varint.
pub const MAX_VARINT_LEN: usize = 10;

/// Result of attempting to decode a varint from the front of a byte slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decode {
    /// Decoded value and its encoded length in bytes.
    Value { value: u64, len: usize },
    /// Ran out of bytes before the varint terminated.
    Incomplete,
    /// More than 10 bytes, or a 10th byte that overflows u64.
    /// `consumed` is 1 + the index of the offending byte.
    Overflow { consumed: usize },
}

/// Decode a varint from the front of `bytes`.
#[inline(always)]
pub fn decode(bytes: &[u8]) -> Decode {
    let mut value: u64 = 0;
    let mut shift: u32 = 0;
    let n = bytes.len().min(MAX_VARINT_LEN);
    let mut i = 0;
    while i < n {
        let byte = bytes[i];
        let low = (byte & 0x7f) as u64;
        if i == 9 && low > 1 {
            // 10th byte may only contribute bit 63.
            return Decode::Overflow { consumed: i + 1 };
        }
        value |= low << shift;
        if byte & 0x80 == 0 {
            return Decode::Value {
                value,
                len: i + 1,
            };
        }
        shift += 7;
        i += 1;
    }
    if n == MAX_VARINT_LEN {
        Decode::Overflow {
            consumed: MAX_VARINT_LEN,
        }
    } else {
        Decode::Incomplete
    }
}

/// Encode `value` as LEB128 into `out`.
#[cfg(test)]
pub fn encode(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            return;
        }
    }
}
