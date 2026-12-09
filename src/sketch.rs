use crate::hash;

pub const REGISTER_COUNT: usize = 8160;
pub const HEADER_BYTES: usize = 32;
pub const FAST_ENCODED_BYTES: usize = HEADER_BYTES + REGISTER_COUNT;
pub const PACKED_PAYLOAD_BYTES: usize = REGISTER_COUNT * 6 / 8;
pub const PACKED_ENCODED_BYTES: usize = HEADER_BYTES + PACKED_PAYLOAD_BYTES;

const MAGIC: [u8; 4] = *b"DCSK";
const VERSION: u8 = 1;
const FORMAT_FAST_U8: u8 = 1;
const FORMAT_PACKED6: u8 = 2;
const MAX_RHO: u8 = 63;

#[inline]
fn index_and_rho(h: u64) -> (usize, u8) {
    let idx = ((h as u128 * REGISTER_COUNT as u128) >> 64) as usize;
    let rho = (h.trailing_zeros() + 1).min(MAX_RHO as u32) as u8;
    (idx, rho)
}

pub fn estimate_from_registers(registers: &[u8]) -> u64 {
    let m = REGISTER_COUNT as f64;
    let mut sum = 0.0f64;
    let mut zeros = 0u32;
    for &r in registers {
        sum += 2.0f64.powi(-(r as i32));
        if r == 0 {
            zeros += 1;
        }
    }
    let alpha = 0.7213 / (1.0 + 1.079 / m);
    let raw = alpha * m * m / sum;
    let estimate = if raw <= 2.5 * m && zeros > 0 {
        m * (m / zeros as f64).ln()
    } else {
        raw
    };
    estimate.round() as u64
}

fn header(format: u8, payload_len: u32) -> [u8; HEADER_BYTES] {
    let mut h = [0u8; HEADER_BYTES];
    h[0..4].copy_from_slice(&MAGIC);
    h[4] = VERSION;
    h[5] = format;
    h[8..12].copy_from_slice(&(REGISTER_COUNT as u32).to_le_bytes());
    h[16..24].copy_from_slice(&0x9E37_79B9_7F4A_7C15u64.to_le_bytes());
    h[24..28].copy_from_slice(&payload_len.to_le_bytes());
    h
}

fn checksum(payload: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for &b in payload {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[derive(Clone)]
pub struct FastSketch {
    registers: [u8; REGISTER_COUNT],
}

impl FastSketch {
    pub fn new() -> Self {
        FastSketch {
            registers: [0; REGISTER_COUNT],
        }
    }

    #[inline]
    pub fn add_hash(&mut self, h: u64) {
        let (idx, rho) = index_and_rho(h);
        let reg = &mut self.registers[idx];
        if rho > *reg {
            *reg = rho;
        }
    }

    #[inline]
    pub fn add_u64(&mut self, value: u64) {
        self.add_hash(hash::hash_u64(value));
    }

    #[inline]
    pub fn add_bytes(&mut self, bytes: &[u8]) {
        self.add_hash(hash::hash_bytes(bytes));
    }

    pub fn merge(&mut self, other: &FastSketch) {
        merge_registers(&mut self.registers, &other.registers);
    }

    pub fn estimate(&self) -> u64 {
        estimate_from_registers(&self.registers)
    }

    pub fn registers(&self) -> &[u8; REGISTER_COUNT] {
        &self.registers
    }

    pub fn encode(&self) -> [u8; FAST_ENCODED_BYTES] {
        let mut out = [0u8; FAST_ENCODED_BYTES];
        out[..HEADER_BYTES].copy_from_slice(&header(FORMAT_FAST_U8, REGISTER_COUNT as u32));
        out[HEADER_BYTES..].copy_from_slice(&self.registers);
        let sum = checksum(&self.registers);
        out[28..32].copy_from_slice(&sum.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<FastSketch> {
        if bytes.len() != FAST_ENCODED_BYTES
            || bytes[0..4] != MAGIC
            || bytes[4] != VERSION
            || bytes[5] != FORMAT_FAST_U8
        {
            return None;
        }
        let payload = &bytes[HEADER_BYTES..];
        let stored = u32::from_le_bytes(bytes[28..32].try_into().ok()?);
        if stored != checksum(payload) {
            return None;
        }
        let mut registers = [0u8; REGISTER_COUNT];
        registers.copy_from_slice(payload);
        Some(FastSketch { registers })
    }
}

impl Default for FastSketch {
    fn default() -> Self {
        Self::new()
    }
}

fn merge_registers(dst: &mut [u8; REGISTER_COUNT], src: &[u8; REGISTER_COUNT]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { merge_avx2(dst, src) };
            return;
        }
    }
    merge_scalar(dst, src);
}

fn merge_scalar(dst: &mut [u8; REGISTER_COUNT], src: &[u8; REGISTER_COUNT]) {
    for i in 0..REGISTER_COUNT {
        if src[i] > dst[i] {
            dst[i] = src[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_avx2(dst: &mut [u8; REGISTER_COUNT], src: &[u8; REGISTER_COUNT]) {
    use core::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_max_epu8, _mm256_storeu_si256};
    let chunks = REGISTER_COUNT / 32;
    let d = dst.as_mut_ptr() as *mut __m256i;
    let s = src.as_ptr() as *const __m256i;
    for i in 0..chunks {
        let a = _mm256_loadu_si256(d.add(i));
        let b = _mm256_loadu_si256(s.add(i));
        _mm256_storeu_si256(d.add(i), _mm256_max_epu8(a, b));
    }
}

#[derive(Clone)]
pub struct PackedSketch {
    words: [u64; PACKED_PAYLOAD_BYTES / 8],
}

impl PackedSketch {
    pub fn new() -> Self {
        PackedSketch {
            words: [0; PACKED_PAYLOAD_BYTES / 8],
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> u8 {
        let bit = idx * 6;
        let word = bit / 64;
        let off = bit % 64;
        let v = self.words[word] >> off;
        if off <= 58 {
            (v & 0x3f) as u8
        } else {
            let hi = self.words[word + 1] << (64 - off);
            ((v | hi) & 0x3f) as u8
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, value: u8) {
        let bit = idx * 6;
        let word = bit / 64;
        let off = bit % 64;
        let v = value as u64;
        self.words[word] = (self.words[word] & !(0x3fu64 << off)) | (v << off);
        if off > 58 {
            let hi_off = 64 - off;
            self.words[word + 1] = (self.words[word + 1] & !(0x3fu64 >> hi_off)) | (v >> hi_off);
        }
    }

    #[inline]
    pub fn add_hash(&mut self, h: u64) {
        let (idx, rho) = index_and_rho(h);
        if rho > self.get(idx) {
            self.set(idx, rho);
        }
    }

    #[inline]
    pub fn add_u64(&mut self, value: u64) {
        self.add_hash(hash::hash_u64(value));
    }

    #[inline]
    pub fn add_bytes(&mut self, bytes: &[u8]) {
        self.add_hash(hash::hash_bytes(bytes));
    }

    pub fn merge(&mut self, other: &PackedSketch) {
        for i in 0..REGISTER_COUNT {
            let r = other.get(i);
            if r > self.get(i) {
                self.set(i, r);
            }
        }
    }

    pub fn estimate(&self) -> u64 {
        let mut registers = [0u8; REGISTER_COUNT];
        for (i, r) in registers.iter_mut().enumerate() {
            *r = self.get(i);
        }
        estimate_from_registers(&registers)
    }

    pub fn to_registers(&self) -> [u8; REGISTER_COUNT] {
        let mut registers = [0u8; REGISTER_COUNT];
        for (i, r) in registers.iter_mut().enumerate() {
            *r = self.get(i);
        }
        registers
    }

    pub fn encode(&self) -> [u8; PACKED_ENCODED_BYTES] {
        let mut out = [0u8; PACKED_ENCODED_BYTES];
        out[..HEADER_BYTES].copy_from_slice(&header(FORMAT_PACKED6, PACKED_PAYLOAD_BYTES as u32));
        for (i, w) in self.words.iter().enumerate() {
            out[HEADER_BYTES + i * 8..HEADER_BYTES + i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let sum = checksum(&out[HEADER_BYTES..]);
        out[28..32].copy_from_slice(&sum.to_le_bytes());
        out
    }
}

impl Default for PackedSketch {
    fn default() -> Self {
        Self::new()
    }
}
