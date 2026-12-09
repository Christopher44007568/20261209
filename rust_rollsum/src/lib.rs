#![forbid(unsafe_op_in_unsafe_fn)]

use std::slice;

pub const DEFAULT_SEED: u64 = 0x524f_4c4c_5355_4d31;

pub const ERR_OK: i32 = 0;
pub const ERR_NULL: i32 = 1;
pub const ERR_CAPACITY: i32 = 3;

const MIX_A: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_B: u64 = 0x94d0_49bb_1331_11eb;

#[inline]
fn mix64(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(MIX_A);
    value ^= value >> 27;
    value = value.wrapping_mul(MIX_B);
    value ^ (value >> 31)
}

#[inline]
fn table_value(seed: u64, byte: u8) -> u64 {
    let lane = (byte as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    mix64(seed ^ lane)
}

#[derive(Clone, Debug)]
pub struct RollingHash {
    seed: u64,
    table: [u64; 256],
    state: u64,
    bytes: u64,
}

impl RollingHash {
    pub fn new(seed: u64) -> Self {
        let mut table = [0u64; 256];
        for (byte, slot) in table.iter_mut().enumerate() {
            *slot = table_value(seed, byte as u8);
        }
        Self {
            seed,
            table,
            state: 0,
            bytes: 0,
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn len(&self) -> u64 {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn is_initial(&self) -> bool {
        self.bytes == 0
    }

    pub fn digest(&self) -> u64 {
        self.state
    }

    pub fn reset(&mut self) {
        self.state = 0;
        self.bytes = 0;
    }

    pub fn update(&mut self, data: &[u8]) {
        let table = &self.table;
        let mut state = self.state;
        for &byte in data {
            state = (state << 1).wrapping_add(table[byte as usize]);
        }
        self.state = state;
        self.bytes = self.bytes.wrapping_add(data.len() as u64);
    }

    pub fn update_into(&mut self, data: &[u8], out: &mut [u64]) {
        assert_eq!(out.len(), data.len(), "output must match input length");
        let table = &self.table;
        let mut state = self.state;
        for (byte, target) in data.iter().zip(out.iter_mut()) {
            state = (state << 1).wrapping_add(table[*byte as usize]);
            *target = state;
        }
        self.state = state;
        self.bytes = self.bytes.wrapping_add(data.len() as u64);
    }

    pub fn update_many<'a, I>(&mut self, chunks: I, digests: &mut [u64])
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        for (chunk, digest) in chunks.into_iter().zip(digests.iter_mut()) {
            self.update(chunk);
            *digest = self.state;
        }
    }
}

pub fn hash_bytes(data: &[u8], seed: u64) -> Vec<u64> {
    let mut hasher = RollingHash::new(seed);
    let mut out = vec![0u64; data.len()];
    hasher.update_into(data, &mut out);
    out
}

pub fn final_hash(data: &[u8], seed: u64) -> u64 {
    let mut hasher = RollingHash::new(seed);
    hasher.update(data);
    hasher.digest()
}

unsafe fn null_error(pointer: *const std::ffi::c_void) -> bool {
    pointer.is_null()
}

unsafe fn hasher_mut<'a>(handle: *mut std::ffi::c_void) -> Result<&'a mut RollingHash, i32> {
    if handle.is_null() {
        return Err(ERR_NULL);
    }
    Ok(unsafe { &mut *(handle as *mut RollingHash) })
}

/// # Safety
/// `out_handle` must point to writable storage for one opaque handle.
#[no_mangle]
pub unsafe extern "C" fn rollsum_create(seed: u64, out_handle: *mut *mut std::ffi::c_void) -> i32 {
    if unsafe { null_error(out_handle.cast()) } {
        return ERR_NULL;
    }
    let hasher = RollingHash::new(seed);
    unsafe { *out_handle = Box::into_raw(Box::new(hasher)).cast() };
    ERR_OK
}

/// # Safety
/// `handle` must be null or a live handle returned by `rollsum_create`.
#[no_mangle]
pub unsafe extern "C" fn rollsum_free(handle: *mut std::ffi::c_void) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle as *mut RollingHash)) };
    }
}

/// # Safety
/// `handle` must be a live handle returned by `rollsum_create`.
#[no_mangle]
pub unsafe extern "C" fn rollsum_reset(handle: *mut std::ffi::c_void) -> i32 {
    match unsafe { hasher_mut(handle) } {
        Ok(hasher) => {
            hasher.reset();
            ERR_OK
        }
        Err(code) => code,
    }
}

/// # Safety
/// `data` must be valid for `len` reads when non-null. `out` must be valid for
/// `len` writes when non-null, and `out_capacity` must be at least `len`.
#[no_mangle]
pub unsafe extern "C" fn rollsum_update(
    handle: *mut std::ffi::c_void,
    data: *const u8,
    len: usize,
    out: *mut u64,
    out_capacity: usize,
) -> i32 {
    if len > isize::MAX as usize {
        return ERR_CAPACITY;
    }
    if len != 0 && data.is_null() {
        return ERR_NULL;
    }

    let hasher = match unsafe { hasher_mut(handle) } {
        Ok(hasher) => hasher,
        Err(code) => return code,
    };
    if out.is_null() {
        if len != 0 {
            let data = unsafe { slice::from_raw_parts(data, len) };
            hasher.update(data);
        }
        return ERR_OK;
    }
    if out_capacity < len {
        return ERR_CAPACITY;
    }

    if len == 0 {
        return ERR_OK;
    }
    let data = unsafe { slice::from_raw_parts(data, len) };
    let out = unsafe { slice::from_raw_parts_mut(out, len) };
    hasher.update_into(data, out);
    ERR_OK
}

/// # Safety
/// Pointer arrays must contain `count` readable elements. Every chunk must be
/// valid for its length, and `out_digests` must accept `count` writes.
#[no_mangle]
pub unsafe extern "C" fn rollsum_update_many(
    handle: *mut std::ffi::c_void,
    chunks: *const *const u8,
    lengths: *const usize,
    count: usize,
    out_digests: *mut u64,
) -> i32 {
    if count != 0 && (chunks.is_null() || lengths.is_null() || out_digests.is_null()) {
        return ERR_NULL;
    }
    let hasher = match unsafe { hasher_mut(handle) } {
        Ok(hasher) => hasher,
        Err(code) => return code,
    };
    if count == 0 {
        return ERR_OK;
    }

    for index in 0..count {
        let chunk = unsafe { *chunks.add(index) };
        let len = unsafe { *lengths.add(index) };
        if len > isize::MAX as usize || (len != 0 && chunk.is_null()) {
            return ERR_NULL;
        }
        if len != 0 {
            let data = unsafe { slice::from_raw_parts(chunk, len) };
            hasher.update(data);
        }
        unsafe { *out_digests.add(index) = hasher.digest() };
    }
    ERR_OK
}

/// # Safety
/// `handle` must be live and `out_digest` must point to writable storage.
#[no_mangle]
pub unsafe extern "C" fn rollsum_digest(
    handle: *mut std::ffi::c_void,
    out_digest: *mut u64,
) -> i32 {
    if out_digest.is_null() {
        return ERR_NULL;
    }
    match unsafe { hasher_mut(handle) } {
        Ok(hasher) => {
            unsafe { *out_digest = hasher.digest() };
            ERR_OK
        }
        Err(code) => code,
    }
}

/// # Safety
/// `handle` must be live and `out_len` must point to writable storage.
#[no_mangle]
pub unsafe extern "C" fn rollsum_len(handle: *mut std::ffi::c_void, out_len: *mut u64) -> i32 {
    if out_len.is_null() {
        return ERR_NULL;
    }
    match unsafe { hasher_mut(handle) } {
        Ok(hasher) => {
            unsafe { *out_len = hasher.len() };
            ERR_OK
        }
        Err(code) => code,
    }
}

/// # Safety
/// `handle` must be live and `out_seed` must point to writable storage.
#[no_mangle]
pub unsafe extern "C" fn rollsum_seed(handle: *mut std::ffi::c_void, out_seed: *mut u64) -> i32 {
    if out_seed.is_null() {
        return ERR_NULL;
    }
    match unsafe { hasher_mut(handle) } {
        Ok(hasher) => {
            unsafe { *out_seed = hasher.seed() };
            ERR_OK
        }
        Err(code) => code,
    }
}

/// # Safety
/// `data` must be valid for `len` reads when non-null. `out` must be valid for
/// `len` writes and `out_capacity` must be at least `len`.
#[no_mangle]
pub unsafe extern "C" fn rollsum_hash_batch(
    data: *const u8,
    len: usize,
    seed: u64,
    out: *mut u64,
    out_capacity: usize,
) -> i32 {
    if len > isize::MAX as usize {
        return ERR_CAPACITY;
    }
    if len != 0 && data.is_null() {
        return ERR_NULL;
    }
    if len != 0 && (out.is_null() || out_capacity < len) {
        return if out.is_null() {
            ERR_NULL
        } else {
            ERR_CAPACITY
        };
    }
    let mut hasher = RollingHash::new(seed);
    if len == 0 {
        return ERR_OK;
    }
    let data = unsafe { slice::from_raw_parts(data, len) };
    let out = unsafe { slice::from_raw_parts_mut(out, len) };
    hasher.update_into(data, out);
    ERR_OK
}

/// # Safety
/// `data` must be valid for `len` reads when non-null and `out_digest` must
/// point to writable storage.
#[no_mangle]
pub unsafe extern "C" fn rollsum_final(
    data: *const u8,
    len: usize,
    seed: u64,
    out_digest: *mut u64,
) -> i32 {
    if out_digest.is_null() {
        return ERR_NULL;
    }
    if len > isize::MAX as usize || (len != 0 && data.is_null()) {
        return ERR_NULL;
    }
    let mut hasher = RollingHash::new(seed);
    if len != 0 {
        let data = unsafe { slice::from_raw_parts(data, len) };
        hasher.update(data);
    }
    unsafe { *out_digest = hasher.digest() };
    ERR_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(len: usize) -> Vec<u8> {
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut data = vec![0u8; len];
        for chunk in data.chunks_mut(8) {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = state;
            value ^= value >> 30;
            value = value.wrapping_mul(MIX_A);
            value ^= value >> 27;
            value = value.wrapping_mul(MIX_B);
            value ^= value >> 31;
            chunk.copy_from_slice(&value.to_le_bytes()[..chunk.len()]);
        }
        data
    }

    #[test]
    fn fixed_cross_language_vector() {
        assert_eq!(final_hash(b"", DEFAULT_SEED), 0);
        assert_eq!(final_hash(b"abc", DEFAULT_SEED), 0x5eb6_cab2_9589_289c_u64);
        assert_eq!(
            hash_bytes(b"abc", DEFAULT_SEED).last().copied(),
            Some(0x5eb6_cab2_9589_289c)
        );
    }

    #[test]
    fn arbitrary_chunking_preserves_every_value() {
        let data = sample(8193);
        let expected = hash_bytes(&data, DEFAULT_SEED);
        let mut hasher = RollingHash::new(DEFAULT_SEED);
        let mut actual = Vec::with_capacity(data.len());
        let mut offset = 0;
        let sizes = [0usize, 1, 2, 31, 64, 127, 1024, 3, 4096];
        let mut index = 0;
        while offset < data.len() {
            let size = sizes[index % sizes.len()].min(data.len() - offset);
            let mut piece = vec![0u64; size];
            hasher.update_into(&data[offset..offset + size], &mut piece);
            actual.extend_from_slice(&piece);
            offset += size;
            if size == 0 {
                index += 1;
            } else {
                index = (index + 1) % sizes.len();
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(hasher.digest(), expected.last().copied().unwrap_or(0));
    }

    #[test]
    fn reset_and_update_many_are_exact() {
        let data = sample(5000);
        let chunks: Vec<&[u8]> = data.chunks(233).collect();
        let mut hasher = RollingHash::new(DEFAULT_SEED);
        let mut digests = vec![0u64; chunks.len()];
        hasher.update_many(chunks.iter().copied(), &mut digests);
        assert_eq!(hasher.digest(), final_hash(&data, DEFAULT_SEED));
        assert_eq!(digests.last().copied(), Some(hasher.digest()));

        hasher.reset();
        assert_eq!(hasher.len(), 0);
        assert_eq!(hasher.digest(), 0);
        hasher.update(&data);
        assert_eq!(hasher.digest(), final_hash(&data, DEFAULT_SEED));
    }

    #[test]
    fn repeated_scans_do_not_drift() {
        let data = sample(1 << 20);
        let expected = final_hash(&data, DEFAULT_SEED);
        let mut hasher = RollingHash::new(DEFAULT_SEED);
        for _ in 0..16 {
            hasher.reset();
            hasher.update(&data);
            assert_eq!(hasher.digest(), expected);
        }
    }
}
