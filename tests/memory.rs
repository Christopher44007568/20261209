//! Peak memory must not grow with the number of completed objects.
//!
//! A counting global allocator records the peak live bytes while the
//! streaming decoder chews through a long stream of top-level objects.
//! Decoding 10x more objects must not raise the peak.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use cbor_stream::Decoder;

// The counting allocator is process-global; serialize these tests so
// concurrent allocations from sibling tests cannot pollute the peak.
static LOCK: Mutex<()> = Mutex::new(());

struct Counting {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl Counting {
    fn reset(&self) {
        self.live.store(0, Ordering::SeqCst);
        self.peak.store(0, Ordering::SeqCst);
    }
    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            let live = self.live.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            self.peak.fetch_max(live, Ordering::SeqCst);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        self.live.fetch_sub(layout.size(), Ordering::SeqCst);
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOC: Counting = Counting {
    live: AtomicUsize::new(0),
    peak: AtomicUsize::new(0),
};

/// Build a stream of `n` small mixed objects, some indefinite-length.
fn corpus(n: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    for i in 0..n as u64 {
        // {"id": i, "tags": [_ "a", "b"], "data": (_ 0x01, 0x0203)}
        buf.extend_from_slice(&[0xa3, 0x62, b'i', b'd']);
        buf.extend_from_slice(&[0x1a]);
        buf.extend_from_slice(&(i as u32).to_be_bytes());
        buf.extend_from_slice(&[0x64, b't', b'a', b'g', b's', 0x9f]);
        buf.extend_from_slice(&[0x61, b'a', 0x61, b'b', 0xff]);
        buf.extend_from_slice(&[0x64, b'd', b'a', b't', b'a']);
        buf.extend_from_slice(&[0x5f, 0x41, 0x01, 0x42, 0x02, 0x03, 0xff]);
    }
    buf
}

/// Decode the whole stream, dropping every event immediately.
/// Returns the number of events seen.
fn drain(data: &[u8], chunk: usize) -> usize {
    let mut dec = Decoder::new();
    let mut events = 0usize;
    let mut pos = 0usize;
    while pos < data.len() {
        let end = (pos + chunk).min(data.len());
        let mut slice = &data[pos..end];
        while let Some(ev) = dec.next(&mut slice).expect("decode") {
            events += 1;
            std::hint::black_box(&ev);
        }
        pos = end - slice.len();
    }
    dec.finish().expect("finish");
    events
}

#[test]
fn peak_memory_is_constant_in_stream_length() {
    let _g = LOCK.lock().unwrap();
    let small = corpus(2_000);
    let large = corpus(20_000);

    ALLOC.reset();
    let e1 = drain(&small, 4096);
    let peak_small = ALLOC.peak();

    ALLOC.reset();
    let e2 = drain(&large, 4096);
    let peak_large = ALLOC.peak();

    assert_eq!(e2, e1 * 10, "same object shape, 10x count");
    // The decoder retains only its (empty-here) container stack; allow a
    // generous constant slack for one-off growth, but the peak must not
    // scale with the stream length.
    assert!(
        peak_large <= peak_small.max(4096) + 4096,
        "peak grew with stream length: small={peak_small} large={peak_large}"
    );
}

#[test]
fn decoder_state_is_bounded_by_depth_not_objects() {
    let _g = LOCK.lock().unwrap();
    let data = corpus(50_000);
    let mut dec = Decoder::new();
    let mut slice = &data[..];
    let mut max_depth = 0usize;
    while let Ok(Some(_)) = dec.next(&mut slice) {
        max_depth = max_depth.max(dec.depth());
    }
    assert!(dec.finish().is_ok());
    assert!(max_depth <= 3, "depth {max_depth}");
}

#[test]
fn events_are_emitted_before_stream_ends() {
    let _g = LOCK.lock().unwrap();
    // Streaming guarantee: events flow out long before `finish`.
    let data = corpus(100);
    let mut dec = Decoder::new();
    let mut slice = &data[..40]; // only the first few objects
    let mut early = 0usize;
    while let Ok(Some(ev)) = dec.next(&mut slice) {
        early += 1;
        std::hint::black_box(&ev);
    }
    assert!(early > 10, "only {early} early events");
}
