use std::mem;
use std::num::NonZeroUsize;
use std::ptr;

/// Sequence number accepted by [`ReorderBuffer`].
pub type Seq = u64;

/// Reason an item could not be inserted into a reorder buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushError {
    /// The sequence number has already been emitted or inserted.
    Stale {
        /// Next sequence number that the buffer is waiting for.
        expected: Seq,
    },
    /// A future sequence number is already present in the buffer.
    Duplicate {
        /// Next sequence number that the buffer is waiting for.
        expected: Seq,
    },
    /// The gap before this sequence is larger than the bounded buffer.
    GapTooLarge {
        /// Next sequence number that the buffer is waiting for.
        expected: Seq,
        /// Number of slots available ahead of `expected`.
        capacity: usize,
    },
}

/// Bounded, zero-reallocation buffer for restoring ordered messages.
///
/// The buffer accepts sequence numbers starting at zero. Its capacity is also
/// its maximum reorder window. When a caller cannot insert because the window
/// is full, draining the next contiguous items creates space and provides
/// backpressure without allowing the buffer to grow.
#[derive(Debug)]
pub struct ReorderBuffer<T> {
    slots: Box<[mem::MaybeUninit<T>]>,
    occupied: Box<[u64]>,
    capacity: usize,
    base: Seq,
    len: usize,
}

impl<T> ReorderBuffer<T> {
    /// Creates a buffer with the requested exact capacity.
    /// The capacity is the maximum inclusive reorder window measured from
    /// [`expected_seq`](Self::expected_seq).
    pub fn new(capacity: NonZeroUsize) -> Self {
        let capacity = capacity.get();
        let slots = (0..capacity)
            .map(|_| mem::MaybeUninit::uninit())
            .collect::<Box<[_]>>();
        let words = capacity.div_ceil(u64::BITS as usize);
        let occupied = vec![0; words].into_boxed_slice();

        Self {
            slots,
            occupied,
            capacity,
            base: 0,
            len: 0,
        }
    }

    /// Number of buffered items that cannot be emitted yet.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns true when no items are buffered.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of slots allocated at construction time.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Heap bytes used by the fixed slot allocation.
    pub fn slot_bytes(&self) -> usize {
        self.capacity * mem::size_of::<T>() + self.occupied.len() * mem::size_of::<u64>()
    }

    /// Next sequence number required to continue the ordered output.
    pub fn expected_seq(&self) -> Seq {
        self.base
    }

    fn index(&self, seq: Seq) -> usize {
        seq as usize % self.capacity
    }

    fn is_occupied(&self, index: usize) -> bool {
        let word = index / u64::BITS as usize;
        let bit = 1u64 << (index % u64::BITS as usize);
        self.occupied[word] & bit != 0
    }

    fn set_occupied(&mut self, index: usize) {
        let word = index / u64::BITS as usize;
        let bit = 1u64 << (index % u64::BITS as usize);
        self.occupied[word] |= bit;
    }

    fn clear_occupied(&mut self, index: usize) {
        let word = index / u64::BITS as usize;
        let bit = 1u64 << (index % u64::BITS as usize);
        self.occupied[word] &= !bit;
    }

    /// Inserts one item without reallocating the buffer.
    ///
    /// Retry [`PushError::GapTooLarge`] after draining contiguous items or
    /// obtaining the missing preceding messages.
    pub fn try_push(&mut self, seq: Seq, value: T) -> Result<(), PushError> {
        if seq < self.base {
            return Err(PushError::Stale {
                expected: self.base,
            });
        }

        let distance = seq - self.base;
        if distance >= self.capacity as Seq {
            return Err(PushError::GapTooLarge {
                expected: self.base,
                capacity: self.capacity,
            });
        }

        let index = self.index(seq);
        if self.is_occupied(index) {
            return Err(PushError::Duplicate {
                expected: self.base,
            });
        }

        debug_assert!((distance as usize) < self.capacity);
        self.slots[index].write(value);
        self.set_occupied(index);
        self.len += 1;
        Ok(())
    }

    /// Removes and returns the next ordered item, if it has arrived.
    pub fn drain_one(&mut self) -> Option<T> {
        let index = self.index(self.base);
        if !self.is_occupied(index) {
            return None;
        }

        self.clear_occupied(index);
        // SAFETY: the bitmap guarantees this slot was initialized by `try_push`.
        let value = unsafe { self.slots[index].assume_init_read() };
        self.base += 1;
        self.len -= 1;
        Some(value)
    }

    /// Moves every currently available contiguous item into `out`.
    ///
    /// The target collection is supplied by the caller; the reorder buffer
    /// itself performs no allocation while draining.
    pub fn drain_into(&mut self, out: &mut Vec<T>) -> usize {
        let mut drained = 0;
        while let Some(value) = self.drain_one() {
            out.push(value);
            drained += 1;
        }
        drained
    }
}

impl<T> Drop for ReorderBuffer<T> {
    fn drop(&mut self) {
        if mem::needs_drop::<T>() {
            for index in 0..self.capacity {
                if self.is_occupied(index) {
                    self.clear_occupied(index);
                    unsafe {
                        // SAFETY: every occupied bitmap bit has one initialized value.
                        ptr::drop_in_place(self.slots[index].as_mut_ptr());
                    }
                }
            }
        }
    }
}
