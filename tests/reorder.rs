use ordered_message_buffer::{PushError, ReorderBuffer, Seq};
use std::cell::RefCell;
use std::num::NonZeroUsize;

thread_local! {
    static DROPPED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, PartialEq, Eq)]
struct Tracked {
    id: u32,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        DROPPED.with(|dropped| dropped.borrow_mut().push(self.id));
    }
}

#[test]
fn restores_one_hundred_thousand_shuffled_messages() {
    const TOTAL: usize = 100_000;
    let capacity = NonZeroUsize::new(TOTAL).unwrap();
    let mut buffer = ReorderBuffer::<u32>::new(capacity);
    let mut input: Vec<(Seq, u32)> = (0..TOTAL as Seq).map(|seq| (seq, seq as u32)).collect();

    deterministic_shuffle(&mut input);

    for (seq, value) in input {
        buffer.try_push(seq, value).unwrap();
    }

    let mut ordered = Vec::with_capacity(TOTAL);
    assert_eq!(buffer.drain_into(&mut ordered), TOTAL);

    assert!(
        ordered
            .iter()
            .enumerate()
            .all(|(index, value)| index as u32 == *value)
    );
    assert_eq!(buffer.expected_seq(), TOTAL as Seq);
    assert!(buffer.is_empty());
}

#[test]
fn emits_contiguous_prefix_and_advances_window() {
    let mut buffer = ReorderBuffer::new(NonZeroUsize::new(3).unwrap());

    buffer.try_push(2, "two").unwrap();
    assert_eq!(buffer.drain_one(), None);

    buffer.try_push(0, "zero").unwrap();
    buffer.try_push(1, "one").unwrap();

    assert_eq!(buffer.drain_one(), Some("zero"));
    assert_eq!(buffer.expected_seq(), 1);
    assert_eq!(buffer.drain_one(), Some("one"));
    assert_eq!(buffer.drain_one(), Some("two"));
    assert_eq!(buffer.drain_one(), None);
}

#[test]
fn reuses_ring_slots_as_the_ordered_prefix_advances() {
    let mut buffer = ReorderBuffer::new(NonZeroUsize::new(2).unwrap());

    buffer.try_push(0, 0).unwrap();
    buffer.try_push(1, 1).unwrap();
    assert_eq!(
        buffer.try_push(2, 2),
        Err(PushError::GapTooLarge {
            expected: 0,
            capacity: 2
        })
    );

    assert_eq!(buffer.drain_one(), Some(0));
    buffer.try_push(2, 2).unwrap();
    assert_eq!(buffer.drain_one(), Some(1));
    assert_eq!(buffer.drain_one(), Some(2));
}

#[test]
fn reports_backpressure_without_reallocating() {
    let mut buffer = ReorderBuffer::new(NonZeroUsize::new(2).unwrap());

    buffer.try_push(0, 0).unwrap();
    buffer.try_push(1, 1).unwrap();

    assert_eq!(
        buffer.try_push(2, 2),
        Err(PushError::GapTooLarge {
            expected: 0,
            capacity: 2
        })
    );
    assert_eq!(buffer.capacity(), 2);
    assert_eq!(buffer.len(), 2);

    assert_eq!(buffer.drain_one(), Some(0));

    buffer.try_push(2, 2).unwrap();
    assert_eq!(
        buffer.try_push(3, 3),
        Err(PushError::GapTooLarge {
            expected: 1,
            capacity: 2
        })
    );

    assert_eq!(buffer.drain_one(), Some(1));
    assert_eq!(buffer.drain_one(), Some(2));
}

#[test]
fn rejects_stale_and_duplicate_sequences() {
    let mut buffer = ReorderBuffer::new(NonZeroUsize::new(4).unwrap());

    buffer.try_push(0, 0).unwrap();
    buffer.try_push(2, 2).unwrap();

    assert_eq!(
        buffer.try_push(0, 9),
        Err(PushError::Duplicate { expected: 0 })
    );

    assert_eq!(buffer.drain_one(), Some(0));

    assert_eq!(buffer.try_push(0, 9), Err(PushError::Stale { expected: 1 }));
    assert_eq!(
        buffer.try_push(2, 9),
        Err(PushError::Duplicate { expected: 1 })
    );

    buffer.try_push(1, 1).unwrap();
    assert_eq!(buffer.drain_one(), Some(1));
    assert_eq!(buffer.drain_one(), Some(2));
}

#[test]
fn fixed_slot_allocation_stays_below_32_mib_for_128_byte_payloads() {
    #[allow(dead_code)]
    struct Message {
        seq: Seq,
        payload: [u8; 128],
    }

    let buffer = ReorderBuffer::<Message>::new(NonZeroUsize::new(100_000).unwrap());

    assert_eq!(buffer.capacity(), 100_000);
    assert!(buffer.slot_bytes() < 32 * 1024 * 1024);
}

#[test]
fn drops_remaining_items_and_drained_items_exactly_once() {
    DROPPED.with(|dropped| dropped.borrow_mut().clear());

    let mut buffer = ReorderBuffer::new(NonZeroUsize::new(4).unwrap());
    buffer.try_push(0, Tracked { id: 0 }).unwrap();
    buffer.try_push(1, Tracked { id: 1 }).unwrap();
    buffer.try_push(3, Tracked { id: 3 }).unwrap();

    let drained = buffer.drain_one().unwrap();
    drop(drained);
    drop(buffer);

    DROPPED.with(|dropped| {
        let mut dropped = dropped.borrow().clone();
        dropped.sort_unstable();
        assert_eq!(dropped, vec![0, 1, 3]);
    });
}

fn deterministic_shuffle(values: &mut [(Seq, u32)]) {
    let mut state = 0x1234_5678_9abc_def0_u64;

    for index in (1..values.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let swap_index = state as usize % (index + 1);
        values.swap(index, swap_index);
    }
}
