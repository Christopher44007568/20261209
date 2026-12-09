# 20261209

Repository initialized for 20261209.

## Ordered message buffer

`ordered_message_buffer` provides a bounded Rust reorder buffer for
sequence-numbered messages.

- Fixed-capacity ring storage is allocated once and never resized.
- A compact bitmap tracks occupied slots, so a 100,000-slot, 128-byte payload
  buffer uses 13,612,504 bytes for component slots and occupancy state.
- `try_push` returns backpressure instead of allocating when the sequence is
  outside the current reorder window.
- `drain_one` and `drain_into` emit only the contiguous prefix starting at
  `expected_seq`.
- Stale and duplicate sequence numbers are rejected.

## Usage

```rust
use ordered_message_buffer::{PushError, ReorderBuffer};
use std::num::NonZeroUsize;

let mut buffer = ReorderBuffer::new(NonZeroUsize::new(100_000).unwrap());
let mut output = Vec::new();
let incoming = [(2u64, "two"), (0, "zero"), (1, "one")];

for (seq, message) in incoming {
    if let Err(error) = buffer.try_push(seq, message) {
        match error {
            PushError::GapTooLarge { .. } => {
                // Apply backpressure, then retry after the missing prefix advances.
            }
            PushError::Stale { .. } | PushError::Duplicate { .. } => {
                panic!("unexpected sequence error: {error:?}");
            }
        }
    }
    buffer.drain_into(&mut output);
}

assert_eq!(output, ["zero", "one", "two"]);
```

## Validation

- `cargo test` covers 100,000 shuffled messages, bounded backpressure,
  duplicates, stale sequences, ordering, memory sizing, and drop behavior.
- `cargo bench --bench reorder_bench` asserts p95 batch latency below 50 ms and
  process peak RSS below 32 MiB on Linux.

Current benchmark result on this machine:

- 100 batches of 1,000 messages
- p95 batch latency: 530 us
- fixed component slot/bitmap allocation: 13,612,504 bytes
- process peak RSS: 29,296 KiB
