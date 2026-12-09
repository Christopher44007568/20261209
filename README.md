# cbor-stream

Zero-copy, incremental CBOR (RFC 8949) streaming decoder in pure Rust
(no dependencies).

## Features

- **Indefinite-length everything**: arrays, maps, and chunked byte/text
  strings (`0x5f`/`0x7f`/`0x9f`/`0xbf` … `0xff`).
- **Recursive containers without recursion**: an explicit container stack
  replaces call-stack recursion; nesting is bounded by a configurable
  `max_depth` (default 128), so hostile inputs cannot overflow the stack.
- **Stable value and error paths**: every malformed input maps to exactly
  one `Error` variant carrying the absolute byte offset, and the same
  events/errors are produced regardless of how input is chunked.
- **Constant memory**: events borrow from the caller's buffer; completed
  objects are never retained. Peak memory is independent of stream length
  (verified by `tests/memory.rs` with a counting allocator).
- **Fast**: the streaming event path runs at ~2.2x the baseline recursive
  DOM parser on the included benchmark (target: >= 1.5x).

## Usage

```rust
use cbor_stream::{Decoder, Event};

let data = [0x9f, 0x01, 0x82, 0x02, 0x03, 0xff]; // [_ 1, [2, 3]]
let mut dec = Decoder::new();
let mut input = &data[..];
while let Some(event) = dec.next(&mut input)? {
    // Uint(1), ArrayStart(2), Uint(2), Uint(3), ContainerEnd, ContainerEnd
}
dec.finish()?; // Err(Truncated) if anything is still open
```

`next` returns `Ok(None)` when the current buffer does not hold a complete
item; supply more bytes and call again. For an owned DOM, feed the events
into `value::ValueBuilder`. `baseline` contains the naive recursive parser
used as the performance reference.

## Error model

| Variant | Meaning |
|---|---|
| `UnexpectedBreak` | `0xff` at top level, in a definite container, or at a map value position |
| `Truncated` | stream ended mid-item or with open containers |
| `DepthLimit` | nesting exceeded `Options::max_depth` |
| `InvalidAdditional` | reserved additional info (28–31 where invalid) |
| `InvalidChunk` | wrong-type or nested-indefinite string chunk |
| `InvalidUtf8` | malformed UTF-8 in a text string/chunk |
| `LengthOverflow` | length argument out of range |

## Development

```sh
cargo test                    # 28 tests: vectors, errors, memory, DOM parity
cargo run --release --bin bench   # throughput vs. baseline (must be >= 1.5x)
```
