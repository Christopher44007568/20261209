# lpparse

Streaming parser for length-prefixed messages: `varint(len) || payload`,
concatenated back to back. Varints are unsigned LEB128 (u64, max 10 bytes).

## Guarantees

- Varint headers and payloads may be split across any number of `feed` calls.
- Any number of consecutive messages per chunk; each message is committed
  to the sink exactly once.
- Error offsets are absolute stream positions, identical for every
  fragmentation of the same input.
- Parser state memory is bounded by `limit + 10` bytes (one message).

## Usage

```rust
let mut parser = lpparse::Parser::new(1 << 20); // 1 MiB message limit
parser.feed(chunk, &mut |msg| { /* handle msg */ })?;
parser.finish()?; // errors if the stream ends mid-message
```

## Test & benchmark

```sh
cargo test --release
cargo run --release --example throughput -- --total-mib 512
```

The benchmark fails (exit 1) unless parse throughput reaches 4x the input
rate and parser state stays within the single-message limit.
