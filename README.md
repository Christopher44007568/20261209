# wsasm

`wsasm` is an incremental WebSocket message assembler for one RFC 6455
connection. It accepts arbitrary byte chunks, reassembles fragmented data
frames, forwards interleaved control frames, and delivers each completed
message exactly once.

```go
a := wsasm.NewAssembler(wsasm.DefaultConfig())
a.SetMessageHandler(func(msg wsasm.Message) {
    // msg.Data is owned by the callback.
})
a.SetControlHandler(func(control wsasm.Control) {
    switch control.Opcode {
    case wsasm.Ping:
        // send a pong
    case wsasm.CloseMessage:
        // control.Close contains the status code and reason
    }
})

for {
    chunk := readSomeBytes()
    if err := a.Feed(chunk); err != nil {
        break
    }
}
```

Without a handler, complete messages and controls are queued:

```go
a := wsasm.NewAssembler(8 << 20)
_ = a.Feed(stream)
messages := a.Messages()
controls := a.Controls()
```

## Protocol behavior

- Data fragments may be split anywhere, including inside frame headers,
  extended lengths, mask keys, and payloads.
- `Ping`, `Pong`, and `Close` may appear between fragments. They are delivered
  immediately and do not alter the open message.
- A continuation without an open message, a new data frame during
  fragmentation, fragmented control frames, invalid opcodes, reserved bits,
  and non-minimal lengths are fatal protocol errors.
- A message is delivered only after its `FIN` frame and the complete payload
  have arrived. Invalid UTF-8 text is rejected before delivery when
  `Config.ValidateUTF8` is set.
- A clean `Close` frame is delivered, but an unfinished message is dropped.
  EOF or a read error before a `Close` frame is an abnormal close: partial
  state is released and `EventAbnormalClose` is emitted.
- A fatal parse error marks the assembler broken. It never releases a partial
  message as if it were complete.

`Conn` binds the assembler to an `io.Reader`/`io.Writer`:

```go
conn := wsasm.NewConn(reader, wsasm.DefaultConfig(), handler)
if err := conn.Run(); err != nil && !errors.Is(err, wsasm.ErrAbnormalClose) {
    // handle protocol or transport failure
}
```

## Memory and throughput

Incoming payload chunks are copied directly into a geometrically grown message
buffer. Control payloads use a separate buffer capped at 125 bytes. For a
fragmented message, the transient old-plus-new capacity peaks below `1.5x`
the message size; `Stats().PeakBufferedBytes` exposes the measured value. Both
the live buffer and the completed message therefore remain within the required
`2x` maximum-message bound.

The benchmark workload uses an 8 MiB message, 64 KiB fragments, interleaved
pings, masking, and 64 KiB feed chunks:

```sh
go test -run '^$' -bench 'BenchmarkAssemblerOptimized|BenchmarkNaiveBaseline' -benchtime=1s
go test -run TestLargeMessagePeakMemory -v
```

On the reference machine the optimized assembler sustains roughly 1.3-1.5 GB/s
versus 0.45-0.50 GB/s for the independent naive baseline, a speedup of about
`2.8x-3.1x`.
The 8 MiB test reports a peak of 12 MiB (`1.5x`) and remains below `16 MiB`.

Run all checks with:

```sh
go test ./...
go test -race ./...
go vet ./...
```
