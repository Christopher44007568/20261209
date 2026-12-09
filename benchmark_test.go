package wsasm

import (
	"bytes"
	"fmt"
	"testing"
)

const (
	benchMessageSize = 8 << 20
	benchFragment    = 64 << 10
	benchChunk       = 64 << 10
)

func makeBenchStream(messageSize, fragmentSize int, masked bool) []byte {
	payload := make([]byte, messageSize)
	for i := range payload {
		payload[i] = byte(i*31 + 17)
	}
	stream := make([]byte, 0, messageSize+1024)
	key := [4]byte{0x11, 0x22, 0x33, 0x44}
	fragments := 0
	for pos := 0; pos < len(payload); pos += fragmentSize {
		end := pos + fragmentSize
		if end > len(payload) {
			end = len(payload)
		}
		op := Continuation
		if pos == 0 {
			op = Binary
		}
		fin := end == len(payload)
		stream = append(stream, encodeFrame(op, fin, masked, key, payload[pos:end])...)
		fragments++
		if fragments%8 == 0 {
			stream = append(stream, encodeFrame(Ping, true, masked, key, []byte("keep"))...)
		}
	}
	return stream
}

func feedBenchStream(a *Assembler, stream []byte, chunk int) error {
	for pos := 0; pos < len(stream); pos += chunk {
		end := pos + chunk
		if end > len(stream) {
			end = len(stream)
		}
		if err := a.Feed(stream[pos:end]); err != nil {
			return err
		}
	}
	return nil
}

var benchmarkMessage Message

func BenchmarkAssemblerOptimized(b *testing.B) {
	stream := makeBenchStream(benchMessageSize, benchFragment, true)
	cfg := DefaultConfig()
	cfg.MaxMessageSize = benchMessageSize
	b.SetBytes(int64(len(stream)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		handler := func(msg Message) {
			if len(msg.Data) != benchMessageSize {
				b.Fatalf("message size = %d", len(msg.Data))
			}
			benchmarkMessage = msg
		}
		a := NewAssembler(cfg, MessageHandler(handler))
		if err := feedBenchStream(a, stream, benchChunk); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkNaiveBaseline(b *testing.B) {
	stream := makeBenchStream(benchMessageSize, benchFragment, true)
	b.SetBytes(int64(len(stream)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := naiveAssemble(stream); err != nil {
			b.Fatal(err)
		}
	}
}

func naiveAssemble(stream []byte) ([]byte, error) {
	var message []byte
	pos := 0
	for pos < len(stream) {
		h, headerLen, err := DecodeFrameHeader(stream[pos:])
		if err != nil {
			return nil, err
		}
		end := pos + headerLen + int(h.PayloadLen)
		if end > len(stream) {
			return nil, ErrIncomplete
		}
		payload := append([]byte(nil), stream[pos+headerLen:end]...)
		if h.Masked {
			for j := range payload {
				payload[j] ^= h.Mask[j&3]
			}
		}
		pos = end
		if h.IsControl() {
			continue
		}
		message = append(message, payload...)
		if h.Fin {
			break
		}
	}
	return message, nil
}

func BenchmarkAssemblerSmallMessages(b *testing.B) {
	const count = 8192
	payload := bytes.Repeat([]byte("small-message-payload-"), 2)
	var stream []byte
	key := [4]byte{1, 2, 3, 4}
	for i := 0; i < count; i++ {
		stream = append(stream, encodeFrame(Binary, true, true, key, payload)...)
	}
	cfg := DefaultConfig()
	cfg.MaxMessageSize = 1024
	b.SetBytes(int64(len(stream)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		a := NewAssembler(cfg, MessageHandler(func(Message) {}))
		if err := feedBenchStream(a, stream, 4096); err != nil {
			b.Fatal(err)
		}
	}
}

func TestLargeMessagePeakMemory(t *testing.T) {
	stream := makeBenchStream(benchMessageSize, benchFragment, true)
	cfg := DefaultConfig()
	cfg.MaxMessageSize = benchMessageSize
	var delivered int
	a := NewAssembler(cfg, MessageHandler(func(msg Message) {
		delivered++
		if len(msg.Data) != benchMessageSize {
			t.Errorf("message size = %d", len(msg.Data))
		}
	}))
	if err := feedBenchStream(a, stream, benchChunk); err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if delivered != 1 {
		t.Fatalf("delivered %d messages, want 1", delivered)
	}
	stats := a.Stats()
	if stats.PeakBufferedBytes > 2*benchMessageSize {
		t.Fatalf("peak buffered = %d, > %d", stats.PeakBufferedBytes, 2*benchMessageSize)
	}
	if stats.Messages != 1 || stats.DroppedMessages != 0 {
		t.Fatalf("stats = %+v", stats)
	}
	t.Logf("wire=%d peak=%d ratio=%.3f", len(stream), stats.PeakBufferedBytes,
		float64(stats.PeakBufferedBytes)/benchMessageSize)
}

func ExampleAssembler() {
	stream, _ := BuildFrame(Text, true, []byte("hello"))
	a := NewAssembler(DefaultConfig())
	_ = a.Feed(stream)
	msg, _ := a.NextMessage()
	fmt.Println(string(msg.Data))
	// Output: hello
}
