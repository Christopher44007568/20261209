package wsasm

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

var testKey = [4]byte{0x37, 0xfa, 0x21, 0x3d}

func mustFrame(t *testing.T, op OpCode, fin bool, payload []byte, masked bool) []byte {
	t.Helper()
	h := FrameHeader{Fin: fin, Opcode: op, Masked: masked}
	if masked {
		h.Mask = testKey
	}
	frame, err := EncodeFrame(h, payload)
	if err != nil {
		t.Fatalf("EncodeFrame: %v", err)
	}
	return frame
}

func appendFrames(dst []byte, frames ...[]byte) []byte {
	for _, frame := range frames {
		dst = append(dst, frame...)
	}
	return dst
}

func feedInChunks(t *testing.T, a *Assembler, stream []byte, sizes ...int) {
	t.Helper()
	pos := 0
	for pos < len(stream) {
		n := sizes[pos%len(sizes)]
		if n > len(stream)-pos {
			n = len(stream) - pos
		}
		if err := a.Feed(stream[pos : pos+n]); err != nil {
			t.Fatalf("Feed at %d: %v", pos, err)
		}
		pos += n
	}
}

func TestFragmentedMessageWithInterleavedPing(t *testing.T) {
	payload := bytes.Repeat([]byte("alpha-beta-gamma-"), 97)
	first := len(payload) / 3
	second := 2 * len(payload) / 3
	stream := appendFrames(nil,
		mustFrame(t, Text, false, payload[:first], true),
		mustFrame(t, Ping, true, []byte("p1"), true),
		mustFrame(t, Continuation, false, payload[first:second], true),
		mustFrame(t, Pong, true, []byte("p2"), true),
		mustFrame(t, Continuation, true, payload[second:], true),
	)

	a := NewAssembler(DefaultConfig())
	feedInChunks(t, a, stream, 1, 7, 13, 29, 127)
	msgs := a.Messages()
	if len(msgs) != 1 {
		t.Fatalf("got %d messages, want 1", len(msgs))
	}
	if !bytes.Equal(msgs[0].Data, payload) {
		t.Fatalf("message payload mismatch")
	}
	controls := a.Controls()
	if len(controls) != 2 || controls[0].Opcode != Ping || controls[1].Opcode != Pong {
		t.Fatalf("controls = %+v", controls)
	}
	if stats := a.Stats(); stats.Messages != 1 || stats.Fragments != 3 {
		t.Fatalf("stats = %+v", stats)
	}
}

func TestExactlyOnceWithBackToBackMessages(t *testing.T) {
	payloads := [][]byte{
		[]byte("first"),
		bytes.Repeat([]byte{0x42}, 300),
		[]byte("third"),
	}
	var stream []byte
	for _, payload := range payloads {
		stream = append(stream, mustFrame(t, Binary, true, payload, true)...)
	}
	a := NewAssembler(DefaultConfig())
	feedInChunks(t, a, stream, 5, 131, 2)
	msgs := a.Messages()
	if len(msgs) != len(payloads) {
		t.Fatalf("got %d messages, want %d", len(msgs), len(payloads))
	}
	for i := range payloads {
		if !bytes.Equal(msgs[i].Data, payloads[i]) {
			t.Fatalf("message %d mismatch", i)
		}
	}
}

func TestContinuationWithoutStartIsFatal(t *testing.T) {
	a := NewAssembler(DefaultConfig())
	err := a.Feed(mustFrame(t, Continuation, true, []byte("orphan"), true))
	if !errors.Is(err, ErrProtocol) {
		t.Fatalf("Feed = %v, want ErrProtocol", err)
	}
	if got := len(a.Messages()); got != 0 {
		t.Fatalf("delivered %d partial messages", got)
	}
	if !a.Broken() {
		t.Fatal("assembler not marked broken")
	}
}

func TestNewDataFrameCannotInterruptFragments(t *testing.T) {
	a := NewAssembler(DefaultConfig())
	if err := a.Feed(mustFrame(t, Binary, false, []byte("part"), true)); err != nil {
		t.Fatalf("Feed first fragment: %v", err)
	}
	err := a.Feed(mustFrame(t, Text, true, []byte("new"), true))
	if !errors.Is(err, ErrProtocol) {
		t.Fatalf("Feed = %v, want ErrProtocol", err)
	}
	if got := len(a.Messages()); got != 0 {
		t.Fatalf("delivered %d messages", got)
	}
	if stats := a.Stats(); stats.DroppedMessages != 1 {
		t.Fatalf("DroppedMessages = %d, want 1", stats.DroppedMessages)
	}
}

func TestSplitUTF8RuneIsValidatedAtCompletion(t *testing.T) {
	payload := []byte(strings.Repeat("你好", 40))
	cut := 7
	stream := appendFrames(nil,
		mustFrame(t, Text, false, payload[:cut], true),
		mustFrame(t, Continuation, true, payload[cut:], true),
	)
	a := NewAssembler(DefaultConfig())
	feedInChunks(t, a, stream, 3, 11)
	msgs := a.Messages()
	if len(msgs) != 1 || !bytes.Equal(msgs[0].Data, payload) {
		t.Fatalf("UTF-8 message was not reassembled")
	}
}

func TestInvalidUTF8IsNotDelivered(t *testing.T) {
	a := NewAssembler(DefaultConfig())
	err := a.Feed(mustFrame(t, Text, true, []byte{0xff, 0xfe}, true))
	if !errors.Is(err, ErrInvalidUTF8) {
		t.Fatalf("Feed = %v, want ErrInvalidUTF8", err)
	}
	if got := len(a.Messages()); got != 0 {
		t.Fatalf("delivered %d invalid messages", got)
	}
	if !errors.Is(err, ErrProtocol) {
		t.Fatal("invalid UTF-8 is not a protocol error")
	}
}

func TestPartialMessageDroppedOnAbnormalClose(t *testing.T) {
	a := NewAssembler(DefaultConfig())
	if err := a.Feed(mustFrame(t, Binary, false, []byte("partial"), true)); err != nil {
		t.Fatalf("Feed: %v", err)
	}
	abnormal := errors.New("read reset")
	if err := a.CloseWithError(abnormal); err != nil {
		t.Fatalf("CloseWithError: %v", err)
	}
	if got := len(a.Messages()); got != 0 {
		t.Fatalf("delivered %d partial messages", got)
	}
	if stats := a.Stats(); stats.DroppedMessages != 1 || !stats.Closed || !stats.Broken {
		t.Fatalf("stats = %+v", stats)
	}
	if err := a.Feed([]byte{1}); !errors.Is(err, ErrClosed) {
		t.Fatalf("Feed after abort = %v, want ErrClosed", err)
	}
}

func TestCleanCloseDropsIncompleteMessage(t *testing.T) {
	closePayload := []byte{0x03, 0xe8, 'b', 'y', 'e'}
	a := NewAssembler(DefaultConfig())
	stream := appendFrames(nil,
		mustFrame(t, Binary, false, []byte("unfinished"), true),
		mustFrame(t, CloseMessage, true, closePayload, true),
	)
	feedInChunks(t, a, stream, 4, 9)
	controls := a.Controls()
	if len(controls) != 1 {
		t.Fatalf("got %d controls, want close", len(controls))
	}
	closeFrame := controls[0].Close
	if closeFrame == nil || closeFrame.Code != 1000 || closeFrame.Reason != "bye" {
		t.Fatalf("close = %+v", closeFrame)
	}
	if got := len(a.Messages()); got != 0 {
		t.Fatalf("delivered %d incomplete messages", got)
	}
	if !a.Closed() {
		t.Fatal("assembler did not observe close")
	}
}

func TestInvalidClosePayloads(t *testing.T) {
	cases := [][]byte{
		{0x03},
		{0x03, 0xed},
		{0x03, 0xe8, 0xff},
	}
	for _, payload := range cases {
		a := NewAssembler(DefaultConfig())
		err := a.Feed(mustFrame(t, CloseMessage, true, payload, true))
		if !errors.Is(err, ErrInvalidClose) {
			t.Fatalf("payload %x: Feed = %v, want ErrInvalidClose", payload, err)
		}
		if !errors.Is(err, ErrProtocol) {
			t.Fatalf("payload %x: error does not wrap ErrProtocol", payload)
		}
	}
}

func TestControlFrameValidation(t *testing.T) {
	a := NewAssembler(DefaultConfig())
	fragmentedPing := encodeFrame(Ping, false, true, testKey, nil)
	if err := a.Feed(fragmentedPing); !errors.Is(err, ErrProtocol) {
		t.Fatalf("fragmented ping = %v", err)
	}

	a = NewAssembler(DefaultConfig())
	tooBig := encodeFrame(Ping, true, true, testKey, bytes.Repeat([]byte("x"), 126))
	if err := a.Feed(tooBig); !errors.Is(err, ErrProtocol) {
		t.Fatalf("oversized ping = %v", err)
	}
}

func TestMessageLimitAndPeakMemory(t *testing.T) {
	const limit = 64 << 10
	cfg := DefaultConfig()
	cfg.MaxMessageSize = limit
	payload := bytes.Repeat([]byte{0x5a}, limit)
	var stream []byte
	const fragment = 1000
	for pos := 0; pos < len(payload); pos += fragment {
		op := Continuation
		if pos == 0 {
			op = Binary
		}
		fin := pos+fragment >= len(payload)
		stream = append(stream, mustFrame(t, op, fin, payload[pos:minInt(pos+fragment, len(payload))], true)...)
	}
	a := NewAssembler(cfg)
	feedInChunks(t, a, stream, 613)
	msgs := a.Messages()
	if len(msgs) != 1 || !bytes.Equal(msgs[0].Data, payload) {
		t.Fatalf("message was not assembled at the limit")
	}
	stats := a.Stats()
	if stats.PeakBufferedBytes > 2*limit {
		t.Fatalf("peak buffered = %d, limit is %d", stats.PeakBufferedBytes, 2*limit)
	}

	a = NewAssembler(cfg)
	over := mustFrame(t, Binary, true, bytes.Repeat([]byte{0x33}, limit+1), true)
	if err := a.Feed(over); !errors.Is(err, ErrMessageTooBig) {
		t.Fatalf("oversized message = %v", err)
	}
}

func TestRequiredMaskingAndLargeLengths(t *testing.T) {
	cfg := DefaultConfig()
	cfg.RequireMask = true
	a := NewAssembler(cfg)
	if err := a.Feed(mustFrame(t, Binary, true, []byte("plain"), false)); !errors.Is(err, ErrProtocol) {
		t.Fatalf("unmasked frame = %v", err)
	}

	for _, size := range []int{0, 125, 126, 65535, 65536} {
		a = NewAssembler(DefaultConfig())
		payload := bytes.Repeat([]byte{byte(size)}, size)
		a.Feed(mustFrame(t, Binary, true, payload, true))
		msgs := a.Messages()
		if len(msgs) != 1 || !bytes.Equal(msgs[0].Data, payload) {
			t.Fatalf("size %d was not assembled", size)
		}
	}
}

func TestHandlerDeliveryAndReset(t *testing.T) {
	var got []Message
	cfg := DefaultConfig()
	a := NewAssembler(cfg, MessageHandler(func(msg Message) {
		got = append(got, msg)
	}))
	stream := appendFrames(nil,
		mustFrame(t, Text, true, []byte("one"), true),
		mustFrame(t, Text, true, []byte("two"), true),
	)
	if err := a.Feed(stream); err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(got) != 2 || string(got[1].Data) != "two" {
		t.Fatalf("handler messages = %+v", got)
	}
	if len(a.Messages()) != 0 {
		t.Fatal("handler messages were also queued")
	}
	a.Reset()
	if a.Stats().Messages != 0 || a.Closed() {
		t.Fatal("Reset did not clear state")
	}
}

func TestHugeDeclaredLengthIsRejectedBeforeAllocation(t *testing.T) {
	header := []byte{0x82, 0x80 | 127, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	a := NewAssembler(DefaultConfig())
	err := a.Feed(header)
	if !errors.Is(err, ErrMessageTooBig) {
		t.Fatalf("Feed = %v, want ErrMessageTooBig", err)
	}
	if got := a.Stats().BufferedBytes; got != 0 {
		t.Fatalf("BufferedBytes = %d, want 0", got)
	}
}

func TestCloseDoesNotMarkProtocolBroken(t *testing.T) {
	a := NewAssembler(DefaultConfig())
	if err := a.Feed(mustFrame(t, Binary, false, []byte("partial"), true)); err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if err := a.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	stats := a.Stats()
	if !stats.Closed || stats.Broken {
		t.Fatalf("stats = %+v", stats)
	}
	if err := a.Feed(nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("Feed after Close = %v, want ErrClosed", err)
	}
}
