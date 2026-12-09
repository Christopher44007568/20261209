package wsasm

import (
	"bytes"
	"errors"
	"testing"
)

func TestFrameHeaderRoundTrip(t *testing.T) {
	payloads := [][]byte{
		nil,
		bytes.Repeat([]byte("a"), 125),
		bytes.Repeat([]byte("b"), 126),
		bytes.Repeat([]byte("c"), 65535),
		bytes.Repeat([]byte("d"), 65536),
	}
	for _, payload := range payloads {
		frame := encodeFrame(Binary, true, true, testKey, payload)
		h, n, err := DecodeFrameHeader(frame)
		if err != nil {
			t.Fatalf("len %d: %v", len(payload), err)
		}
		if n != h.HeaderLen || h.PayloadLen != uint64(len(payload)) || !h.Masked || !h.Fin {
			t.Fatalf("len %d: header = %+v, n = %d", len(payload), h, n)
		}
		got := make([]byte, len(payload))
		maskCopy(got, frame[n:], h.Mask, 0)
		if !bytes.Equal(got, payload) {
			t.Fatalf("len %d: payload mismatch", len(payload))
		}
	}
}

func TestParseIncompleteHeader(t *testing.T) {
	payload := bytes.Repeat([]byte("x"), 300)
	frame := encodeFrame(Binary, true, false, testKey, payload)
	for i := 0; i < 4; i++ {
		if _, err := ParseFrameHeader(frame[:i]); !errors.Is(err, ErrIncomplete) {
			t.Fatalf("prefix %d: err = %v", i, err)
		}
	}
	if _, err := ParseFrameHeader(frame[:4]); err != nil {
		t.Fatalf("complete header: %v", err)
	}
}

func TestNonMinimalLengthEncodingRejected(t *testing.T) {
	short126 := []byte{0x82, 126, 0, 100}
	if _, _, err := DecodeFrameHeader(short126); !errors.Is(err, ErrProtocol) {
		t.Fatalf("16-bit non-minimal length = %v", err)
	}
	short127 := []byte{0x82, 127, 0, 0, 0, 0, 0, 0, 0, 125}
	if _, _, err := DecodeFrameHeader(short127); !errors.Is(err, ErrProtocol) {
		t.Fatalf("64-bit non-minimal length = %v", err)
	}
}

func TestMaskPayloadAtEveryOffset(t *testing.T) {
	plain := []byte("0123456789abcdefghijklmnopqrstuvwxyz")
	for offset := 0; offset < 17; offset++ {
		masked := append([]byte(nil), plain...)
		MaskPayload(masked, testKey, offset)
		MaskPayload(masked, testKey, offset)
		if !bytes.Equal(masked, plain) {
			t.Fatalf("offset %d did not round-trip", offset)
		}
	}
}

func TestEncodeRejectsReservedAndInvalidControl(t *testing.T) {
	if _, err := EncodeFrame(FrameHeader{Fin: true, Opcode: 0x3}, nil); !errors.Is(err, ErrProtocol) {
		t.Fatalf("reserved opcode = %v", err)
	}
	if _, err := EncodeFrame(FrameHeader{Fin: true, Opcode: Ping, RSV1: true}, nil); !errors.Is(err, ErrProtocol) {
		t.Fatalf("reserved bit = %v", err)
	}
	if _, err := EncodeFrame(FrameHeader{Fin: true, Opcode: Ping}, make([]byte, 126)); !errors.Is(err, ErrProtocol) {
		t.Fatalf("oversized control = %v", err)
	}
}
