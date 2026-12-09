package wsasm

import (
	"encoding/binary"
	"errors"
	"fmt"
)

// OpCode is a WebSocket frame opcode.
type OpCode uint8

const (
	Continuation OpCode = 0x0
	Text         OpCode = 0x1
	Binary       OpCode = 0x2
	CloseMessage OpCode = 0x8
	Ping         OpCode = 0x9
	Pong         OpCode = 0xa
)

const (
	OpContinuation = Continuation
	OpText         = Text
	OpBinary       = Binary
	OpClose        = CloseMessage
	OpPing         = Ping
	OpPong         = Pong

	OpcodeContinuation = Continuation
	OpcodeText         = Text
	OpcodeBinary       = Binary
	OpcodeClose        = CloseMessage
	OpcodePing         = Ping
	OpcodePong         = Pong
)

const (
	maxControlPayload = 125
	maxHeaderSize     = 14
)

var (
	ErrIncomplete = errors.New("wsasm: incomplete frame")
	ErrProtocol   = errors.New("wsasm: protocol error")
)

// FrameHeader is the decoded RFC 6455 frame header.
type FrameHeader struct {
	Fin        bool
	RSV1       bool
	RSV2       bool
	RSV3       bool
	Opcode     OpCode
	Masked     bool
	PayloadLen uint64
	Mask       [4]byte
	HeaderLen  int
}

// IsControl reports whether the frame is a control frame.
func (h FrameHeader) IsControl() bool {
	return h.Opcode&0x8 != 0
}

// ValidOpcode reports whether op is a defined RFC 6455 opcode.
func ValidOpcode(op OpCode) bool {
	switch op {
	case Continuation, Text, Binary, CloseMessage, Ping, Pong:
		return true
	default:
		return false
	}
}

func parseFrameHeader(data []byte) (FrameHeader, int, int, error) {
	var h FrameHeader
	if len(data) < 2 {
		return h, 0, 2 - len(data), ErrIncomplete
	}
	b0, b1 := data[0], data[1]
	h.Fin = b0&0x80 != 0
	h.RSV1 = b0&0x40 != 0
	h.RSV2 = b0&0x20 != 0
	h.RSV3 = b0&0x10 != 0
	h.Opcode = OpCode(b0 & 0x0f)
	h.Masked = b1&0x80 != 0
	lengthCode := b1 & 0x7f

	need := 2
	switch lengthCode {
	case 126:
		need += 2
	case 127:
		need += 8
	}
	if h.Masked {
		need += 4
	}
	if len(data) < need {
		return h, 0, need - len(data), ErrIncomplete
	}

	switch lengthCode {
	case 126:
		h.PayloadLen = uint64(binary.BigEndian.Uint16(data[2:4]))
		if h.PayloadLen < 126 {
			return h, 0, 0, protocolError("non-minimal payload length")
		}
	case 127:
		h.PayloadLen = binary.BigEndian.Uint64(data[2:10])
		if h.PayloadLen < 1<<16 {
			return h, 0, 0, protocolError("non-minimal payload length")
		}
		if h.PayloadLen>>63 != 0 {
			return h, 0, 0, protocolError("payload length has reserved high bit")
		}
	default:
		h.PayloadLen = uint64(lengthCode)
	}

	offset := 2
	if lengthCode == 126 {
		offset = 4
	} else if lengthCode == 127 {
		offset = 10
	}
	if h.Masked {
		copy(h.Mask[:], data[offset:offset+4])
	}
	h.HeaderLen = need
	return h, need, 0, nil
}

// ParseFrameHeader decodes one complete frame header.
func ParseFrameHeader(data []byte) (FrameHeader, error) {
	h, _, _, err := parseFrameHeader(data)
	return h, err
}

// DecodeFrameHeader decodes one frame header and returns its wire size.
func DecodeFrameHeader(data []byte) (FrameHeader, int, error) {
	h, n, _, err := parseFrameHeader(data)
	return h, n, err
}

// EncodeFrame builds a complete frame from h and payload. If h.Masked is set,
// the supplied mask key is applied to a copy of payload.
func EncodeFrame(h FrameHeader, payload []byte) ([]byte, error) {
	if !ValidOpcode(h.Opcode) {
		return nil, protocolError("unknown opcode 0x%x", h.Opcode)
	}
	if h.IsControl() && (!h.Fin || len(payload) > maxControlPayload) {
		return nil, protocolError("invalid control frame")
	}
	if h.RSV1 || h.RSV2 || h.RSV3 {
		return nil, protocolError("reserved bits are set")
	}
	return encodeFrame(h.Opcode, h.Fin, h.Masked, h.Mask, payload), nil
}

// BuildFrame builds an unmasked frame, suitable for server-to-client tests.
func BuildFrame(op OpCode, fin bool, payload []byte) ([]byte, error) {
	return EncodeFrame(FrameHeader{Fin: fin, Opcode: op}, payload)
}

// BuildMaskedFrame builds a client frame using key.
func BuildMaskedFrame(op OpCode, fin bool, payload []byte, key [4]byte) ([]byte, error) {
	return EncodeFrame(FrameHeader{Fin: fin, Opcode: op, Masked: true, Mask: key}, payload)
}

func encodeFrame(op OpCode, fin, masked bool, key [4]byte, payload []byte) []byte {
	length := len(payload)
	headerLen := 2
	switch {
	case length >= 1<<16:
		headerLen += 8
	case length >= 126:
		headerLen += 2
	}
	if masked {
		headerLen += 4
	}
	out := make([]byte, headerLen+length)
	if fin {
		out[0] = 0x80
	}
	out[0] |= byte(op)
	pos := 2
	switch {
	case length >= 1<<16:
		out[1] = 127
		binary.BigEndian.PutUint64(out[2:10], uint64(length))
		pos = 10
	case length >= 126:
		out[1] = 126
		binary.BigEndian.PutUint16(out[2:4], uint16(length))
		pos = 4
	default:
		out[1] = byte(length)
	}
	if masked {
		out[1] |= 0x80
		copy(out[pos:pos+4], key[:])
		pos += 4
		copy(out[pos:], payload)
		maskBytes(out[pos:], key, 0)
	} else {
		copy(out[pos:], payload)
	}
	return out
}

// MaskPayload applies or removes key in place. WebSocket masking is symmetric.
func MaskPayload(payload []byte, key [4]byte, offset int) {
	maskBytes(payload, key, offset)
}

func maskCopy(dst, src []byte, key [4]byte, offset int) {
	if len(dst) == 0 {
		return
	}
	start := offset & 3
	i := 0
	for i < len(dst) && (i+start)&3 != 0 {
		dst[i] = src[i] ^ key[(i+start)&3]
		i++
	}
	if i == len(dst) {
		return
	}
	copy(dst[i:], src[i:])
	maskWords(dst[i:], key)
}

func maskBytes(dst []byte, key [4]byte, offset int) {
	if len(dst) == 0 {
		return
	}
	start := offset & 3
	i := 0
	for i < len(dst) && (i+start)&3 != 0 {
		dst[i] ^= key[(i+start)&3]
		i++
	}
	if i == len(dst) {
		return
	}
	maskWords(dst[i:], key)
}

func maskWords(data []byte, key [4]byte) {
	mask := uint64(key[0]) | uint64(key[1])<<8 | uint64(key[2])<<16 | uint64(key[3])<<24
	mask |= mask << 32
	words := len(data) &^ 7
	for i := 0; i < words; i += 8 {
		v := binary.LittleEndian.Uint64(data[i:])
		binary.LittleEndian.PutUint64(data[i:], v^mask)
	}
	for i := words; i < len(data); i++ {
		data[i] ^= key[i&3]
	}
}

func protocolError(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrProtocol, fmt.Sprintf(format, args...))
}
