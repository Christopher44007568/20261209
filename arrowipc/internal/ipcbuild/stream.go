package ipcbuild

import (
	"bytes"
	"encoding/binary"
)

var le = binary.LittleEndian

const continuation = 0xFFFFFFFF

// WriteFrame emits one IPC message: [0xFFFFFFFF][metaLen][meta padded][body].
func WriteFrame(w *bytes.Buffer, meta, body []byte) {
	var hdr [8]byte
	le.PutUint32(hdr[0:], continuation)
	le.PutUint32(hdr[4:], uint32(len(meta)))
	w.Write(hdr[:])
	w.Write(meta)
	if pad := pad8(len(meta)); pad > 0 {
		w.Write(make([]byte, pad))
	}
	w.Write(body)
}

// WriteEOS emits the end-of-stream marker (two uint32 words).
func WriteEOS(w *bytes.Buffer) {
	var hdr [8]byte
	le.PutUint32(hdr[0:], continuation)
	le.PutUint32(hdr[4:], 0)
	w.Write(hdr[:])
}

func pad8(n int) int {
	if r := n % 8; r != 0 {
		return 8 - r
	}
	return 0
}

// BodyBuilder lays out Arrow body buffers in canonical order with 8-byte
// alignment and records BufferSpec metadata for the flatbuffer header.
type BodyBuilder struct {
	body  bytes.Buffer
	bufs  []BufferSpec
	nodes []NodeSpec
}

func NewBodyBuilder() *BodyBuilder { return &BodyBuilder{} }

func (bb *BodyBuilder) align() {
	if r := bb.body.Len() % 8; r != 0 {
		bb.body.Write(make([]byte, 8-r))
	}
}

// Node records a FieldNode (pre-order DFS, one per field including children).
func (bb *BodyBuilder) Node(length, nullCount int64) {
	bb.nodes = append(bb.nodes, NodeSpec{Length: length, NullCount: nullCount})
}

// Buffer appends one type/validity buffer and records its offset and length.
// A nil slice emits a zero-length buffer slot (still occupies a Buffer entry).
func (bb *BodyBuilder) Buffer(data []byte) {
	bb.align()
	spec := BufferSpec{Offset: int64(bb.body.Len()), Length: int64(len(data))}
	bb.body.Write(data)
	if r := len(data) % 8; r != 0 {
		bb.body.Write(make([]byte, 8-r))
	}
	bb.bufs = append(bb.bufs, spec)
}

func (bb *BodyBuilder) Nodes() []NodeSpec     { return bb.nodes }
func (bb *BodyBuilder) Buffers() []BufferSpec { return bb.bufs }
func (bb *BodyBuilder) Body() []byte          { return bb.body.Bytes() }

// ValidityBitmap builds an LSB-first bitmap; nil means "all valid" is handled
// by the caller choosing whether to emit the buffer at all.
func ValidityBitmap(valid []bool) []byte {
	if len(valid) == 0 {
		return []byte{}
	}
	out := make([]byte, (len(valid)+7)/8)
	for i, ok := range valid {
		if ok {
			out[i>>3] |= 1 << uint(i&7)
		}
	}
	return out
}
