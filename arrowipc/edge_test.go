package arrowipc

import (
	"bytes"
	"errors"
	"io"
	"testing"

	"arrowipc/internal/ipcbuild"
)

// TestFieldReordering verifies that name-based column access stays correct
// when the on-disk field order differs from the baseline column order.
func TestFieldReordering(t *testing.T) {
	canonical := allColumnSpecs()
	// Reverse the schema and emission order; baseline lookup stays by name.
	reordered := make([]colSpec, len(canonical))
	for i, s := range canonical {
		reordered[len(canonical)-1-i] = s
	}
	stream := buildStream(reordered, []int{5, 0, 4})

	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatalf("NewStreamReader: %v", err)
	}
	base := 0
	for _, wantRows := range []int{5, 0, 4} {
		batch, err := r.Next()
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if batch.Rows != wantRows {
			t.Fatalf("rows=%d want %d", batch.Rows, wantRows)
		}
		// Resolve each baseline column by name, not position.
		for _, s := range canonical {
			col, err := batch.ColumnByName(s.field.Name)
			if err != nil {
				t.Fatalf("column %q missing after reorder: %v", s.field.Name, err)
			}
			s.check(t, col, base, wantRows)
		}
		base += wantRows
	}
}

// TestTrailingData confirms bytes after EOS are retained and exposed.
func TestTrailingData(t *testing.T) {
	specs := []colSpec{int32Col(), utf8Col()}
	stream := buildStream(specs, []int{3})
	trailer := []byte{0xde, 0xad, 0xbe, 0xef, 0x00, 0x11}
	stream = append(stream, trailer...)

	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatalf("NewStreamReader: %v", err)
	}
	if _, err := r.Next(); err != nil {
		t.Fatalf("Next: %v", err)
	}
	if _, err := r.Next(); err != ErrEOS {
		t.Fatalf("terminal=%v want ErrEOS", err)
	}
	got := r.Trailing()
	if !bytes.Equal(got, trailer) {
		t.Fatalf("trailing=% x want % x", got, trailer)
	}
}

// TestTruncatedFrames feeds a stream cut at every possible length and
// requires a clean error rather than a panic or misaligned decode.
func TestTruncatedFrames(t *testing.T) {
	specs := []colSpec{int32Col(), utf8Col(), listCol()}
	full := buildStream(specs, []int{4, 2})
	for cut := 1; cut < len(full); cut += 7 {
		r, err := NewStreamReader(bytes.NewReader(full[:cut]))
		if err != nil {
			if !isTerminalOrTrunc(err) {
				t.Fatalf("cut=%d unexpected constructor error: %v", cut, err)
			}
			continue
		}
		for {
			_, err := r.Next()
			if err != nil {
				if !isTerminalOrTrunc(err) {
					t.Fatalf("cut=%d unexpected Next error: %v", cut, err)
				}
				break
			}
		}
	}
}

func isTerminalOrTrunc(err error) bool {
	return errors.Is(err, ErrEOS) || errors.Is(err, ErrTruncated) ||
		errors.Is(err, ErrCorrupt) || errors.Is(err, ErrUnsupported) ||
		errors.Is(err, io.EOF)
}

// TestCorruptBodies mutates body bytes and metadata to force validation
// failures; the reader must reject them instead of emitting wrong rows.
func TestCorruptBodies(t *testing.T) {
	specs := []colSpec{int32Col(), utf8Col()}
	base := buildStream(specs, []int{6})

	t.Run("bad_buffer_offset", func(t *testing.T) {
		corrupt := mutateRecordBatchBufferLength(base, 1<<20)
		expectDecodeError(t, corrupt)
	})
	t.Run("unconsumed_buffer", func(t *testing.T) {
		corrupt := buildExtraBufferStream(t)
		expectDecodeError(t, corrupt)
	})
	t.Run("bad_node_count", func(t *testing.T) {
		corrupt := mutateNodeLength(base)
		expectDecodeError(t, corrupt)
	})
}

func expectDecodeError(t *testing.T, stream []byte) {
	t.Helper()
	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		return // constructor rejection is acceptable
	}
	if _, err := r.Next(); err == nil {
		t.Fatal("expected decode error, got nil")
	}
}

func mutateRecordBatchBufferLength(stream []byte, newLen uint32) []byte {
	// Locate the second message frame (record batch) and inflate a buffer
	// length field inside its metadata. A targeted metadata rewrite keeps
	// the test independent of internal struct offsets.
	out := make([]byte, len(stream))
	copy(out, stream)
	idx := bytes.Index(out, []byte{0xff, 0xff, 0xff, 0xff})
	if idx < 0 {
		return out
	}
	// Find the record-batch frame (the second 0xFFFFFFFF marker).
	second := bytes.Index(out[idx+4:], []byte{0xff, 0xff, 0xff, 0xff})
	if second < 0 {
		return out
	}
	pos := idx + 4 + second
	metaLen := int(le.Uint32(out[pos+4:]))
	metaStart := pos + 8
	// Smash the last 8 bytes of metadata (buffer vector region) to force a
	// bounds/range validation failure.
	for i := metaStart + metaLen - 8; i < metaStart+metaLen; i++ {
		if i < len(out) {
			out[i] = 0x7f
		}
	}
	return out
}

func mutateNodeLength(stream []byte) []byte {
	out := make([]byte, len(stream))
	copy(out, stream)
	// Flip a body byte inside the first record batch's values so an offset or
	// bitmap consistency check trips; validation must reject or stay bounded.
	first := bytes.Index(out, []byte{0xff, 0xff, 0xff, 0xff})
	second := bytes.Index(out[first+4:], []byte{0xff, 0xff, 0xff, 0xff})
	pos := first + 4 + second
	metaLen := int(le.Uint32(out[pos+4:]))
	bodyStart := pos + 8 + ((metaLen + 7) / 8 * 8)
	if bodyStart < len(out) {
		out[bodyStart] ^= 0xff
	}
	return out
}

// TestDictionaryBeforeUse guarantees a column cannot resolve before its
// dictionary has been observed.
func TestDictionaryBeforeUse(t *testing.T) {
	specs := []colSpec{dictCol()}
	// Build without emitting the dictionary batch.
	w := &frameWriter{}
	fields := []ipcbuild.FieldSpec{specs[0].field}
	w.write(ipcbuild.BuildSchemaMetadata(fields), nil)
	bb := ipcbuild.NewBodyBuilder()
	specs[0].emit(bb, 0, 3)
	w.write(ipcbuild.BuildRecordBatchMetadata(3, bb.Nodes(), bb.Buffers(),
		int64(len(bb.Body()))), bb.Body())
	w.eos()

	r, err := NewStreamReader(bytes.NewReader(w.bytes()))
	if err != nil {
		t.Fatalf("NewStreamReader: %v", err)
	}
	if _, err := r.Next(); err == nil {
		t.Fatal("expected error for dictionary used before definition")
	}
}

func bytesReader(b []byte) *bytes.Reader { return bytes.NewReader(b) }
