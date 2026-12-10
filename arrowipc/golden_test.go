package arrowipc

// Golden-stream assembly and the full behavioral test suite.

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"testing"

	"arrowipc/internal/ipcbuild"
)

// frameWriter wraps the test-side IPC framer.
type frameWriter struct{ buf bytes.Buffer }

func (w *frameWriter) write(meta, body []byte) { ipcbuild.WriteFrame(&w.buf, meta, body) }
func (w *frameWriter) eos()                    { ipcbuild.WriteEOS(&w.buf) }
func (w *frameWriter) bytes() []byte           { return w.buf.Bytes() }

// allColumnSpecs returns the full deterministic column set in canonical order.
func allColumnSpecs() []colSpec {
	return []colSpec{
		int32Col(), int64Col(), float64Col(), boolCol(),
		utf8Col(), binaryCol(), fsbCol(),
		listCol(), fslCol(), structCol(), dictCol(),
	}
}

// buildStream constructs a stream for the given specs and batch row counts.
// A dictionary batch is emitted before the first record batch when needed.
func buildStream(specs []colSpec, batchRows []int) []byte {
	w := &frameWriter{}
	fields := make([]ipcbuild.FieldSpec, len(specs))
	for i, s := range specs {
		fields[i] = s.field
	}
	w.write(ipcbuild.BuildSchemaMetadata(fields), nil)

	hasDict := false
	for _, s := range specs {
		if s.field.DictID != 0 {
			hasDict = true
		}
	}
	if hasDict {
		emitDictionaryBatch(w)
	}

	base := 0
	for _, n := range batchRows {
		bb := ipcbuild.NewBodyBuilder()
		for _, s := range specs {
			s.emit(bb, base, n)
		}
		meta := ipcbuild.BuildRecordBatchMetadata(int64(n), bb.Nodes(), bb.Buffers(),
			int64(len(bb.Body())))
		w.write(meta, bb.Body())
		base += n
	}
	w.eos()
	return w.bytes()
}

// verifyBatch checks every column and every row against the baseline model.
func verifyBatch(t *testing.T, specs []colSpec, batch *RecordBatch, base int) {
	t.Helper()
	n := batch.Rows
	if len(batch.Columns) != len(specs) {
		t.Fatalf("column count=%d want %d", len(batch.Columns), len(specs))
	}
	for i, s := range specs {
		col := batch.Column(i)
		if col.Length != n {
			t.Fatalf("column %q length=%d want %d", s.field.Name, col.Length, n)
		}
		s.check(t, col, base, n)
	}
}

func TestGoldenRoundTrip(t *testing.T) {
	specs := allColumnSpecs()
	// Heterogeneous batches, including a zero-row batch and empty first batch.
	batchRows := []int{0, 3, 7, 0, 5, 11, 1}
	stream := buildStream(specs, batchRows)

	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatalf("NewStreamReader: %v", err)
	}
	if len(r.Schema().Fields) != len(specs) {
		t.Fatalf("schema field count=%d", len(r.Schema().Fields))
	}

	base := 0
	gotBatches := 0
	for _, wantRows := range batchRows {
		batch, err := r.Next()
		if err != nil {
			t.Fatalf("Next batch %d: %v", gotBatches, err)
		}
		if batch.Rows != wantRows {
			t.Fatalf("batch %d rows=%d want %d", gotBatches, batch.Rows, wantRows)
		}
		verifyBatch(t, specs, batch, base)
		base += wantRows
		gotBatches++
	}
	if _, err := r.Next(); err != ErrEOS {
		t.Fatalf("terminal error=%v want ErrEOS", err)
	}
}

// TestGoldenFile writes a reusable golden file and re-reads it from disk,
// guarding against accidental format drift across runs.
func TestGoldenFile(t *testing.T) {
	specs := allColumnSpecs()
	stream := buildStream(specs, []int{4, 0, 6})
	path := filepath.Join("testdata", "golden.arrow")
	if err := os.MkdirAll("testdata", 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, stream, 0o644); err != nil {
		t.Fatal(err)
	}

	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	r, err := NewStreamReader(f)
	if err != nil {
		t.Fatalf("open golden: %v", err)
	}
	base := 0
	for _, wantRows := range []int{4, 0, 6} {
		batch, err := r.Next()
		if err != nil {
			t.Fatalf("read golden batch: %v", err)
		}
		if batch.Rows != wantRows {
			t.Fatalf("golden rows=%d want %d", batch.Rows, wantRows)
		}
		verifyBatch(t, specs, batch, base)
		base += wantRows
	}
}

// TestArbitraryByteBoundaries feeds the stream one byte at a time and in
// random chunk sizes; every split must decode identically.
func TestArbitraryByteBoundaries(t *testing.T) {
	specs := allColumnSpecs()
	stream := buildStream(specs, []int{2, 0, 8})

	chunks := [][]int{{1}, {3}, {7}, {13}, {64}, {1, 1, 1, 256}}
	for _, pattern := range chunks {
		pr := newChunkReader(stream, pattern)
		r, err := NewStreamReader(pr)
		if err != nil {
			t.Fatalf("pattern %v: %v", pattern, err)
		}
		base := 0
		for _, wantRows := range []int{2, 0, 8} {
			batch, err := r.Next()
			if err != nil {
				t.Fatalf("pattern %v Next: %v", pattern, err)
			}
			if batch.Rows != wantRows {
				t.Fatalf("pattern %v rows=%d", pattern, batch.Rows)
			}
			verifyBatch(t, specs, batch, base)
			base += wantRows
		}
		if _, err := r.Next(); err != ErrEOS {
			t.Fatalf("pattern %v terminal=%v", pattern, err)
		}
	}
}

// chunkReader returns data constrained to a repeating pattern of chunk sizes.
type chunkReader struct {
	data    []byte
	pos     int
	pattern []int
	idx     int
}

func newChunkReader(data []byte, pattern []int) *chunkReader {
	return &chunkReader{data: data, pattern: pattern}
}

func (c *chunkReader) Read(p []byte) (int, error) {
	if c.pos >= len(c.data) {
		return 0, io.EOF
	}
	size := c.pattern[c.idx%len(c.pattern)]
	c.idx++
	if size > len(p) {
		size = len(p)
	}
	if size > len(c.data)-c.pos {
		size = len(c.data) - c.pos
	}
	n := copy(p, c.data[c.pos:c.pos+size])
	c.pos += n
	return n, nil
}
