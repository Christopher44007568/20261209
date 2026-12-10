package arrowipc

import (
	"bytes"
	"io"
	"testing"

	"arrowipc/internal/ipcbuild"
)

// buildWideStream builds a stream of large int64 batches used for throughput
// and memory measurements.
func buildWideStream(batchRows, batchCount int) ([]byte, int) {
	spec := int64Col()
	w := &frameWriter{}
	w.write(ipcbuild.BuildSchemaMetadata([]ipcbuild.FieldSpec{spec.field}), nil)
	for k := 0; k < batchCount; k++ {
		bb := ipcbuild.NewBodyBuilder()
		spec.emit(bb, k*batchRows, batchRows)
		meta := ipcbuild.BuildRecordBatchMetadata(int64(batchRows), bb.Nodes(),
			bb.Buffers(), int64(len(bb.Body())))
		w.write(meta, bb.Body())
	}
	w.eos()
	return w.bytes(), batchRows * 8
}

// BenchmarkStreamThroughput measures single-stream decode throughput. The
// body payload dominates framing and metadata, so bytes/second tracks the
// rate at which record data is validated and materialized.
func BenchmarkStreamThroughput(b *testing.B) {
	const rowsPerBatch = 1 << 16 // 65536 rows * 8B = 512 KiB per batch
	const batches = 64
	stream, payloadPerBatch := buildWideStream(rowsPerBatch, batches)
	totalPayload := int64(payloadPerBatch * batches)

	b.SetBytes(totalPayload)
	b.ReportAllocs()
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		r, err := NewStreamReader(bytes.NewReader(stream))
		if err != nil {
			b.Fatal(err)
		}
		rows := 0
		for {
			batch, err := r.Next()
			if err == io.EOF || err == ErrEOS {
				break
			}
			if err != nil {
				b.Fatal(err)
			}
			// Touch every value so the work cannot be optimized away.
			col := batch.Column(0)
			var sink int64
			for i := 0; i < col.Length; i++ {
				sink += col.Int64(i)
			}
			rows += col.Length
			if sink == 1<<62 {
				b.Fatal("impossible")
			}
		}
		if rows != rowsPerBatch*batches {
			b.Fatalf("decoded %d rows", rows)
		}
	}
}

// TestPeakMemoryBounded verifies retained payload memory never exceeds twice
// the largest single batch body, excluding transient GC slack.
func TestPeakMemoryBounded(t *testing.T) {
	const rowsPerBatch = 1 << 14 // 16384 * 8B = 128 KiB
	const batches = 32
	stream, payloadPerBatch := buildWideStream(rowsPerBatch, batches)

	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatal(err)
	}
	// Accounted live bytes include the current body and any dictionaries.
	limit := 2 * payloadPerBatch
	for {
		_, err := r.Next()
		if err == ErrEOS || err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if r.MaxLiveBytes() > limit {
			t.Fatalf("peak retained %d bytes exceeds 2x batch limit %d",
				r.MaxLiveBytes(), limit)
		}
	}
	if r.MaxLiveBytes() > limit {
		t.Fatalf("peak retained %d > limit %d", r.MaxLiveBytes(), limit)
	}
	t.Logf("largest batch=%d B, peak retained=%d B, ratio=%.2f",
		payloadPerBatch, r.MaxLiveBytes(),
		float64(r.MaxLiveBytes())/float64(payloadPerBatch))
}
