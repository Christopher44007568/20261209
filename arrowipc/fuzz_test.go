package arrowipc

import (
	"io"
	"math/rand/v2"
	"testing"
)

// TestRandomizedSplitsAndBatches builds streams with random batch sizes and
// column subsets, then decodes them through random-sized reads. This is a
// deterministic PRNG fuzz over framing and buffer-layout boundaries.
func TestRandomizedSplitsAndBatches(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x51eeed, 0xabcdef))
	pool := allColumnSpecs()

	for iter := 0; iter < 40; iter++ {
		// Pick a random non-empty column subset.
		specs := []colSpec{pool[rng.IntN(len(pool))]}
		for extra := rng.IntN(4); extra > 0; extra-- {
			specs = append(specs, pool[rng.IntN(len(pool))])
		}

		batchRows := make([]int, 1+rng.IntN(5))
		for i := range batchRows {
			batchRows[i] = rng.IntN(20) // includes frequent zero-row batches
		}
		stream := buildStream(specs, batchRows)

		// Re-feed with random chunk boundaries.
		pr := &randReader{data: stream, rng: rng}
		r, err := NewStreamReader(pr)
		if err != nil {
			t.Fatalf("iter %d constructor: %v", iter, err)
		}
		base := 0
		for _, wantRows := range batchRows {
			batch, err := r.Next()
			if err != nil {
				t.Fatalf("iter %d Next: %v", iter, err)
			}
			if batch.Rows != wantRows {
				t.Fatalf("iter %d rows=%d want %d", iter, batch.Rows, wantRows)
			}
			verifyBatch(t, specs, batch, base)
			base += wantRows
		}
		if _, err := r.Next(); err != ErrEOS {
			t.Fatalf("iter %d terminal=%v", iter, err)
		}
	}
}

type randReader struct {
	data []byte
	pos  int
	rng  *rand.Rand
}

func (c *randReader) Read(p []byte) (int, error) {
	if c.pos >= len(c.data) {
		return 0, io.EOF
	}
	size := 1 + c.rng.IntN(128)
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
