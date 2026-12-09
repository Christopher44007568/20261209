package histogramagg

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"
)

// buildStream fills a per-stream histogram from a shard of values.
func buildStream(t *testing.T, values []int64) *Histogram {
	t.Helper()
	h, err := NewInt(0, 10, 10)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range values {
		h.ObserveInt(v)
	}
	return h
}

// shardValues splits values into k streams without changing membership.
func shardValues(values []int64, k int) [][]int64 {
	shards := make([][]int64, k)
	for i, v := range values {
		shards[i%k] = append(shards[i%k], v)
	}
	return shards
}

func TestMergeOrderIndependent(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const total = 20000
	values := make([]int64, total)
	for i := range values {
		values[i] = int64(rng.Intn(201)) - 100 // includes negatives and boundaries
	}

	streamCount := 8
	shards := shardValues(values, streamCount)
	streams := make([]*Histogram, streamCount)
	for i, shard := range shards {
		streams[i] = buildStream(t, shard)
	}

	// Reference: single histogram observing every value directly.
	reference := buildStream(t, values)

	// Merge in forward order.
	forward, _ := NewInt(0, 10, 10)
	for _, s := range streams {
		if err := forward.Merge(s); err != nil {
			t.Fatal(err)
		}
	}

	// Merge in reverse order after shuffling the stream slice.
	perm := rng.Perm(streamCount)
	shuffled, _ := NewInt(0, 10, 10)
	for _, j := range perm {
		if err := shuffled.Merge(streams[j]); err != nil {
			t.Fatal(err)
		}
	}

	want := reference.Snapshot()
	for name, got := range map[string][]uint64{
		"forward":  forward.Snapshot(),
		"shuffled": shuffled.Snapshot(),
	} {
		if len(got) != len(want) {
			t.Fatalf("%s: length mismatch", name)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s bucket %d: got %d want %d", name, i, got[i], want[i])
			}
		}
		if got := forward.Total(); got != total {
			t.Fatalf("total: got %d want %d", got, total)
		}
	}
}

func TestMergeIsZeroErrorAndTotalConserved(t *testing.T) {
	values := []int64{-5, 0, 10, 10, 25, 99, 100, -1}
	a := buildStream(t, values[:4])
	b := buildStream(t, values[4:])
	if err := a.Merge(b); err != nil {
		t.Fatal(err)
	}
	reference := buildStream(t, values)

	var diff uint64
	got, want := a.Snapshot(), reference.Snapshot()
	for i := range want {
		if got[i] < want[i] {
			diff += want[i] - got[i]
		} else {
			diff += got[i] - want[i]
		}
	}
	if diff != 0 {
		t.Fatalf("merge error = %d, want 0 (%v vs %v)", diff, got, want)
	}
	if a.Total() != uint64(len(values)) {
		t.Fatalf("total not conserved: %d", a.Total())
	}
}

func TestBucketStateBounded(t *testing.T) {
	const innerN = 5
	h, _ := NewInt(0, 10, innerN)
	rng := rand.New(rand.NewSource(7))
	for i := 0; i < 100000; i++ {
		h.ObserveInt(int64(rng.Intn(2000)) - 1000)
	}
	if got := len(h.Snapshot()); got != innerN+2 {
		t.Fatalf("state size grew to %d, want fixed %d", got, innerN+2)
	}
	if h.BucketCount() != innerN {
		t.Fatalf("inner bucket count changed: %d", h.BucketCount())
	}
	if h.Total() != 100000 {
		t.Fatalf("total %d, want 100000", h.Total())
	}
}

func TestMergeRejectsMismatchedLayout(t *testing.T) {
	a, _ := NewInt(0, 10, 5)
	b, _ := NewInt(0, 20, 5)
	if err := a.Merge(b); err != ErrLayoutMismatch {
		t.Fatalf("got %v, want ErrLayoutMismatch", err)
	}
	c, _ := New(0, 10, 5)
	if err := a.Merge(c); err != ErrLayoutMismatch {
		t.Fatalf("int/float merge: got %v, want ErrLayoutMismatch", err)
	}
	if err := a.Merge(nil); err != ErrLayoutMismatch {
		t.Fatalf("nil merge: got %v, want ErrLayoutMismatch", err)
	}
}

func TestMergeDetectsCountOverflow(t *testing.T) {
	a, _ := NewInt(0, 10, 2)
	b, _ := NewInt(0, 10, 2)
	// Force near-maximum counts directly through the internal state.
	a.counts[1] = math.MaxUint64
	b.counts[1] = 1
	if err := a.Merge(b); err != ErrCountOverflow {
		t.Fatalf("got %v, want ErrCountOverflow", err)
	}
}

func TestBatchCompletionUnder40ms(t *testing.T) {
	if testing.Short() {
		t.Skip("performance check skipped in -short mode")
	}
	rng := rand.New(rand.NewSource(99))
	const (
		streams   = 16
		perStream = 100000
	)
	streamHist := make([]*Histogram, streams)
	values := make([][]int64, streams)
	for s := range streamHist {
		values[s] = make([]int64, perStream)
		for i := range values[s] {
			values[s][i] = int64(rng.Intn(201)) - 100
		}
	}

	start := time.Now()
	for s := range streamHist {
		streamHist[s], _ = NewInt(0, 10, 10)
		for _, v := range values[s] {
			streamHist[s].ObserveInt(v)
		}
	}
	merged, _ := NewInt(0, 10, 10)
	for _, h := range streamHist {
		if err := merged.Merge(h); err != nil {
			t.Fatal(err)
		}
	}
	elapsed := time.Since(start)

	if merged.Total() != streams*perStream {
		t.Fatalf("total %d, want %d", merged.Total(), streams*perStream)
	}
	if raceInstrumented {
		t.Logf("race build: timing assertion relaxed, batch took %v", elapsed)
	} else if elapsed >= 40*time.Millisecond {
		t.Fatalf("batch took %v, want < 40ms", elapsed)
	}
	t.Logf("processed %d observations across %d streams in %v", streams*perStream, streams, elapsed)
}

func BenchmarkObserveAndMerge(b *testing.B) {
	for _, n := range []int{1000, 100000} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			values := make([]int64, n)
			rng := rand.New(rand.NewSource(1))
			for i := range values {
				values[i] = int64(rng.Intn(201)) - 100
			}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				h, _ := NewInt(0, 10, 10)
				for _, v := range values {
					h.ObserveInt(v)
				}
			}
		})
	}
}
