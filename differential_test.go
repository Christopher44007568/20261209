package topk

import (
	"math/rand/v2"
	"sort"
	"testing"
	"time"
)

type rawEvent struct {
	ts  int64
	key string
}

func TestDifferentialAgainstBruteForce(t *testing.T) {
	const k = 4
	const window = int64(1000)
	const lateness = int64(150)
	const paneWidth = int64(100)

	tr, err := New(Config{
		K:           k,
		WindowSize:  time.Duration(window),
		PaneWidth:   time.Duration(paneWidth),
		MaxLateness: time.Duration(lateness),
	})
	if err != nil {
		t.Fatal(err)
	}

	rng := rand.New(rand.NewPCG(42, 99))

	var accepted []rawEvent
	var maxTS int64

	for i := 0; i < 3000; i++ {
		jitter := int64(rng.IntN(400))
		ts := maxTS + 50 - jitter
		if ts < 0 {
			ts = 0
		}
		key := "k" + string(rune('a'+rng.IntN(8)))

		watermark := maxTS - lateness
		if ts < watermark {
			if tr.Add(time.Unix(0, ts), key) {
				t.Fatal("tracker accepted an event behind its watermark")
			}
			continue
		}
		if ts > maxTS {
			maxTS = ts
		}
		if !tr.Add(time.Unix(0, ts), key) {
			t.Fatal("tracker dropped an event above its watermark")
		}
		accepted = append(accepted, rawEvent{ts, key})

		if i%37 == 0 {
			assertMatchesBruteForce(t, tr, accepted, maxTS-lateness, window, paneWidth, k)
		}
	}
	assertMatchesBruteForce(t, tr, accepted, maxTS-lateness, window, paneWidth, k)
}

func assertMatchesBruteForce(
	t *testing.T,
	tr *Tracker,
	events []rawEvent,
	watermark, window, paneWidth int64,
	k int,
) {
	t.Helper()
	cutoff := watermark - window
	counts := make(map[string]int64)
	for _, ev := range events {
		paneEnd := (ev.ts/paneWidth + 1) * paneWidth
		if paneEnd > cutoff {
			counts[ev.key]++
		}
	}

	type pair struct {
		key   string
		count int64
	}
	var sorted []pair
	for key, count := range counts {
		sorted = append(sorted, pair{key, count})
	}
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].count != sorted[j].count {
			return sorted[i].count > sorted[j].count
		}
		return sorted[i].key < sorted[j].key
	})
	if len(sorted) > k {
		sorted = sorted[:k]
	}

	got := tr.TopK()
	if len(got) != len(sorted) {
		t.Fatalf("TopK len %d, want %d", len(got), len(sorted))
	}
	for i, want := range sorted {
		if got[i].Key != want.key || got[i].Count != want.count {
			t.Fatalf("rank %d: got %+v want %+v", i, got[i], want)
		}
	}
}
