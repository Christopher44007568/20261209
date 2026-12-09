package topk

import (
	"strconv"
	"sync"
	"testing"
	"time"
)

func TestConcurrentConsistency(t *testing.T) {
	tr := newTestTracker(t, 5)
	base := time.Unix(0, 0)

	const writers = 8
	const perWriter = 500
	var wg sync.WaitGroup

	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < perWriter; i++ {
				key := string(rune('a' + (i % 6)))
				ts := base.Add(time.Duration(i%20) * 100 * time.Millisecond)
				tr.Add(ts, key)
				_ = tr.TopK()
			}
		}(w)
	}
	wg.Wait()

	stats := tr.Snapshot()
	if stats.ActiveKeys != stats.HeapEntries {
		t.Fatalf("active keys %d != heap entries %d", stats.ActiveKeys, stats.HeapEntries)
	}

	var sum int64
	for _, item := range tr.TopK() {
		if tr.Count(item.Key) != item.Count {
			t.Fatalf("count mismatch for %s", item.Key)
		}
		sum += item.Count
	}

	var paneSum int64
	tr.mu.RLock()
	for _, pane := range tr.panes {
		for _, n := range pane {
			paneSum += n
		}
	}
	totalSum := sum
	for key, n := range tr.totals {
		found := false
		for _, item := range tr.TopK() {
			if item.Key == key {
				found = true
				break
			}
		}
		if !found {
			totalSum += n
		}
	}
	tr.mu.RUnlock()

	if paneSum != totalSum {
		t.Fatalf("pane totals %d != aggregate totals %d", paneSum, totalSum)
	}
}

func TestStateBound(t *testing.T) {
	tr, err := New(Config{
		K:           10,
		WindowSize:  time.Second,
		PaneWidth:   100 * time.Millisecond,
		MaxLateness: 100 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}

	base := time.Unix(0, 0)
	for i := 0; i < 5000; i++ {
		ts := base.Add(time.Duration(i) * time.Millisecond)
		tr.Add(ts, "key-"+strconv.Itoa(i%50))
	}

	stats := tr.Snapshot()
	maxPanes := int(time.Second/(100*time.Millisecond)) + 2
	if stats.PaneCount > maxPanes {
		t.Fatalf("pane count %d exceeds bound %d", stats.PaneCount, maxPanes)
	}
	if stats.HeapEntries != stats.ActiveKeys {
		t.Fatalf("heap entries %d != active keys %d", stats.HeapEntries, stats.ActiveKeys)
	}

	for _, item := range tr.TopK() {
		if item.Count <= 0 {
			t.Fatalf("non-positive count for %s", item.Key)
		}
	}
}

func BenchmarkAdd(b *testing.B) {
	tr, _ := New(Config{
		K:           20,
		WindowSize:  time.Minute,
		PaneWidth:   time.Second,
		MaxLateness: time.Second,
	})
	base := time.Unix(0, 0)
	keys := make([]string, 1000)
	for i := range keys {
		keys[i] = "key-" + strconv.Itoa(i)
	}

	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		ts := base.Add(time.Duration(i) * time.Millisecond)
		tr.Add(ts, keys[i%len(keys)])
	}
}

func BenchmarkTopK(b *testing.B) {
	tr, _ := New(Config{
		K:           20,
		WindowSize:  time.Hour,
		PaneWidth:   time.Minute,
		MaxLateness: time.Minute,
	})
	base := time.Unix(0, 0)
	for i := 0; i < 10000; i++ {
		tr.Add(base.Add(time.Duration(i)*time.Millisecond), strconv.Itoa(i%500))
	}

	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = tr.TopK()
	}
}

func BenchmarkAddParallel(b *testing.B) {
	tr, _ := New(Config{
		K:           20,
		WindowSize:  time.Hour,
		PaneWidth:   time.Second,
		MaxLateness: time.Second,
	})
	base := time.Unix(0, 0)

	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			ts := base.Add(time.Duration(i) * time.Millisecond)
			tr.Add(ts, "key-"+strconv.Itoa(i%1000))
			i++
		}
	})
}
