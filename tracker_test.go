package topk

import (
	"testing"
	"time"
)

func newTestTracker(t *testing.T, k int) *Tracker {
	t.Helper()
	tr, err := New(Config{
		K:           k,
		WindowSize:  10 * time.Second,
		PaneWidth:   time.Second,
		MaxLateness: time.Second,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return tr
}

func TestRankingAndTies(t *testing.T) {
	tr := newTestTracker(t, 3)
	base := time.Unix(100, 0)
	events := []struct {
		key string
		n   int
	}{
		{"a", 5}, {"b", 3}, {"c", 3}, {"d", 1},
	}
	for _, ev := range events {
		for i := 0; i < ev.n; i++ {
			if !tr.Add(base, ev.key) {
				t.Fatalf("Add %s dropped", ev.key)
			}
		}
	}

	got := tr.TopK()
	want := []Item{
		{Key: "a", Count: 5},
		{Key: "b", Count: 3},
		{Key: "c", Count: 3},
	}
	assertItems(t, got, want)
}

func TestWindowEviction(t *testing.T) {
	tr := newTestTracker(t, 2)
	base := time.Unix(0, 0)

	for i := 0; i < 6; i++ {
		tr.Add(base.Add(time.Duration(i)*time.Second), "a")
	}
	for i := 0; i < 2; i++ {
		tr.Add(base.Add(5*time.Second), "b")
	}

	tr.Add(base.Add(15*time.Second), "tick")

	got := tr.TopK()
	want := []Item{
		{Key: "a", Count: 2},
		{Key: "b", Count: 2},
	}
	assertItems(t, got, want)

	tr.Add(base.Add(17*time.Second), "tick")
	if got := tr.Count("a"); got != 0 {
		t.Fatalf("a = %d, want 0 after second slide", got)
	}
	if got := tr.Count("b"); got != 0 {
		t.Fatalf("b = %d, want 0 after second slide", got)
	}
	if got := tr.Count("tick"); got != 2 {
		t.Fatalf("tick = %d, want 2", got)
	}
}

func TestOutOfOrderAndDropped(t *testing.T) {
	tr := newTestTracker(t, 5)
	base := time.Unix(0, 0)

	tr.Add(base.Add(10*time.Second), "x")
	tr.Add(base.Add(10*time.Second), "x")

	if !tr.Add(base.Add(9500*time.Millisecond), "late-ok") {
		t.Fatal("event inside MaxLateness should be accepted")
	}
	if tr.Add(base.Add(8*time.Second), "late-drop") {
		t.Fatal("event behind watermark should be dropped")
	}

	stats := tr.Snapshot()
	if stats.Dropped != 1 {
		t.Fatalf("Dropped = %d, want 1", stats.Dropped)
	}
	if got := tr.Count("late-ok"); got != 1 {
		t.Fatalf("late-ok count = %d, want 1", got)
	}

	tr.Add(base.Add(20*time.Second), "y")
	if got := tr.Count("x"); got != 2 {
		t.Fatalf("x = %d, still inside 10s window with 1s lateness", got)
	}

	tr.Add(base.Add(30*time.Second), "z")
	stats = tr.Snapshot()
	if tr.Count("late-ok") != 0 || tr.Count("x") != 0 {
		t.Fatalf("old keys should be evicted: %+v", stats)
	}
	if tr.Count("y") != 1 || tr.Count("z") != 1 {
		t.Fatalf("recent keys missing: %+v", stats)
	}
}

func assertItems(t *testing.T, got, want []Item) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len = %d, want %d (%+v)", len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("position %d = %+v, want %+v (full: %+v)", i, got[i], want[i], got)
		}
	}
}

func TestConfigValidation(t *testing.T) {
	if _, err := New(Config{K: 0, WindowSize: time.Second}); err == nil {
		t.Fatal("K=0 must fail")
	}
	if _, err := New(Config{K: 1, WindowSize: -time.Second}); err == nil {
		t.Fatal("negative window must fail")
	}
	if _, err := New(Config{
		K: 1, WindowSize: time.Second, MaxLateness: 2 * time.Second,
	}); err == nil {
		t.Fatal("MaxLateness > WindowSize must fail")
	}
}
