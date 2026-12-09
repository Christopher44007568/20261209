package topk

import (
	"container/heap"
	"errors"
	"sort"
	"sync"
	"time"
)

// Config configures a sliding-window Top-K tracker.
type Config struct {
	// K is the maximum number of candidates returned.
	K int
	// WindowSize is the event-time length of the sliding window.
	WindowSize time.Duration
	// PaneWidth splits the window into fixed tumbling panes. A smaller
	// width gives finer eviction granularity at the cost of more panes.
	// Zero defaults to WindowSize/10 (minimum one nanosecond).
	PaneWidth time.Duration
	// MaxLateness bounds how far behind the largest observed timestamp an
	// event may still arrive. Events in already sealed panes are dropped.
	// Zero defaults to PaneWidth.
	MaxLateness time.Duration
}

// Item is one ranked candidate.
type Item struct {
	Key   string
	Count int64
}

// Stats exposes bounded-state bookkeeping for tests and monitoring.
type Stats struct {
	PaneCount   int
	ActiveKeys  int
	HeapEntries int
	Dropped     int64
	Watermark   time.Time
	MaxObserved time.Time
}

type entry struct {
	key   string
	count int64
	index int
}

type maxHeap []*entry

func (h maxHeap) Len() int { return len(h) }

// Higher count ranks first; the smaller key wins ties so rankings are
// deterministic under out-of-order and concurrent updates.
func (h maxHeap) Less(i, j int) bool {
	if h[i].count != h[j].count {
		return h[i].count > h[j].count
	}
	return h[i].key < h[j].key
}

func (h maxHeap) Swap(i, j int) {
	h[i], h[j] = h[j], h[i]
	h[i].index = i
	h[j].index = j
}

func (h *maxHeap) Push(x any) {
	node := x.(*entry)
	node.index = len(*h)
	*h = append(*h, node)
}

func (h *maxHeap) Pop() any {
	old := *h
	n := len(old)
	node := old[n-1]
	old[n-1] = nil
	*h = old[:n-1]
	return node
}

// Tracker maintains the most frequent keys over an event-time sliding
// window. It is safe for concurrent use.
type Tracker struct {
	mu sync.RWMutex

	k           int
	windowNanos int64
	paneNanos   int64
	lateNanos   int64

	// panes holds per-pane counts; paneOrder keeps their indices sorted.
	panes     map[int64]map[string]int64
	paneOrder []int64

	// totals is the live window aggregate; ranking is its heap view.
	totals  map[string]int64
	ranking maxHeap
	nodes   map[string]*entry

	maxNanos int64
	dropped  int64
}

// New builds a tracker and validates its configuration.
func New(cfg Config) (*Tracker, error) {
	if cfg.K <= 0 {
		return nil, errors.New("topk: K must be positive")
	}
	if cfg.WindowSize <= 0 {
		return nil, errors.New("topk: WindowSize must be positive")
	}
	paneNanos := int64(cfg.PaneWidth)
	if paneNanos == 0 {
		paneNanos = int64(cfg.WindowSize) / 10
		if paneNanos == 0 {
			paneNanos = 1
		}
	}
	if paneNanos <= 0 {
		return nil, errors.New("topk: PaneWidth must be positive")
	}
	lateNanos := int64(cfg.MaxLateness)
	if lateNanos == 0 {
		lateNanos = paneNanos
	}
	if lateNanos < 0 || lateNanos > int64(cfg.WindowSize) {
		return nil, errors.New("topk: MaxLateness must be within [0, WindowSize]")
	}

	t := &Tracker{
		k:           cfg.K,
		windowNanos: int64(cfg.WindowSize),
		paneNanos:   paneNanos,
		lateNanos:   lateNanos,
		panes:       make(map[int64]map[string]int64),
		totals:      make(map[string]int64),
		nodes:       make(map[string]*entry),
	}
	heap.Init(&t.ranking)
	return t, nil
}

func (t *Tracker) paneIndex(tsNanos int64) int64 {
	idx := tsNanos / t.paneNanos
	if tsNanos < 0 && tsNanos%t.paneNanos != 0 {
		idx--
	}
	return idx
}

func (t *Tracker) insertPaneOrder(idx int64) {
	pos := sort.Search(len(t.paneOrder), func(i int) bool {
		return t.paneOrder[i] >= idx
	})
	t.paneOrder = append(t.paneOrder, 0)
	copy(t.paneOrder[pos+1:], t.paneOrder[pos:])
	t.paneOrder[pos] = idx
}
