package topk

import (
	"container/heap"
	"time"
)

// Add records one occurrence of key observed at event time ts. Events
// older than the watermark (max timestamp - MaxLateness) are dropped.
// Slid-out panes are evicted atomically with the insert, so every
// snapshot reflects exactly the live window.
func (t *Tracker) Add(ts time.Time, key string) bool {
	tsNanos := ts.UnixNano()

	t.mu.Lock()
	defer t.mu.Unlock()

	watermark := t.maxNanos - t.lateNanos
	if tsNanos < watermark {
		t.dropped++
		return false
	}
	if tsNanos > t.maxNanos {
		t.maxNanos = tsNanos
		watermark = tsNanos - t.lateNanos
	}

	t.evictLocked(watermark)

	idx := t.paneIndex(tsNanos)
	pane, ok := t.panes[idx]
	if !ok {
		pane = make(map[string]int64)
		t.panes[idx] = pane
		t.insertPaneOrder(idx)
	}
	pane[key]++

	t.totals[key]++
	node, ok := t.nodes[key]
	if !ok {
		node = &entry{key: key, count: t.totals[key]}
		t.nodes[key] = node
		heap.Push(&t.ranking, node)
	} else {
		node.count = t.totals[key]
		heap.Fix(&t.ranking, node.index)
	}
	return true
}

// evictLocked removes every pane fully outside the window. The watermark
// is the reference point: a pane ending at or before
// (watermark - WindowSize) cannot contribute to the live window.
func (t *Tracker) evictLocked(watermark int64) {
	cutoff := watermark - t.windowNanos
	for len(t.paneOrder) > 0 {
		idx := t.paneOrder[0]
		if (idx+1)*t.paneNanos > cutoff {
			return
		}
		pane := t.panes[idx]
		for key, paneCount := range pane {
			remaining := t.totals[key] - paneCount
			if remaining <= 0 {
				delete(t.totals, key)
				heap.Remove(&t.ranking, t.nodes[key].index)
				delete(t.nodes, key)
			} else {
				t.totals[key] = remaining
				node := t.nodes[key]
				node.count = remaining
				heap.Fix(&t.ranking, node.index)
			}
		}
		delete(t.panes, idx)
		t.paneOrder = t.paneOrder[1:]
	}
}

// TopK returns up to k candidates ranked by descending count and then
// ascending key. Ranking uses a read-only best-first heap walk, so no
// caller observes transient heap mutations.
func (t *Tracker) TopK() []Item {
	t.mu.RLock()
	defer t.mu.RUnlock()

	if len(t.ranking) == 0 {
		return nil
	}
	limit := t.k
	if len(t.ranking) < limit {
		limit = len(t.ranking)
	}

	out := make([]Item, 0, limit)
	queue := make([]int, 0, limit+1)
	queue = append(queue, 0)
	for len(out) < limit && len(queue) > 0 {
		pos := queue[0]
		queue = queue[1:]
		node := t.ranking[pos]
		out = append(out, Item{Key: node.key, Count: node.count})

		left := 2*pos + 1
		right := left + 1
		if right < len(t.ranking) {
			queue = enqueue(queue, left, t.ranking)
			queue = enqueue(queue, right, t.ranking)
		} else if left < len(t.ranking) {
			queue = enqueue(queue, left, t.ranking)
		}
	}
	return out
}

func enqueue(queue []int, pos int, h maxHeap) []int {
	for i := range queue {
		if h.Less(pos, queue[i]) {
			queue = append(queue, 0)
			copy(queue[i+1:], queue[i:])
			queue[i] = pos
			return queue
		}
	}
	return append(queue, pos)
}

// Count returns the live-window count for key, or zero if absent.
func (t *Tracker) Count(key string) int64 {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.totals[key]
}

// Len returns the number of active keys in the window.
func (t *Tracker) Len() int {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return len(t.totals)
}

// Snapshot returns internal state for validation and metrics.
func (t *Tracker) Snapshot() Stats {
	t.mu.RLock()
	defer t.mu.RUnlock()
	return Stats{
		PaneCount:   len(t.panes),
		ActiveKeys:  len(t.totals),
		HeapEntries: len(t.ranking),
		Dropped:     t.dropped,
		Watermark:   time.Unix(0, t.maxNanos-t.lateNanos),
		MaxObserved: time.Unix(0, t.maxNanos),
	}
}
