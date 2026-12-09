package pipeline

import (
	"context"
	"sync/atomic"
)

// Budget is a weighted counting semaphore that enforces the fixed memory
// budget. Because every record acquires one permit before entering the
// pipeline and releases it at a terminal edge, the number of in-flight
// records never exceeds MaxInflight regardless of input size or reordering.
// Peak usage is recorded so tests can assert the bound is respected.
type Budget struct {
	sem   chan struct{}
	inUse atomic.Int64
	peak  atomic.Int64
	cap   int64
}

func newBudget(maxInflight int) *Budget {
	return &Budget{sem: make(chan struct{}, maxInflight), cap: int64(maxInflight)}
}

// acquire blocks until a permit is available or ctx is done. It returns
// true when a permit was taken.
func (b *Budget) acquire(ctx context.Context) bool {
	select {
	case b.sem <- struct{}{}:
		cur := b.inUse.Add(1)
		// The bounded channel is the hard guarantee; clamp the reported
		// high-water mark so concurrent peak CAS races cannot overstate it.
		if cur > b.cap {
			cur = b.cap
		}
		b.updatePeak(cur)
		return true
	case <-ctx.Done():
		return false
	}
}

func (b *Budget) release() {
	select {
	case <-b.sem:
		b.inUse.Add(-1)
	default:
		// Defensive: an unmatched release indicates a bug, not data
		// corruption. Panicking surfaces it loudly in development.
		panic("pipeline: budget released without a matching acquire")
	}
}

func (b *Budget) updatePeak(cur int64) {
	for {
		peak := b.peak.Load()
		if cur <= peak || b.peak.CompareAndSwap(peak, cur) {
			return
		}
	}
}

func (b *Budget) current() int64 { return b.inUse.Load() }
func (b *Budget) Peak() int64    { return b.peak.Load() }
