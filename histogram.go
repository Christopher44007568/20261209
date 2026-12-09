package histogramagg

import (
	"errors"
	"math"
)

var (
	ErrInvalidLayout  = errors.New("histogramagg: bucket count must be positive and width must be > 0")
	ErrLayoutMismatch = errors.New("histogramagg: merge requires identical layout (offset, width, bucket count)")
	ErrCountOverflow  = errors.New("histogramagg: bucket count overflow")
	ErrNaN            = errors.New("histogramagg: NaN cannot be assigned to a bucket")
)

// Histogram is a fixed-bucket streaming histogram.
//
// Buckets use half-open intervals [offset+i*width, offset+(i+1)*width).
// Values below the first bucket accumulate in an underflow bucket and
// values at or above the last boundary accumulate in an overflow bucket.
// Counts are exact integers, so merging never introduces rounding error.
// The number of buckets is fixed at construction time regardless of how
// many values are observed, which keeps the on-bucket state bounded.
type Histogram struct {
	offset float64
	width  float64
	// counts layout: [underflow, inner 0..n-1, overflow].
	counts []uint64

	useInt  bool
	iOffset int64
	iWidth  int64
}

// New creates a float-valued histogram with n inner buckets.
func New(offset, width float64, n int) (*Histogram, error) {
	if n <= 0 || math.IsNaN(width) || width <= 0 || math.IsNaN(offset) || math.IsInf(offset, 0) {
		return nil, ErrInvalidLayout
	}
	return &Histogram{
		offset: offset,
		width:  width,
		counts: make([]uint64, n+2),
	}, nil
}

// NewInt creates an integer-valued histogram with exact boundary semantics.
func NewInt(offset, width int64, n int) (*Histogram, error) {
	if n <= 0 || width <= 0 {
		return nil, ErrInvalidLayout
	}
	return &Histogram{
		width:  float64(width),
		offset: float64(offset),
		counts: make([]uint64, n+2),
		useInt: true, iOffset: offset, iWidth: width,
	}, nil
}

// BucketCount returns the fixed number of inner buckets.
func (h *Histogram) BucketCount() int { return len(h.counts) - 2 }

// CountAt returns the exact count of inner bucket i (0-based).
func (h *Histogram) CountAt(i int) uint64 { return h.counts[i+1] }

// Underflow returns the count of values below the first bucket boundary.
func (h *Histogram) Underflow() uint64 { return h.counts[0] }

// Overflow returns the count of values at or above the last boundary.
func (h *Histogram) Overflow() uint64 { return h.counts[len(h.counts)-1] }

// Total returns the exact number of observations stored so far.
func (h *Histogram) Total() uint64 {
	var total uint64
	for _, c := range h.counts {
		total += c
	}
	return total
}

// ObserveInt records an integer value using exact floor division.
// Floor division keeps negative values mapped to the correct bucket:
// e.g. width 10: -1 -> bucket -1, not bucket 0.
func (h *Histogram) ObserveInt(v int64) {
	if !h.useInt {
		h.Observe(float64(v))
		return
	}
	idx := h.intIndex(v)
	h.counts[idx]++
}

func (h *Histogram) intIndex(v int64) int {
	n := h.BucketCount()
	rel := v - h.iOffset
	q := floorDiv(rel, h.iWidth)
	if q < 0 {
		return 0
	}
	if q >= int64(n) {
		return n + 1
	}
	return int(q) + 1
}

func floorDiv(a, b int64) int64 {
	q := a / b
	if (a%b) != 0 && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

// Observe records a floating-point value. Exact boundary points land in the
// bucket starting at the boundary because buckets are half-open.
func (h *Histogram) Observe(v float64) error {
	if math.IsNaN(v) {
		return ErrNaN
	}
	idx := h.floatIndex(v)
	h.counts[idx]++
	return nil
}

func (h *Histogram) floatIndex(v float64) int {
	n := h.BucketCount()
	if math.IsInf(v, -1) {
		return 0
	}
	if math.IsInf(v, 1) {
		return n + 1
	}
	q := int(math.Floor((v - h.offset) / h.width))
	if q < 0 {
		return 0
	}
	if q >= n {
		return n + 1
	}
	return q + 1
}

// Merge folds another histogram into h. It is commutative and associative:
// merging streams in any order yields identical per-bucket counts. Only
// exact integer addition is used, so the combined error is zero.
func (h *Histogram) Merge(other *Histogram) error {
	if other == nil {
		return ErrLayoutMismatch
	}
	if h.useInt != other.useInt || h.iOffset != other.iOffset ||
		h.iWidth != other.iWidth || len(h.counts) != len(other.counts) ||
		h.offset != other.offset || h.width != other.width {
		return ErrLayoutMismatch
	}
	for i, c := range other.counts {
		if c > math.MaxUint64-h.counts[i] {
			return ErrCountOverflow
		}
		h.counts[i] += c
	}
	return nil
}

// Snapshot returns a defensive copy of the full bucket state.
func (h *Histogram) Snapshot() []uint64 {
	out := make([]uint64, len(h.counts))
	copy(out, h.counts)
	return out
}
