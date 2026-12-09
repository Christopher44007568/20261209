package tp

import (
	"fmt"
	"sort"
)

// RankCount is the fixed four-route topology required by this module.
const RankCount = 4

// Segment describes one contiguous output-column shard owned by a rank.
type Segment struct {
	Rank   int
	Offset int
	Size   int
}

// Partition is a contiguous, possibly uneven partition of the output dimension.
type Partition struct {
	Sizes   []int
	Offsets []int
	Total   int
}

func NewFourWayPartition(sizes []int) (*Partition, error) {
	if len(sizes) != RankCount {
		return nil, fmt.Errorf("tp: expected %d rank shards, got %d", RankCount, len(sizes))
	}
	p := &Partition{Sizes: append([]int(nil), sizes...), Offsets: make([]int, RankCount)}
	for rank, size := range p.Sizes {
		if size <= 0 {
			return nil, fmt.Errorf("tp: rank %d shard size must be positive, got %d", rank, size)
		}
		p.Offsets[rank] = p.Total
		p.Total += size
	}
	return p, nil
}

// CanonicalWeights are the relative uneven widths used by the benchmark.
// At Out=4096 they produce [900, 1100, 800, 1296].
var CanonicalWeights = []int{900, 1100, 800, 1296}

func DefaultFourWaySizes(total int) ([]int, error) {
	if total < RankCount {
		return nil, fmt.Errorf("tp: output width %d is smaller than %d ranks", total, RankCount)
	}
	sizes := make([]int, RankCount)
	for i := range sizes {
		sizes[i] = 1
	}
	remaining := total - RankCount
	weightSum := 0
	for _, weight := range CanonicalWeights {
		weightSum += weight
	}

	type fraction struct {
		rank      int
		remainder float64
	}
	fractions := make([]fraction, RankCount)
	allocated := 0
	for rank, weight := range CanonicalWeights {
		exact := float64(remaining) * float64(weight) / float64(weightSum)
		base := int(exact)
		sizes[rank] += base
		allocated += base
		fractions[rank] = fraction{rank: rank, remainder: exact - float64(base)}
	}
	sort.Slice(fractions, func(i, j int) bool {
		if fractions[i].remainder == fractions[j].remainder {
			return fractions[i].rank < fractions[j].rank
		}
		return fractions[i].remainder > fractions[j].remainder
	})
	for extra := 0; extra < remaining-allocated; extra++ {
		sizes[fractions[extra%RankCount].rank]++
	}
	return sizes, nil
}

func NewDefaultFourWayPartition(total int) (*Partition, error) {
	sizes, err := DefaultFourWaySizes(total)
	if err != nil {
		return nil, err
	}
	return NewFourWayPartition(sizes)
}

func (p *Partition) Segment(rank int) Segment {
	return Segment{Rank: rank, Offset: p.Offsets[rank], Size: p.Sizes[rank]}
}

func (p *Partition) MaxSize() int {
	maxSize := 0
	for _, size := range p.Sizes {
		if size > maxSize {
			maxSize = size
		}
	}
	return maxSize
}

func (p *Partition) MinSize() int {
	minSize := p.Sizes[0]
	for _, size := range p.Sizes[1:] {
		if size < minSize {
			minSize = size
		}
	}
	return minSize
}

func (p *Partition) Uneven() bool {
	for _, size := range p.Sizes[1:] {
		if size != p.Sizes[0] {
			return true
		}
	}
	return false
}
