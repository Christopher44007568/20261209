package tp

import (
	"fmt"
	"runtime"
)

const MemoryBudgetFactor = 1.5

type MemoryReport struct {
	SingleProcessBytes int64   `json:"single_process_bytes"`
	RankPeakBytes      []int64 `json:"rank_peak_bytes"`
	MaxRankPeakBytes   int64   `json:"max_rank_peak_bytes"`
	CoordinatorRank    int     `json:"coordinator_rank"`
	Ratio              float64 `json:"ratio"`
	BudgetFactor       float64 `json:"budget_factor"`
	WithinBudget       bool    `json:"within_budget"`
	RuntimeHeapBytes   int64   `json:"runtime_heap_bytes,omitempty"`
}

func floatBytes(count int) int64 {
	return int64(count) * 8
}

// EstimateMemory calculates the deterministic live-tensor working set for the
// single-process reference and each four-way rank. The coordinator rank also
// owns the packed aggregation buffers required to return complete results.
func EstimateMemory(shape Shape, partition *Partition) (*MemoryReport, error) {
	if err := shape.Validate(); err != nil {
		return nil, err
	}
	if partition == nil || len(partition.Sizes) != RankCount || partition.Total != shape.Output {
		return nil, fmt.Errorf("tp: partition does not match output width %d", shape.Output)
	}

	singleFloats := 2*shape.Batch*shape.Input +
		2*shape.Input*shape.Output +
		2*shape.Batch*shape.Output +
		2*shape.Output
	singleBytes := floatBytes(singleFloats)

	rankBytes := make([]int64, RankCount)
	for rank, width := range partition.Sizes {
		floats := 3 * shape.Batch * shape.Input
		floats += 2 * shape.Input * width
		floats += 2 * shape.Batch * width
		floats += 2 * width
		chunk := (shape.Batch*shape.Input + RankCount - 1) / RankCount
		floats += 2 * chunk
		rankBytes[rank] = floatBytes(floats)
	}

	coordinator := 0
	coordinatorExtraFloats := 3*shape.Batch*shape.Output + shape.Output
	rankBytes[coordinator] += floatBytes(coordinatorExtraFloats)

	maxRank := rankBytes[0]
	for _, bytes := range rankBytes[1:] {
		if bytes > maxRank {
			maxRank = bytes
		}
	}
	ratio := float64(maxRank) / float64(singleBytes)

	var memStats runtime.MemStats
	runtime.ReadMemStats(&memStats)
	return &MemoryReport{
		SingleProcessBytes: singleBytes,
		RankPeakBytes:      rankBytes,
		MaxRankPeakBytes:   maxRank,
		CoordinatorRank:    coordinator,
		Ratio:              ratio,
		BudgetFactor:       MemoryBudgetFactor,
		WithinBudget:       ratio <= MemoryBudgetFactor,
		RuntimeHeapBytes:   int64(memStats.HeapAlloc),
	}, nil
}

func FormatMiB(bytes int64) string {
	return fmt.Sprintf("%.2f MiB", float64(bytes)/1024/1024)
}
