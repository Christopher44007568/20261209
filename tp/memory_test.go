package tp

import "testing"

func TestPeakMemoryWithinBudget(t *testing.T) {
	cfg := DefaultBenchmarkConfig()
	partition, err := cfg.Partition()
	if err != nil {
		t.Fatal(err)
	}
	shape := Shape{Batch: cfg.Batch, Input: cfg.Input, Output: cfg.Output}
	report, err := EstimateMemory(shape, partition)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("single=%s max_rank=%s ratio=%.3f", FormatMiB(report.SingleProcessBytes), FormatMiB(report.MaxRankPeakBytes), report.Ratio)
	if report.Ratio > MemoryBudgetFactor {
		t.Fatalf("peak memory ratio %.3f exceeds %.1f", report.Ratio, MemoryBudgetFactor)
	}
	if !report.WithinBudget {
		t.Fatal("memory report does not mark budget satisfied")
	}
	if len(report.RankPeakBytes) != RankCount {
		t.Fatalf("expected %d rank memory entries, got %d", RankCount, len(report.RankPeakBytes))
	}
}

func TestMemoryBudgetAcrossUnevenShapes(t *testing.T) {
	cases := []struct {
		name  string
		shape Shape
		sizes []int
	}{
		{name: "small", shape: Shape{Batch: 32, Input: 64, Output: 512}, sizes: []int{120, 140, 100, 152}},
		{name: "medium", shape: Shape{Batch: 64, Input: 256, Output: 2048}, sizes: []int{450, 550, 400, 648}},
		{name: "skewed", shape: Shape{Batch: 16, Input: 32, Output: 100}, sizes: []int{10, 20, 30, 40}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			partition, err := NewFourWayPartition(tc.sizes)
			if err != nil {
				t.Fatal(err)
			}
			report, err := EstimateMemory(tc.shape, partition)
			if err != nil {
				t.Fatal(err)
			}
			if report.Ratio > MemoryBudgetFactor {
				t.Fatalf("memory ratio %.3f exceeds budget", report.Ratio)
			}
		})
	}
}
