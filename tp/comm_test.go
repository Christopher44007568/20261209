package tp

import "testing"

func defaultTestShape(t *testing.T) (BenchmarkConfig, *Partition, Shape) {
	t.Helper()
	cfg := DefaultBenchmarkConfig()
	partition, err := cfg.Partition()
	if err != nil {
		t.Fatal(err)
	}
	shape := Shape{Batch: cfg.Batch, Input: cfg.Input, Output: cfg.Output}
	return cfg, partition, shape
}

func TestCommunicationReductionMeetsFiftyPercent(t *testing.T) {
	cfg, partition, shape := defaultTestShape(t)
	optimized, err := OptimizedCommProfile(cfg.Link, shape, partition)
	if err != nil {
		t.Fatal(err)
	}
	naive, err := NaiveCommProfile(cfg.Link, shape, partition)
	if err != nil {
		t.Fatal(err)
	}
	reduction := CommReduction(optimized, naive)
	t.Logf("naive=%.3fms optimized=%.3fms reduction=%.2f%%", naive.TimeMS, optimized.TimeMS, 100*reduction)
	if reduction < 0.5 {
		t.Fatalf("communication reduction %.2f%% is below 50%%", 100*reduction)
	}
	if optimized.ModelTime >= naive.ModelTime {
		t.Fatal("optimized communication is not faster than naive baseline")
	}
	if optimized.Bytes >= naive.Bytes {
		t.Fatalf("optimized bytes %d should be lower than naive bytes %d", optimized.Bytes, naive.Bytes)
	}
}

func TestCommunicationProfileIsDeterministic(t *testing.T) {
	cfg, partition, shape := defaultTestShape(t)
	first, err := OptimizedCommProfile(cfg.Link, shape, partition)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 10; i++ {
		next, err := OptimizedCommProfile(cfg.Link, shape, partition)
		if err != nil {
			t.Fatal(err)
		}
		if next.ModelTime != first.ModelTime || next.Bytes != first.Bytes || len(next.Phases) != len(first.Phases) {
			t.Fatalf("communication profile changed on repeat %d", i)
		}
	}
}

func TestRingAllReduceUsesFourRanks(t *testing.T) {
	cfg, partition, shape := defaultTestShape(t)
	report, err := OptimizedBackwardCommProfile(cfg.Link, shape, partition)
	if err != nil {
		t.Fatal(err)
	}
	var ring *CommPhase
	for i := range report.Phases {
		if report.Phases[i].Name == "allreduce_input_grad" {
			ring = &report.Phases[i]
		}
	}
	if ring == nil {
		t.Fatal("missing ring all-reduce phase")
	}
	if ring.Rounds != 2*(RankCount-1) {
		t.Fatalf("ring rounds = %d, want %d", ring.Rounds, 2*(RankCount-1))
	}
}
