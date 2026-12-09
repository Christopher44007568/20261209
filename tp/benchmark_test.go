package tp

import "testing"

func TestBenchmarkGatePasses(t *testing.T) {
	cfg := DefaultBenchmarkConfig()
	cfg.Iters = 1
	cfg.SimulateCommDelay = false
	report, err := RunBenchmark(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("pass=%v comm_reduction=%.2f%% memory_ratio=%.3f max_roundoff=%.3e compute=%.1fms",
		report.Pass, 100*report.CommReduction, report.Memory.Ratio,
		report.Correctness.MaxNaiveInputDiff, report.ComputeWallMS)
	if !report.Pass {
		for _, failure := range report.Failures {
			t.Error(failure)
		}
		t.Fatal("benchmark acceptance gate failed")
	}
}

func BenchmarkParallelLinearForwardBackward(b *testing.B) {
	cfg := DefaultBenchmarkConfig()
	cfg.Iters = 1
	cfg.SimulateCommDelay = false
	partition, err := cfg.Partition()
	if err != nil {
		b.Fatal(err)
	}
	x, dy, weight, bias := randomBenchmarkInputs(cfg, partition)
	link := cfg.Link
	layer, err := NewParallelLinear(cfg.Input, cfg.Output, partition, link, weight, bias)
	if err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, _, _, err := layer.ForwardBackward(x, dy); err != nil {
			b.Fatal(err)
		}
	}
}
