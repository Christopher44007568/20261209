package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/Christopher44007568/20261209/tp"
)

func parseSizes(raw string) ([]int, error) {
	parts := strings.Split(raw, ",")
	sizes := make([]int, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("empty shard size in %q", raw)
		}
		size, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("invalid shard size %q: %w", part, err)
		}
		sizes = append(sizes, size)
	}
	return sizes, nil
}

func writeJSON(path string, report *tp.BenchmarkReport) error {
	if path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o644)
}

func printHuman(report *tp.BenchmarkReport) {
	fmt.Println("UID 5-0008 / four-way uneven tensor-parallel linear benchmark")
	fmt.Printf("shape: batch=%d input=%d output=%d iters=%d\n",
		report.Shape.Batch, report.Shape.Input, report.Shape.Output, report.Config.Iters)
	fmt.Printf("uneven shard sizes: %v (offsets %v)\n", report.Partition.Sizes, report.Partition.Offsets)
	correctness := report.Correctness
	fmt.Printf("correctness: exact_forward=%v exact_weight_grad=%v exact_bias_grad=%v exact_input_grad=%v\n",
		correctness.ExactForward, correctness.ExactWeightGrad, correctness.ExactBiasGrad, correctness.ExactInputGrad)
	fmt.Printf("numeric check: max_naive_input_grad_diff=%.3e tolerance=%.0e roundoff_ok=%v\n",
		correctness.MaxNaiveInputDiff, report.Config.RoundoffTolerance, correctness.RoundoffOK)
	fmt.Printf("communication: naive=%.3f ms optimized=%.3f ms reduction=%.2f%% gate>=50%%=%v\n",
		report.NaiveComm.TimeMS, report.OptimizedComm.TimeMS, 100*report.CommReduction, report.CommGatePass)
	fmt.Printf("communication bytes: naive=%s optimized=%s; optimized phases:\n",
		tp.FormatMiB(report.NaiveComm.Bytes), tp.FormatMiB(report.OptimizedComm.Bytes))
	for _, phase := range report.OptimizedComm.Phases {
		fmt.Printf("  - %-28s %-28s %10s  %8.3f ms\n",
			phase.Name, phase.Strategy, tp.FormatMiB(phase.Bytes), phase.ModelTimeMS)
	}
	memory := report.Memory
	fmt.Printf("memory: single=%s max_rank=%s ratio=%.3fx budget<=1.5=%v\n",
		tp.FormatMiB(memory.SingleProcessBytes), tp.FormatMiB(memory.MaxRankPeakBytes),
		memory.Ratio, memory.WithinBudget)
	fmt.Printf("compute wall: %.3f ms for %d forward/backward iteration(s)\n",
		report.ComputeWallMS, report.Config.Iters)
	if report.SimulatedCommMS > 0 {
		fmt.Printf("measured simulated wall time: naive=%.3f ms optimized=%.3f ms reduction=%.2f%%\n",
			report.NaiveComm.MeasuredTimeMS, report.OptimizedComm.MeasuredTimeMS, 100*report.MeasuredCommReduction)
	}
	if report.Pass {
		fmt.Println("RESULT: PASS")
		return
	}
	fmt.Println("RESULT: FAIL")
	for _, failure := range report.Failures {
		fmt.Printf("  FAIL: %s\n", failure)
	}
}

func main() {
	cfg := tp.DefaultBenchmarkConfig()
	batch := flag.Int("batch", cfg.Batch, "batch size")
	input := flag.Int("in", cfg.Input, "input feature width")
	output := flag.Int("out", cfg.Output, "output feature width")
	iters := flag.Int("iters", cfg.Iters, "number of timed forward/backward iterations")
	sizesRaw := flag.String("sizes", "", "comma-separated four uneven output shard sizes")
	seed := flag.Int64("seed", cfg.Seed, "deterministic random seed")
	tolerance := flag.Float64("tolerance", cfg.RoundoffTolerance, "allowed conventional roundoff")
	jsonPath := flag.String("json-out", "artifacts/tp-benchmark.json", "write JSON benchmark report; empty disables")
	jsonStdout := flag.Bool("json", false, "print JSON report to stdout")
	noDelay := flag.Bool("no-delay", false, "do not sleep for modeled communication time")
	flag.Parse()

	cfg.Batch = *batch
	cfg.Input = *input
	cfg.Output = *output
	cfg.Iters = *iters
	cfg.Seed = *seed
	cfg.RoundoffTolerance = *tolerance
	cfg.SimulateCommDelay = !*noDelay
	if strings.TrimSpace(*sizesRaw) != "" {
		sizes, err := parseSizes(*sizesRaw)
		if err != nil {
			fmt.Fprintln(os.Stderr, "invalid -sizes:", err)
			os.Exit(2)
		}
		cfg.Sizes = sizes
	} else if cfg.Output != 4096 {
		cfg.Sizes = nil
	}

	report, err := tp.RunBenchmark(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, "benchmark failed:", err)
		os.Exit(2)
	}
	if *jsonStdout {
		data, err := json.MarshalIndent(report, "", "  ")
		if err != nil {
			fmt.Fprintln(os.Stderr, "JSON encoding failed:", err)
			os.Exit(2)
		}
		fmt.Println(string(data))
	} else {
		printHuman(report)
	}
	if err := writeJSON(*jsonPath, report); err != nil {
		fmt.Fprintln(os.Stderr, "writing JSON report failed:", err)
		os.Exit(2)
	}
	if !report.Pass {
		os.Exit(1)
	}
}
