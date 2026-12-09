package pipeline

import (
	"hash/fnv"
	"testing"
	"time"
)

// cpuWork performs a fixed amount of pure-CPU work independent of pipeline
// structure, so the baseline and the pipeline do identical computation.
func cpuWork(env Envelope) (any, error) {
	seed := uint32(env.Batch)*1_000_003 + uint32(env.Seq)*97 + uint32(env.Attempt+1)
	acc := seed
	for i := 0; i < 2000; i++ {
		h := fnv.New32a()
		b := []byte{byte(acc), byte(acc >> 8), byte(acc >> 16), byte(acc >> 24)}
		_, _ = h.Write(b)
		acc ^= h.Sum32()
		acc = acc*1664525 + 1013904223
	}
	return acc, nil
}

// cpuWorkN repeats the unit work n times so a single stage can perform the
// same total computation as an n-stage pipeline, enabling a fair
// throughput comparison for an identical amount of work.
func cpuWorkN(n int) ProcessFunc {
	return func(env Envelope) (any, error) {
		var out any = env.Payload
		for i := 0; i < n; i++ {
			v, err := cpuWork(env)
			if err != nil {
				return nil, err
			}
			out = v
		}
		return out, nil
	}
}

// runSingleStageBaseline runs the same total per-record work as the
// three-stage pipeline, but inside a single stage with a single pool. This
// is the reference throughput for an identical computation budget.
func runSingleStageBaseline(workers, records int) time.Duration {
	cfg := Config{
		Stages:      []Stage{{Name: "single", Process: cpuWorkN(3)}},
		Workers:     workers,
		BufferSize:  64,
		MaxInflight: records,
		MaxAttempts: 1,
	}
	p, err := Start(cfg)
	if err != nil {
		panic(err)
	}
	start := time.Now()
	done := make(chan struct{})
	go func() {
		defer close(done)
		batch := make([]any, records)
		for i := range batch {
			batch[i] = i
		}
		_ = p.SubmitBatch(1, batch)
	}()
	<-done
	res := p.Wait()
	if len(res.Output) != records {
		panic("baseline lost records")
	}
	return time.Since(start)
}

// runThreeStagePipeline splits the same total worker pool across three
// stages, each running the identical cpuWork, and measures throughput.
func runThreeStagePipeline(workersPerStage, records int) time.Duration {
	cfg := Config{
		Stages: []Stage{
			{Name: "a", Process: cpuWork},
			{Name: "b", Process: cpuWork},
			{Name: "c", Process: cpuWork},
		},
		Workers:     workersPerStage,
		BufferSize:  64,
		MaxInflight: 256,
		MaxAttempts: 1,
	}
	p, err := Start(cfg)
	if err != nil {
		panic(err)
	}
	start := time.Now()
	done := make(chan struct{})
	go func() {
		defer close(done)
		batch := make([]any, records)
		for i := range batch {
			batch[i] = i
		}
		_ = p.SubmitBatch(1, batch)
	}()
	<-done
	res := p.Wait()
	if len(res.Output) != records {
		panic("pipeline lost records")
	}
	return time.Since(start)
}

func TestThroughputMeetsEightyPercent(t *testing.T) {
	if testing.Short() {
		t.Skip("throughput test skipped in short mode")
	}
	const records = 6000
	const perStage = 6

	// Warm up to amortize goroutine creation and timer effects.
	runSingleStageBaseline(perStage, records)
	runThreeStagePipeline(perStage, records)

	// Take the best of several runs to reduce scheduling noise.
	bestBaseline := measure(func() { runSingleStageBaseline(perStage, records) }, 3)
	bestPipeline := measure(func() { runThreeStagePipeline(perStage, records) }, 3)

	baseRate := float64(records) / bestBaseline.Seconds()
	pipeRate := float64(records) / bestPipeline.Seconds()
	ratio := pipeRate / baseRate

	t.Logf("baseline=%v (%.0f rec/s) pipeline=%v (%.0f rec/s) ratio=%.3f",
		bestBaseline.Round(time.Microsecond), baseRate,
		bestPipeline.Round(time.Microsecond), pipeRate, ratio)

	if ratio < 0.80 {
		t.Fatalf("pipeline throughput %.1f%% of single-stage baseline, want >= 80%%", ratio*100)
	}
}

func measure(fn func(), runs int) time.Duration {
	best := time.Duration(1<<63 - 1)
	for i := 0; i < runs; i++ {
		d := timed(fn)
		if d < best {
			best = d
		}
	}
	return best
}

func timed(fn func()) time.Duration {
	start := time.Now()
	fn()
	return time.Since(start)
}

func BenchmarkSingleStage(b *testing.B) {
	for n := 0; n < b.N; n++ {
		runSingleStageBaseline(6, 2000)
	}
}

func BenchmarkThreeStage(b *testing.B) {
	for n := 0; n < b.N; n++ {
		runThreeStagePipeline(6, 2000)
	}
}
