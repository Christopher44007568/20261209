package pipeline

import (
	"runtime"
	"runtime/debug"
	"testing"
	"time"
)

func TestMemoryBudgetIsNeverExceeded(t *testing.T) {
	const budget = 12
	cfg := testConfig(
		slowTagStage(1, 2*time.Millisecond, time.Millisecond),
		slowTagStage(2, 2*time.Millisecond, time.Millisecond),
		tagStage(3),
	)
	cfg.Workers = 6
	cfg.BufferSize = 4
	cfg.MaxInflight = budget

	p, err := Start(cfg)
	if err != nil {
		t.Fatal(err)
	}

	// Submit far more records than the budget from a single goroutine:
	// backpressure must block the producer rather than exceed the bound.
	const batches, size = 20, 50 // 1000 records
	for b := BatchID(0); b < batches; b++ {
		if err := p.SubmitBatch(b, payloadsFor(b, size)); err != nil {
			t.Fatalf("submit %d: %v", b, err)
		}
	}
	res := p.Wait()

	if res.PeakInflight > budget {
		t.Fatalf("peak in-flight %d exceeded budget %d", res.PeakInflight, budget)
	}
	if res.PeakInflight == 0 {
		t.Fatalf("peak tracking not exercised")
	}
	if p.budget.current() != 0 {
		t.Fatalf("permits not returned: %d", p.budget.current())
	}
	if len(res.Outstanding) != 0 {
		t.Fatalf("dangling batches: %v", res.Outstanding)
	}
	if len(res.Output) != batches*size {
		t.Fatalf("lost records: got %d want %d", len(res.Output), batches*size)
	}
}

func TestNoGoroutineLeak(t *testing.T) {
	// Snapshot with the pipeline idle, then compare after a full lifecycle
	// including a global cancel, which exercises every shutdown path.
	debug.SetMaxThreads(10000)
	runtime.GC()

	baseline := runtime.NumGoroutine()

	for iter := 0; iter < 5; iter++ {
		cfg := testConfig(
			slowTagStage(1, time.Millisecond, time.Millisecond),
			tagStage(2),
		)
		cfg.MaxInflight = 8
		p, err := Start(cfg)
		if err != nil {
			t.Fatal(err)
		}
		submitDone := make(chan struct{})
		go func(i int) {
			defer close(submitDone)
			for b := BatchID(0); b < 10; b++ {
				if p.SubmitBatch(b, payloadsFor(b, 5)) != nil {
					return
				}
			}
		}(iter)

		time.Sleep(2 * time.Millisecond)
		if iter%2 == 0 {
			p.Cancel()
		}
		<-submitDone
		res := p.Wait()
		if len(res.Outstanding) != 0 {
			t.Fatalf("iter %d dangling: %v", iter, res.Outstanding)
		}
		if p.budget.current() != 0 {
			t.Fatalf("iter %d permit leak: %d", iter, p.budget.current())
		}
	}

	// Give the runtime a moment to reap finished goroutines.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
		if runtime.NumGoroutine() <= baseline+2 {
			return
		}
	}
	t.Fatalf("goroutine leak: baseline=%d now=%d", baseline, runtime.NumGoroutine())
}
