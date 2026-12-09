package pipeline

import (
	"testing"
	"time"
)

func TestSelectiveCancelDrainsCleanly(t *testing.T) {
	cfg := testConfig(
		slowTagStage(1, 5*time.Millisecond, time.Millisecond),
		tagStage(2),
	)
	cfg.Workers = 4

	p, err := Start(cfg)
	if err != nil {
		t.Fatalf("start: %v", err)
	}

	const batches, size = 6, 25
	for b := BatchID(0); b < batches-1; b++ {
		if err := p.SubmitBatch(b, payloadsFor(b, size)); err != nil {
			t.Fatalf("submit %d: %v", b, err)
		}
	}

	// Cancel batch 5 before admitting it: pre-cancel must make every record
	// drain as a marker with no output, while already-running batches commit.
	p.ledger.register(5, size)
	p.Cancel(5)
	if err := p.SubmitBatch(5, payloadsFor(5, size)); err != nil {
		t.Fatalf("submit canceled batch: %v", err)
	}
	res := p.Wait()

	if len(res.Outstanding) != 0 {
		t.Fatalf("dangling batches after cancel: %v", res.Outstanding)
	}
	if got := p.budget.current(); got != 0 {
		t.Fatalf("in-flight permits after Wait = %d, want 0", got)
	}

	for b := BatchID(0); b < batches; b++ {
		if b == 5 {
			if res.States[b] != StateCanceled {
				t.Fatalf("batch %d state = %d, want canceled", b, res.States[b])
			}
			if _, ok := res.Committed[b]; ok {
				t.Fatalf("canceled batch %d was committed", b)
			}
		} else {
			if res.States[b] != StateCommitted {
				t.Fatalf("batch %d state = %d, want committed", b, res.States[b])
			}
			if res.Committed[b] != size {
				t.Fatalf("batch %d committed %d, want %d", b, res.Committed[b], size)
			}
		}
	}

	// Output must contain only surviving batches, still correctly bound.
	if len(res.Output) != (batches-1)*size {
		t.Fatalf("output count = %d, want %d", len(res.Output), (batches-1)*size)
	}
	for _, env := range res.Output {
		if env.Batch == 5 {
			t.Fatalf("canceled batch %d produced output seq %d", env.Batch, env.Seq)
		}
	}
}

func TestGlobalCancelReleasesEverything(t *testing.T) {
	cfg := testConfig(
		slowTagStage(1, 10*time.Millisecond, time.Millisecond),
		tagStage(2),
	)
	cfg.MaxInflight = 16

	p, err := Start(cfg)
	if err != nil {
		t.Fatalf("start: %v", err)
	}

	// Feed from a goroutine because the small budget plus a global cancel
	// must unblock a producer parked on acquire/ingress.
	submitDone := make(chan struct{})
	go func() {
		defer close(submitDone)
		for b := BatchID(0); b < 20; b++ {
			if err := p.SubmitBatch(b, payloadsFor(b, 10)); err != nil {
				return
			}
		}
	}()

	time.Sleep(15 * time.Millisecond)
	p.Cancel()
	<-submitDone
	res := p.Wait()

	if len(res.Outstanding) != 0 {
		t.Fatalf("dangling batches: %v", res.Outstanding)
	}
	if got := p.budget.current(); got != 0 {
		t.Fatalf("leaked permits = %d, want 0", got)
	}
	// Every batch must have reached a terminal state; none stay active.
	for id, st := range res.States {
		if st == StateActive {
			t.Fatalf("batch %d still active after global cancel", id)
		}
	}
	if res.Admitted < int64(len(res.Output)) {
		t.Fatalf("admitted %d < output %d", res.Admitted, len(res.Output))
	}
}
