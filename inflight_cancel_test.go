package pipeline

import (
	"sync/atomic"
	"testing"
	"time"
)

// gateStage parks every record of a chosen batch inside the stage until
// release is closed, guaranteeing the whole batch is in flight when the
// cancel fires. Other batches pass straight through.
func gateStage(index int, target BatchID, entered chan struct{}, release <-chan struct{}) Stage {
	var parked atomic.Int32
	return Stage{
		Name: "gate",
		Process: func(env Envelope) (any, error) {
			if env.Batch == target {
				if parked.Add(1) == 1 {
					close(entered)
				}
				<-release
			}
			return stageTag(index, env.Payload), nil
		},
	}
}

func stageTag(index int, in any) string {
	return itoa(index) + "|" + toString(in)
}

func toString(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return itoa(int(v.(int)))
}

func TestCancelInFlightBatchDrainsAsMarkers(t *testing.T) {
	entered := make(chan struct{})
	release := make(chan struct{})

	cfg := testConfig(
		tagStage(1),
		gateStage(2, 3, entered, release),
		tagStage(3),
	)
	cfg.Workers = 2

	p, err := Start(cfg)
	if err != nil {
		t.Fatal(err)
	}

	const size = 8
	for b := BatchID(0); b < 5; b++ {
		if err := p.SubmitBatch(b, payloadsFor(b, size)); err != nil {
			t.Fatal(err)
		}
	}

	// Wait until batch 3 is blocked inside stage 2, then cancel it and only
	// then unblock the worker.
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("gate stage never parked batch 3")
	}
	// Let every stage-2 worker park its batch-3 record before canceling.
	time.Sleep(10 * time.Millisecond)
	p.Cancel(3)
	close(release)

	res := p.Wait()

	if len(res.Outstanding) != 0 {
		t.Fatalf("dangling batches: %v", res.Outstanding)
	}
	if p.budget.current() != 0 {
		t.Fatalf("permit leak: %d in flight", p.budget.current())
	}
	if res.States[3] != StateCanceled {
		t.Fatalf("in-flight batch state = %d, want canceled", res.States[3])
	}
	for b := BatchID(0); b < 5; b++ {
		if b == 3 {
			continue
		}
		if res.States[b] != StateCommitted || res.Committed[b] != size {
			t.Fatalf("batch %d not fully committed: state=%d count=%d",
				b, res.States[b], res.Committed[b])
		}
	}
	for _, env := range res.Output {
		if env.Batch == 3 {
			t.Fatalf("canceled in-flight batch emitted output seq %d", env.Seq)
		}
	}
	if len(res.Output) != 4*size {
		t.Fatalf("output count = %d, want %d", len(res.Output), 4*size)
	}
}
