package pipeline

import (
	"errors"
	"sync/atomic"
	"testing"
)

func TestTransientRetryRecoversAndKeepsFraming(t *testing.T) {
	var calls atomic.Uint32
	cfg := testConfig(
		flakyStage(1, 1, 3, &calls),
		tagStage(2),
	)

	p, err := Start(cfg)
	if err != nil {
		t.Fatalf("start: %v", err)
	}
	const size = 10
	if err := p.SubmitBatch(0, payloadsFor(0, 5)); err != nil {
		t.Fatal(err)
	}
	if err := p.SubmitBatch(1, payloadsFor(1, size)); err != nil {
		t.Fatal(err)
	}
	res := p.Wait()

	if calls.Load() < 3 {
		t.Fatalf("expected at least 3 retried calls, got %d", calls.Load())
	}
	if len(res.Outstanding) != 0 || p.budget.current() != 0 {
		t.Fatalf("dangling work: outstanding=%v permits=%d",
			res.Outstanding, p.budget.current())
	}
	for _, env := range res.Output {
		s, _ := env.Payload.(string)
		want := "s2|s1|b" + itoa(int(env.Batch)) + "-r" + itoa(int(env.Seq))
		if s != want {
			t.Fatalf("framing mismatch after recovery: %q want %q", s, want)
		}
	}
	if res.Committed[1] != size || res.Committed[0] != 5 {
		t.Fatalf("unexpected commit counts: %v", res.Committed)
	}
}

func TestPanicIsRecoveredAndRetried(t *testing.T) {
	var panics atomic.Uint32
	cfg := testConfig(
		panicStage(1, 0, &panics),
		tagStage(2),
	)

	p, err := Start(cfg)
	if err != nil {
		t.Fatalf("start: %v", err)
	}
	if err := p.SubmitBatch(0, payloadsFor(0, 8)); err != nil {
		t.Fatal(err)
	}
	res := p.Wait()

	if panics.Load() < 1 {
		t.Fatalf("expected at least one recovered panic, got %d", panics.Load())
	}
	if res.States[0] != StateCommitted || len(res.Output) != 8 {
		t.Fatalf("batch did not recover: state=%d outputs=%d",
			res.States[0], len(res.Output))
	}
	if p.budget.current() != 0 {
		t.Fatalf("leaked permits after panic recovery: %d", p.budget.current())
	}
}

var errPermanent = errors.New("permanent")

func TestRetryExhaustionFailsBatchAndReleasesPermits(t *testing.T) {
	var calls atomic.Uint32
	alwaysFail := Stage{
		Name: "doomed",
		Process: func(env Envelope) (any, error) {
			calls.Add(1)
			return nil, errPermanent
		},
		Retry: func(err error) bool { return true },
	}
	cfg := testConfig(alwaysFail, tagStage(2))
	cfg.MaxAttempts = 3
	cfg.RetryBackoff = 0

	p, err := Start(cfg)
	if err != nil {
		t.Fatalf("start: %v", err)
	}
	if err := p.SubmitBatch(0, payloadsFor(0, 4)); err != nil {
		t.Fatal(err)
	}
	if err := p.SubmitBatch(1, payloadsFor(1, 6)); err != nil {
		t.Fatal(err)
	}
	res := p.Wait()

	if len(res.Outstanding) != 0 {
		t.Fatalf("dangling batches: %v", res.Outstanding)
	}
	if res.States[0] != StateFailed || res.States[1] != StateFailed {
		t.Fatalf("expected both batches failed, got %v", res.States)
	}
	if len(res.Output) != 0 {
		t.Fatalf("failed batches produced %d outputs", len(res.Output))
	}
	if p.budget.current() != 0 {
		t.Fatalf("leaked permits: %d", p.budget.current())
	}
	// Each of the 10 records must have exhausted exactly MaxAttempts.
	if calls.Load() != 10*3 {
		t.Fatalf("attempts = %d, want %d", calls.Load(), 10*3)
	}
}

func TestPermanentErrorSkipsRetry(t *testing.T) {
	var calls atomic.Uint32
	stage := Stage{
		Name: "perm",
		Process: func(env Envelope) (any, error) {
			calls.Add(1)
			return nil, errPermanent
		},
		Retry: func(err error) bool { return false },
	}
	cfg := testConfig(stage)
	p, err := Start(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.SubmitBatch(0, payloadsFor(0, 3)); err != nil {
		t.Fatal(err)
	}
	res := p.Wait()

	if calls.Load() != 3 {
		t.Fatalf("expected one attempt per record, got %d", calls.Load())
	}
	if res.States[0] != StateFailed || p.budget.current() != 0 {
		t.Fatalf("bad terminal state or permit leak")
	}
}
