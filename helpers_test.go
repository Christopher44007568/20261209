package pipeline

import (
	"fmt"
	"sync/atomic"
	"time"
)

// tagStage prepends its stage index to a string payload, producing a chain
// like "s1|s2|s3|data" so tests can assert every stage ran in order even
// when batches overtake each other.
func tagStage(index int) Stage {
	return Stage{
		Name: fmt.Sprintf("tag-%d", index),
		Process: func(env Envelope) (any, error) {
			return fmt.Sprintf("s%d|%v", index, env.Payload), nil
		},
	}
}

// slowTagStage adds a deterministic delay keyed off the batch id. Parity
// creates a stable reorder: even batches are slowed so odd batches finish
// first at a multi-worker middle stage, while framing stays intact.
func slowTagStage(index int, slow, fast time.Duration) Stage {
	return Stage{
		Name: fmt.Sprintf("slow-%d", index),
		Process: func(env Envelope) (any, error) {
			if env.Batch%2 == 0 {
				time.Sleep(slow)
			} else {
				time.Sleep(fast)
			}
			return fmt.Sprintf("s%d|%v", index, env.Payload), nil
		},
	}
}

// flakyStage fails its first failOn attempts for a chosen batch then
// succeeds, exercising retry/recovery while preserving batch framing.
func flakyStage(index int, failOn BatchID, failures uint32, counter *atomic.Uint32) Stage {
	return Stage{
		Name: fmt.Sprintf("flaky-%d", index),
		Process: func(env Envelope) (any, error) {
			if env.Batch == failOn && counter.Load() < failures {
				counter.Add(1)
				return nil, fmt.Errorf("transient failure batch %d attempt", failOn)
			}
			return fmt.Sprintf("s%d|%v", index, env.Payload), nil
		},
		Retry: func(err error) bool { return true },
	}
}

// panicStage panics on the first encounter of a batch, recovers on retry.
func panicStage(index int, panicOn BatchID, counter *atomic.Uint32) Stage {
	return Stage{
		Name: fmt.Sprintf("panic-%d", index),
		Process: func(env Envelope) (any, error) {
			if env.Batch == panicOn && counter.Load() == 0 {
				counter.Add(1)
				panic("boom")
			}
			return fmt.Sprintf("s%d|%v", index, env.Payload), nil
		},
		Retry: func(err error) bool { return true },
	}
}

func payloadsFor(batch BatchID, n int) []any {
	out := make([]any, n)
	for i := range out {
		out[i] = fmt.Sprintf("b%d-r%d", batch, i)
	}
	return out
}

func testConfig(stages ...Stage) Config {
	return Config{
		Stages:       stages,
		Workers:      4,
		BufferSize:   8,
		MaxInflight:  64,
		MaxAttempts:  5,
		RetryBackoff: time.Millisecond,
	}
}
