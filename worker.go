package pipeline

// spawnStage starts the fixed-size worker pool for stage s and a feeder
// goroutine that moves envelopes from the previous queue into this stage.
// The feeder is what lets a stage's queue be closed exactly once after all
// its producers are done, giving an orderly cascade with no goroutine leak.
func (p *Pipeline) spawnStage(s int) {
	in := p.ingress
	if s > 0 {
		in = p.queues[s-1]
	}
	out := p.queues[s]

	group := p.workerSubGroup(s)
	for w := 0; w < p.cfg.Workers; w++ {
		p.stageWG.Add(1)
		group.Add(1)
		go p.runWorker(s, in, out)
	}

	p.stageWG.Add(1)
	go func() {
		defer p.stageWG.Done()
		// Wait for this stage's workers, then close the downstream queue so
		// the next stage's range loops terminate.
		workers := p.workerSubGroup(s)
		workers.Wait()
		close(out)
	}()
}

// workerHandles lets the feeder wait only on its own stage's workers rather
// than on every stage, preserving the staged shutdown ordering.
func (p *Pipeline) workerSubGroup(s int) *waitGroup {
	if p.stageGroups == nil {
		p.stageGroups = make([]*waitGroup, len(p.cfg.Stages))
		for i := range p.stageGroups {
			p.stageGroups[i] = &waitGroup{}
		}
	}
	return p.stageGroups[s]
}

func (p *Pipeline) runWorker(s int, in <-chan Envelope, out chan<- Envelope) {
	defer p.stageWG.Done()
	defer p.stageGroups[s].Done()

	stage := p.cfg.Stages[s]
	last := s == len(p.cfg.Stages)-1

	for env := range in {
		// Canceled batches skip remaining work but still flow through the
		// sink as a terminal marker, so their batch can be fully accounted
		// for and reach a terminal state instead of dangling.
		if b := p.ledger.get(env.Batch); b != nil && loadAtomic(&b.state) == stateCanceled {
			p.failRecord(env, ErrCanceled)
			continue
		}

		outEnv, err := p.processWithRecovery(stage, env)
		if err != nil {
			// Exhausted retries (or global shutdown): terminal failure.
			// The sink marks the record and releases its permit exactly once.
			p.failRecord(env, err)
			continue
		}

		if last {
			// The sink owns commit/dedup and the sole permit release for
			// every successful terminal record.
			p.deliver(outEnv)
		} else {
			p.forward(out, outEnv)
		}
	}
}

// forward hands an envelope to the next stage, releasing its permit if the
// pipeline shuts down before the handoff completes (no dangling records).
func (p *Pipeline) forward(out chan<- Envelope, env Envelope) {
	select {
	case out <- env:
	case <-p.ctx.Done():
		env.Release()
	}
}

// processWithRecovery runs one stage with bounded retries. Panics are
// recovered and treated as transient failures so a poisoned record cannot
// kill a worker or strand the permits behind it. The envelope's batch
// framing is untouched on every attempt.
func (p *Pipeline) processWithRecovery(stage Stage, env Envelope) (Envelope, error) {
	max := p.cfg.MaxAttempts
	var lastErr error

	for attempt := uint32(1); attempt <= max; attempt++ {
		if p.ctx.Err() != nil {
			return env, p.ctx.Err()
		}
		env.Attempt = attempt

		payload, err := p.safeCall(stage.Process, env)
		if err == nil {
			return env.clone(payload), nil
		}
		lastErr = err

		transient := stage.Retry == nil || stage.Retry(err)
		if !transient || attempt == max {
			break
		}
		if !p.sleepBackoff(p.cfg.RetryBackoff) {
			return env, p.ctx.Err()
		}
	}
	return env, lastErr
}

// safeCall isolates user code so a panic becomes a retriable error instead
// of crashing the worker goroutine.
func (p *Pipeline) safeCall(fn ProcessFunc, env Envelope) (out any, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = &PanicError{V: r}
		}
	}()
	return fn(env)
}

// PanicError wraps a value recovered from a panicking stage.
type PanicError struct{ V any }

func (e *PanicError) Error() string {
	switch v := e.V.(type) {
	case string:
		return "pipeline: stage panicked: " + v
	case error:
		return "pipeline: stage panicked: " + v.Error()
	default:
		return "pipeline: stage panicked"
	}
}
