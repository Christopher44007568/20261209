package pipeline

import (
	"context"
	"errors"
)

// terminalEvent marks one record reaching a terminal edge. Records that
// complete the final stage arrive with ok=true; records that were canceled
// or exhausted their retries arrive with ok=false and are counted as
// markers so the sink always knows when a batch is fully accounted for.
type terminalEvent struct {
	env Envelope
	ok  bool
	err error
}

func (p *Pipeline) spawnSink() {
	p.terminal = make(chan terminalEvent, p.cfg.MaxInflight)
	p.sinkWG.Add(1)
	go p.runSink()
}

// deliver is called by the last-stage worker for each successful record.
func (p *Pipeline) deliver(env Envelope) {
	p.sendTerminal(terminalEvent{env: env, ok: true})
}

// failRecord is called when a record ends without a normal output. The sink
// performs the ledger transition and releases the permit exactly once.
func (p *Pipeline) failRecord(env Envelope, err error) {
	p.sendTerminal(terminalEvent{env: env, ok: false, err: err})
}

// sendTerminal hands an event to the sink. The channel has capacity for the
// whole in-flight budget, so it normally never blocks; the ctx branch only
// covers a global shutdown where the sink is being torn down, releasing the
// permit here instead to avoid a deadlock or a leak.
func (p *Pipeline) sendTerminal(ev terminalEvent) {
	select {
	case p.terminal <- ev:
	case <-p.ctx.Done():
		ev.env.Release()
	}
}

func (p *Pipeline) runSink() {
	defer p.sinkWG.Done()

	type progress struct {
		seen    uint64
		markers uint64
	}
	tally := make(map[BatchID]*progress)

	for ev := range p.terminal {
		b := p.ledger.get(ev.env.Batch)
		pr := tally[ev.env.Batch]
		if pr == nil {
			pr = &progress{}
			tally[ev.env.Batch] = pr
		}

		if ev.ok {
			pr.seen++
		} else {
			pr.markers++
			// A retried-out failure fails the batch unless it was already
			// canceled or otherwise terminated.
			if ev.err != nil {
				if errors.Is(ev.err, context.Canceled) || errors.Is(ev.err, ErrCanceled) {
					p.ledger.cancel(ev.env.Batch)
				} else {
					p.ledger.fail(ev.env.Batch, ev.err)
				}
			}
		}

		// Emit output only for successful records whose batch has not been
		// canceled or failed; everything else is just accounted for. Every
		// branch releases the permit exactly once.
		terminalNonCommit := b != nil && b.terminal() && loadAtomic(&b.state) != stateCommitted
		if ev.ok && !terminalNonCommit {
			if p.cfg.Sink != nil {
				p.cfg.Sink(ev.env)
			} else {
				p.sinkMu.Lock()
				p.sinkOut = append(p.sinkOut, ev.env)
				p.sinkMu.Unlock()
			}
		}
		ev.env.Release()

		if b == nil {
			continue
		}
		total := pr.seen + pr.markers
		if total != b.count || b.terminal() {
			continue
		}
		// All records accounted for and no failure/cancel observed: commit.
		if loadAtomic(&b.state) == stateActive {
			// Every record accounted for and no failure/cancel observed:
			// commit the batch atomically.
			if p.ledger.commit(ev.env.Batch) {
				p.sinkMu.Lock()
				p.committed[ev.env.Batch] = int(pr.seen)
				p.sinkMu.Unlock()
			}
		}
	}
}

// Wait closes the ingress (idempotent), waits for every admitted record to
// reach a terminal edge and the sink to drain, then returns a Result. After
// Wait returns the in-flight permit count is zero and no goroutines remain.
func (p *Pipeline) Wait() Result {
	p.Close()
	p.stageWG.Wait()
	close(p.terminal)
	p.sinkWG.Wait()

	// A global cancel can leave a batch whose records were all released as
	// ctx-canceled markers before the ledger transition ran. Reconcile any
	// such still-active batch as canceled so nothing is left dangling.
	for _, id := range p.ledger.outstanding() {
		p.ledger.cancel(id)
	}

	out := append([]Envelope(nil), p.sinkOut...)
	committed := make(map[BatchID]int, len(p.committed))
	for k, v := range p.committed {
		committed[k] = v
	}
	return Result{
		Output:       out,
		Committed:    committed,
		States:       p.ledger.snapshot(),
		Outstanding:  p.ledger.outstanding(),
		PeakInflight: p.budget.Peak(),
		Admitted:     p.admitted.get(),
	}
}

// Result summarizes a finished pipeline run.
type Result struct {
	// Output holds terminal envelopes in arrival order when no custom Sink
	// was configured.
	Output []Envelope
	// Committed maps each fully delivered batch to its output record count.
	Committed map[BatchID]int
	// States is the final ledger state of every registered batch.
	States map[BatchID]uint32
	// Outstanding lists batches without a terminal state; must be empty.
	Outstanding []BatchID
	// PeakInflight is the high-water mark of the fixed memory budget.
	PeakInflight int64
	// Admitted is the total number of records that entered the pipeline.
	Admitted int64
}

// State names for readable assertions and reporting.
const (
	StateActive    = stateActive
	StateCanceled  = stateCanceled
	StateFailed    = stateFailed
	StateCommitted = stateCommitted
)
