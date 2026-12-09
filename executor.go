package pipeline

import (
	"context"
	"errors"
	"sync"
	"time"
)

// ErrClosed is returned when submitting to a pipeline that has been closed.
var ErrClosed = errors.New("pipeline: executor is closed")

// ErrCanceled indicates a batch was canceled before terminal delivery.
var ErrCanceled = errors.New("pipeline: batch canceled")

// Pipeline is a running multi-stage executor. Use Start to construct one.
type Pipeline struct {
	cfg    Config
	budget *Budget
	ledger *Ledger

	ctx    context.Context
	cancel context.CancelFunc

	ingress  chan Envelope
	queues   []chan Envelope // queue[s] feeds stage s; len == len(stages)
	terminal chan terminalEvent

	stageWG sync.WaitGroup
	sinkWG  sync.WaitGroup

	stageGroups []*waitGroup

	mu     sync.Mutex
	closed bool

	sinkOut   []Envelope
	sinkMu    sync.Mutex
	committed map[BatchID]int

	admitted atomicCounter
}

type atomicCounter struct{ n int64 }

// Start validates the config and launches all worker pools and the sink.
func Start(cfg Config) (*Pipeline, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	stageCount := len(cfg.Stages)

	p := &Pipeline{
		cfg:       cfg,
		budget:    newBudget(cfg.MaxInflight),
		ledger:    newLedger(),
		ctx:       ctx,
		cancel:    cancel,
		ingress:   make(chan Envelope, cfg.BufferSize),
		queues:    make([]chan Envelope, stageCount),
		committed: make(map[BatchID]int),
	}
	for s := 0; s < stageCount; s++ {
		p.queues[s] = make(chan Envelope, cfg.BufferSize)
	}
	for s := 0; s < stageCount; s++ {
		p.spawnStage(s)
	}
	p.spawnSink()
	return p, nil
}

func (c Config) validate() error {
	if len(c.Stages) == 0 {
		return errors.New("pipeline: at least one stage required")
	}
	for i, s := range c.Stages {
		if s.Process == nil {
			return errors.New("pipeline: stage has nil Process")
		}
		_ = i
	}
	if c.Workers < 1 {
		return errors.New("pipeline: Workers must be >= 1")
	}
	if c.BufferSize < 1 {
		return errors.New("pipeline: BufferSize must be >= 1")
	}
	if c.MaxInflight < 1 {
		return errors.New("pipeline: MaxInflight must be >= 1")
	}
	if c.MaxAttempts < 1 {
		return errors.New("pipeline: MaxAttempts must be >= 1")
	}
	return nil
}

// SubmitBatch admits a whole micro-batch. It blocks while the memory budget
// is exhausted, applying natural backpressure. Each record acquires one
// permit that is released exactly once at its terminal edge.
func (p *Pipeline) SubmitBatch(id BatchID, payloads []any) error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return ErrClosed
	}
	p.ledger.register(id, uint64(len(payloads)))
	p.mu.Unlock()

	for seq, payload := range payloads {
		if !p.budget.acquire(p.ctx) {
			return ErrClosed
		}
		env := Envelope{
			Batch:   id,
			Seq:     Seq(seq),
			Payload: payload,
			release: p.budget.release,
		}
		select {
		case p.ingress <- env:
			p.admitted.add(1)
		case <-p.ctx.Done():
			env.Release()
			return ErrClosed
		}
	}
	return nil
}

// Cancel requests cancellation. With no IDs it cancels the whole pipeline;
// with IDs it cancels only those batches. Canceled batches still drain
// cleanly (their envelopes are released) so no permit is leaked.
func (p *Pipeline) Cancel(ids ...BatchID) {
	if len(ids) == 0 {
		p.cancel()
		return
	}
	for _, id := range ids {
		p.ledger.cancel(id)
	}
}

// Close marks the ingress closed so workers can drain and terminate after
// all admitted work reaches a terminal edge.
func (p *Pipeline) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return
	}
	p.closed = true
	close(p.ingress)
}

func (p *Pipeline) sleepBackoff(d time.Duration) bool {
	if d <= 0 {
		return true
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-p.ctx.Done():
		return false
	}
}
