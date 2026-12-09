// Package pipeline implements a multi-stage micro-batch pipeline executor.
//
// Invariants enforced by this package:
//
//   - Every record travels inside an Envelope carrying its immutable
//     BatchID and Seq; reordering between micro-batches never changes them.
//   - A single weighted semaphore bounds the number of in-flight records,
//     so the memory peak stays within a fixed budget under backpressure.
//   - Every acquired permit is released exactly once, on every path
//     (commit, cancel, drop, panic, shutdown), so there are no dangling
//     tasks and no permit leaks.
//   - A ledger records each batch's lifecycle and a sink commits batches
//     only after every record or a terminal marker is observed, giving
//     exactly-once output bound to the correct batch even after recovery.
package pipeline

import "time"

// BatchID identifies a micro-batch. IDs are assigned by the caller and are
// never modified by the executor.
type BatchID uint64

// Seq is the position of a record inside its batch, also immutable.
type Seq uint64

// Record is an opaque unit of work plus its batch framing.
type Record struct {
	Batch   BatchID
	Seq     Seq
	Payload any
}

// Envelope is the on-the-wire representation of a record. The framing
// fields (Batch, Seq, Attempt) travel with the data through every stage and
// cannot be reassigned by stage code, which is what keeps output bound to
// the correct batch even when micro-batches overtake each other.
type Envelope struct {
	Batch   BatchID
	Seq     Seq
	Attempt uint32
	Payload any

	release func()
	done    bool
}

// Release returns the record's in-flight permit to the budget. It is safe to
// call multiple times; only the first call has an effect. Stage code never
// calls this directly: the executor owns permit lifetime at channel edges.
func (e *Envelope) Release() {
	if e == nil || e.done || e.release == nil {
		return
	}
	e.done = true
	e.release()
}

// clone produces a fresh envelope for a downstream stage. The permit stays
// owned by the same record, so the clone's Release is a no-op until the
// owning envelope is released.
func (e *Envelope) clone(payload any) Envelope {
	return Envelope{
		Batch:   e.Batch,
		Seq:     e.Seq,
		Attempt: e.Attempt,
		Payload: payload,
		release: e.release,
	}
}

// ProcessFunc is the user-supplied logic of one stage. It may fail: returning
// a non-nil error causes the executor to retry the same envelope (when
// transient) up to MaxAttempts times while preserving its batch framing.
type ProcessFunc func(env Envelope) (any, error)

// IsTransient lets a stage distinguish retriable errors from permanent ones.
// A nil error is always success; when no classifier is supplied every error
// is treated as transient up to MaxAttempts.
type IsTransient func(err error) bool

// Stage describes one processing phase.
type Stage struct {
	Name    string
	Process ProcessFunc
	Retry   IsTransient
}

// Config configures a Pipeline.
type Config struct {
	// Stages run in order; at least one is required.
	Stages []Stage
	// Workers is the per-stage worker pool size.
	Workers int
	// BufferSize is the capacity (in envelopes) of every inter-stage queue.
	BufferSize int
	// MaxInflight is the fixed memory budget: the maximum number of records
	// that may be buffered or processed anywhere in the pipeline at once.
	MaxInflight int
	// MaxAttempts bounds retries per record on transient errors and panics.
	MaxAttempts uint32
	// RetryBackoff is slept between attempts.
	RetryBackoff time.Duration
	// Sink, when provided, receives each terminal envelope. When nil the
	// executor collects output records that callers retrieve via Result.
	Sink func(env Envelope)
}
