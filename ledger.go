package pipeline

import "sync"

// Batch state values. Transitions are one-way and performed atomically with
// CompareAndSwap so concurrent workers and the sink cannot double-commit or
// resurrect a canceled batch.
const (
	stateActive    uint32 = 0
	stateCanceled  uint32 = 1
	stateFailed    uint32 = 2
	stateCommitted uint32 = 3
)

type batchState struct {
	state   uint32
	count   uint64 // number of records in the batch (known at registration)
	seen    uint64 // records observed at the sink
	markers uint64 // terminal markers observed at the sink
	err     error
}

// terminal reports whether the batch already reached a final state.
func (b *batchState) terminal() bool {
	s := loadAtomic(&b.state)
	return s == stateCanceled || s == stateFailed || s == stateCommitted
}

// Ledger tracks every batch the executor has admitted. It is the source of
// truth used by the sink to decide when a batch is complete and by callers
// to verify that no batch is left dangling after shutdown or recovery.
type Ledger struct {
	mu    sync.Mutex
	batch map[BatchID]*batchState
	order []BatchID
}

func newLedger() *Ledger {
	return &Ledger{batch: make(map[BatchID]*batchState)}
}

// register introduces a batch and its expected record count.
func (l *Ledger) register(id BatchID, count uint64) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if _, ok := l.batch[id]; ok {
		return
	}
	l.batch[id] = &batchState{count: count}
	l.order = append(l.order, id)
}

func (l *Ledger) get(id BatchID) *batchState {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.batch[id]
}

// cancel marks a batch canceled. A batch that already terminated is left
// untouched. It returns true when this call performed the transition.
func (l *Ledger) cancel(id BatchID) bool {
	b := l.get(id)
	if b == nil {
		return false
	}
	return casAtomic(&b.state, stateActive, stateCanceled)
}

// fail marks a batch failed with its first terminal error.
func (l *Ledger) fail(id BatchID, err error) bool {
	b := l.get(id)
	if b == nil {
		return false
	}
	if casAtomic(&b.state, stateActive, stateFailed) {
		b.err = err
		return true
	}
	return false
}

// commit marks a batch fully delivered.
func (l *Ledger) commit(id BatchID) bool {
	b := l.get(id)
	if b == nil {
		return false
	}
	return casAtomic(&b.state, stateActive, stateCommitted)
}

// snapshot returns a point-in-time copy of batch states, keyed by ID. The
// returned maps are safe for callers to retain.
func (l *Ledger) snapshot() map[BatchID]uint32 {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make(map[BatchID]uint32, len(l.batch))
	for id, b := range l.batch {
		out[id] = loadAtomic(&b.state)
	}
	return out
}

// outstanding returns batch IDs still in the active state. After a clean
// shutdown this must be empty: every batch is committed, canceled or failed.
func (l *Ledger) outstanding() []BatchID {
	l.mu.Lock()
	defer l.mu.Unlock()
	var ids []BatchID
	for _, id := range l.order {
		if !l.batch[id].terminal() {
			ids = append(ids, id)
		}
	}
	return ids
}
