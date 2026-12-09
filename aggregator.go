package ranking

import (
	"fmt"
	"sort"
	"sync"
	"sync/atomic"
)

// Config controls aggregator defaults and the optional fixed shard set.
// ExpectedShards does not block merges: absent shards are reported as pending,
// while explicitly missing shards contribute no candidates.
type Config struct {
	DefaultTopK    int
	ExpectedShards []string
}

type aggregateState struct {
	shards map[string]shardState
}

// Aggregator owns the latest accepted snapshot for every shard. Submissions
// are serialized to enforce per-shard versions; reads use an atomic immutable
// state and therefore never observe a partially merged update.
type Aggregator struct {
	mu       sync.Mutex
	state    atomic.Pointer[aggregateState]
	config   Config
	expected map[string]struct{}
}

// NewAggregator validates the fixed shard set and initializes an empty state.
func NewAggregator(config Config) (*Aggregator, error) {
	if config.DefaultTopK < 0 {
		return nil, fmt.Errorf("ranking: default top k must be non-negative")
	}
	expected := make(map[string]struct{}, len(config.ExpectedShards))
	for _, shardID := range config.ExpectedShards {
		if err := validateShardID(shardID); err != nil {
			return nil, err
		}
		if _, exists := expected[shardID]; exists {
			return nil, fmt.Errorf("%w: duplicate expected shard %q", ErrInvalidShard, shardID)
		}
		expected[shardID] = struct{}{}
	}
	config.ExpectedShards = append([]string(nil), config.ExpectedShards...)
	sort.Strings(config.ExpectedShards)

	aggregator := &Aggregator{config: config, expected: expected}
	aggregator.state.Store(&aggregateState{shards: make(map[string]shardState)})
	return aggregator, nil
}

func (a *Aggregator) validateUpdate(update ShardUpdate) error {
	if err := validateShardID(update.ShardID); err != nil {
		return err
	}
	if len(a.expected) != 0 {
		if _, ok := a.expected[update.ShardID]; !ok {
			return fmt.Errorf("%w: unexpected shard %q", ErrInvalidShard, update.ShardID)
		}
	}
	if update.Missing && len(update.Candidates) != 0 {
		return fmt.Errorf("%w: missing shard %q cannot carry candidates",
			ErrInvalidCandidate, update.ShardID)
	}
	for _, candidate := range update.Candidates {
		if err := validateCandidate(candidate); err != nil {
			return fmt.Errorf("shard %q: %w", update.ShardID, err)
		}
	}
	return nil
}

func staleVersionError(shardID string, accepted, incoming uint64) error {
	return fmt.Errorf("%w: shard %q has version %d, received %d",
		ErrStaleVersion, shardID, accepted, incoming)
}

// Submit atomically accepts a newer shard version. Equal versions are rejected
// as stale, so replaying an old or duplicate snapshot can never revert state.
func (a *Aggregator) Submit(update ShardUpdate) error {
	if err := a.validateUpdate(update); err != nil {
		return err
	}
	candidates := append([]Candidate(nil), update.Candidates...)

	a.mu.Lock()
	defer a.mu.Unlock()

	current := a.state.Load()
	if existing, ok := current.shards[update.ShardID]; ok && existing.version >= update.Version {
		return staleVersionError(update.ShardID, existing.version, update.Version)
	}

	next := make(map[string]shardState, len(current.shards)+1)
	for shardID, state := range current.shards {
		next[shardID] = state
	}
	next[update.ShardID] = shardState{
		shardID:    update.ShardID,
		version:    update.Version,
		missing:    update.Missing,
		candidates: candidates,
	}
	a.state.Store(&aggregateState{shards: next})
	return nil
}

// MarkMissing publishes a missing-shard state with the supplied version.
func (a *Aggregator) MarkMissing(shardID string, version uint64) error {
	return a.Submit(ShardUpdate{
		ShardID: shardID,
		Version: version,
		Missing: true,
	})
}

func (a *Aggregator) resolveK(k int) int {
	if k == 0 {
		return a.config.DefaultTopK
	}
	return k
}

func (a *Aggregator) sortedStates() []shardState {
	state := a.state.Load()
	states := make([]shardState, 0, len(state.shards))
	for _, shardState := range state.shards {
		states = append(states, shardState)
	}
	sort.Slice(states, func(i, j int) bool {
		return states[i].shardID < states[j].shardID
	})
	return states
}

// Snapshot returns a consistent top-K view. k == 0 uses Config.DefaultTopK.
// The result is independent of submission order and shard map iteration order.
func (a *Aggregator) Snapshot(k int) (MergeSnapshot, error) {
	k = a.resolveK(k)
	if k < 0 {
		return MergeSnapshot{}, fmt.Errorf("ranking: top k must be non-negative")
	}

	states := a.sortedStates()
	view, err := collectView(states)
	if err != nil {
		return MergeSnapshot{}, err
	}
	return buildSnapshot(view, states, a.config.ExpectedShards, k), nil
}

func buildSnapshot(view mergeView, states []shardState, expected []string, k int) MergeSnapshot {
	top := topDocuments(view, k)
	effectiveK := k
	if effectiveK > len(top) {
		effectiveK = len(top)
	}

	missing := make([]string, 0)
	pending := make([]string, 0)
	seen := make([]string, 0, len(states))
	versions := make(map[string]uint64, len(states))
	for _, state := range states {
		seen = append(seen, state.shardID)
		versions[state.shardID] = state.version
		if state.missing {
			missing = append(missing, state.shardID)
		}
	}
	for _, shardID := range expected {
		if _, exists := versions[shardID]; !exists {
			pending = append(pending, shardID)
		}
	}
	sort.Strings(missing)
	sort.Strings(pending)

	return MergeSnapshot{
		Top:           top,
		TotalUnique:   len(view.documents),
		ReceivedRows:  view.rows,
		Communication: communicationRatio(view.rows, len(view.documents)),
		SeenShards:    seen,
		MissingShards: missing,
		PendingShards: pending,
		Versions:      versions,
		Complete:      len(pending) == 0,
		EffectiveK:    effectiveK,
	}
}

// Merge computes a deterministic top-K result from an offline set of shard
// updates. Versions are not compared here; duplicate ShardIDs are rejected.
func Merge(updates []ShardUpdate, k int) (MergeSnapshot, error) {
	if k < 0 {
		return MergeSnapshot{}, fmt.Errorf("ranking: top k must be non-negative")
	}
	states := make([]shardState, 0, len(updates))
	seen := make(map[string]struct{}, len(updates))
	for _, update := range updates {
		if err := validateShardID(update.ShardID); err != nil {
			return MergeSnapshot{}, err
		}
		if _, exists := seen[update.ShardID]; exists {
			return MergeSnapshot{}, fmt.Errorf("%w: duplicate shard %q",
				ErrInvalidShard, update.ShardID)
		}
		if update.Missing && len(update.Candidates) != 0 {
			return MergeSnapshot{}, fmt.Errorf("%w: missing shard %q cannot carry candidates",
				ErrInvalidCandidate, update.ShardID)
		}
		seen[update.ShardID] = struct{}{}
		states = append(states, shardState{
			shardID:    update.ShardID,
			version:    update.Version,
			missing:    update.Missing,
			candidates: append([]Candidate(nil), update.Candidates...),
		})
	}
	sort.Slice(states, func(i, j int) bool {
		return states[i].shardID < states[j].shardID
	})
	view, err := collectView(states)
	if err != nil {
		return MergeSnapshot{}, err
	}
	expected := make([]string, 0, len(states))
	for _, state := range states {
		expected = append(expected, state.shardID)
	}
	return buildSnapshot(view, states, expected, k), nil
}
