package ranking

import (
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
)

func mustAggregator(t *testing.T, config Config) *Aggregator {
	t.Helper()
	aggregator, err := NewAggregator(config)
	if err != nil {
		t.Fatal(err)
	}
	return aggregator
}

func TestStaleShardSnapshotCannotOverwriteNewerResult(t *testing.T) {
	aggregator := mustAggregator(t, Config{DefaultTopK: 3})
	if err := aggregator.Submit(ShardUpdate{
		ShardID: "s1",
		Version: 20,
		Candidates: []Candidate{
			{DocumentID: "new", Score: 100},
		},
	}); err != nil {
		t.Fatal(err)
	}

	err := aggregator.Submit(ShardUpdate{
		ShardID: "s1",
		Version: 19,
		Candidates: []Candidate{
			{DocumentID: "old", Score: 1000},
		},
	})
	if !errors.Is(err, ErrStaleVersion) {
		t.Fatalf("want stale version error, got %v", err)
	}

	snapshot, err := aggregator.Snapshot(3)
	if err != nil {
		t.Fatal(err)
	}
	if len(snapshot.Top) != 1 || snapshot.Top[0].DocumentID != "new" {
		t.Fatalf("stale snapshot changed ranking: %+v", snapshot.Top)
	}
}

func TestEqualVersionIsRejected(t *testing.T) {
	aggregator := mustAggregator(t, Config{})
	first := ShardUpdate{ShardID: "s", Version: 1, Candidates: []Candidate{
		{DocumentID: "first", Score: 2},
	}}
	if err := aggregator.Submit(first); err != nil {
		t.Fatal(err)
	}
	replay := ShardUpdate{ShardID: "s", Version: 1, Candidates: []Candidate{
		{DocumentID: "replay", Score: 9},
	}}
	if err := aggregator.Submit(replay); !errors.Is(err, ErrStaleVersion) {
		t.Fatalf("want stale error, got %v", err)
	}
}

func TestConcurrentOutOfOrderShardUpdatesKeepHighestVersion(t *testing.T) {
	const updates = 200
	aggregator := mustAggregator(t, Config{DefaultTopK: 1})
	var wait sync.WaitGroup
	for version := 1; version <= updates; version++ {
		wait.Add(1)
		go func(version int) {
			defer wait.Done()
			err := aggregator.Submit(ShardUpdate{
				ShardID: "s",
				Version: uint64(version),
				Candidates: []Candidate{{
					DocumentID: fmt.Sprintf("doc-%03d", version),
					Score:      float64(version),
				}},
			})
			if err != nil && !errors.Is(err, ErrStaleVersion) {
				t.Errorf("version %d: %v", version, err)
			}
		}(version)
	}
	wait.Wait()

	snapshot, err := aggregator.Snapshot(1)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := snapshot.Versions["s"], uint64(updates); got != want {
		t.Fatalf("version: got %d, want %d", got, want)
	}
	if len(snapshot.Top) != 1 || snapshot.Top[0].DocumentID != fmt.Sprintf("doc-%03d", updates) {
		t.Fatalf("newest result was lost: %+v", snapshot.Top)
	}
}

func TestMissingShardIsExplicitAndRecoverable(t *testing.T) {
	aggregator := mustAggregator(t, Config{
		DefaultTopK:    10,
		ExpectedShards: []string{"a", "b", "c"},
	})
	if err := aggregator.Submit(ShardUpdate{
		ShardID: "a", Version: 1,
		Candidates: []Candidate{{DocumentID: "doc-a", Score: 5}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := aggregator.MarkMissing("b", 2); err != nil {
		t.Fatal(err)
	}

	snapshot, err := aggregator.Snapshot(0)
	if err != nil {
		t.Fatal(err)
	}
	if snapshot.Complete {
		t.Fatal("snapshot with pending shard c must not be complete")
	}
	if want := []string{"b"}; !reflect.DeepEqual(snapshot.MissingShards, want) {
		t.Fatalf("missing: got %v, want %v", snapshot.MissingShards, want)
	}
	if want := []string{"c"}; !reflect.DeepEqual(snapshot.PendingShards, want) {
		t.Fatalf("pending: got %v, want %v", snapshot.PendingShards, want)
	}
	if len(snapshot.Top) != 1 || snapshot.Top[0].DocumentID != "doc-a" {
		t.Fatalf("available shard was not ranked: %+v", snapshot.Top)
	}

	if err := aggregator.Submit(ShardUpdate{
		ShardID: "b", Version: 3,
		Candidates: []Candidate{{DocumentID: "doc-b", Score: 9}},
	}); err != nil {
		t.Fatal(err)
	}
	if err := aggregator.Submit(ShardUpdate{
		ShardID: "c", Version: 4, Missing: true,
	}); err != nil {
		t.Fatal(err)
	}
	snapshot, err = aggregator.Snapshot(0)
	if err != nil {
		t.Fatal(err)
	}
	if !snapshot.Complete {
		t.Fatal("all expected shards are resolved, snapshot should be complete")
	}
	if snapshot.Top[0].DocumentID != "doc-b" {
		t.Fatalf("recovered shard not included: %+v", snapshot.Top)
	}
	if want := []string{"c"}; !reflect.DeepEqual(snapshot.MissingShards, want) {
		t.Fatalf("missing: got %v, want %v", snapshot.MissingShards, want)
	}

	if err := aggregator.Submit(ShardUpdate{
		ShardID: "b", Version: 2,
		Candidates: []Candidate{{DocumentID: "old-b", Score: 100}},
	}); !errors.Is(err, ErrStaleVersion) {
		t.Fatalf("old result after recovery: got %v", err)
	}
}

func TestMissingUpdateCannotCarryCandidates(t *testing.T) {
	aggregator := mustAggregator(t, Config{})
	err := aggregator.Submit(ShardUpdate{
		ShardID: "s", Version: 1, Missing: true,
		Candidates: []Candidate{{DocumentID: "x", Score: 1}},
	})
	if !errors.Is(err, ErrInvalidCandidate) {
		t.Fatalf("got %v", err)
	}
}

func TestExpectedShardSetIsStrict(t *testing.T) {
	aggregator := mustAggregator(t, Config{ExpectedShards: []string{"a"}})
	err := aggregator.Submit(ShardUpdate{ShardID: "b", Version: 1})
	if !errors.Is(err, ErrInvalidShard) {
		t.Fatalf("got %v", err)
	}
}

func TestSnapshotIsIndependentOfSubmissionOrder(t *testing.T) {
	updates := []ShardUpdate{
		{ShardID: "b", Version: 2, Candidates: []Candidate{
			{DocumentID: "x", Score: 4}, {DocumentID: "y", Score: 2},
		}},
		{ShardID: "a", Version: 1, Candidates: []Candidate{
			{DocumentID: "z", Score: 4}, {DocumentID: "x", Score: 4},
		}},
	}
	a := mustAggregator(t, Config{DefaultTopK: 5})
	b := mustAggregator(t, Config{DefaultTopK: 5})
	for _, update := range updates {
		if err := a.Submit(update); err != nil {
			t.Fatal(err)
		}
	}
	for i := len(updates) - 1; i >= 0; i-- {
		if err := b.Submit(updates[i]); err != nil {
			t.Fatal(err)
		}
	}
	left, _ := a.Snapshot(0)
	right, _ := b.Snapshot(0)
	if !reflect.DeepEqual(left.Top, right.Top) {
		t.Fatalf("submission order changed top: %#v vs %#v", left.Top, right.Top)
	}
}
