package ranking

import (
	"math/rand"
	"reflect"
	"sort"
	"testing"
)

func exactOrder(t *testing.T, updates []ShardUpdate) []RankedDocument {
	t.Helper()
	states := make([]shardState, len(updates))
	for i, update := range updates {
		states[i] = shardState{
			shardID:    update.ShardID,
			candidates: update.Candidates,
		}
	}
	view, err := collectView(states)
	if err != nil {
		t.Fatal(err)
	}
	return topDocuments(view, len(view.documents))
}

func assertDocumentOrder(t *testing.T, got, want []RankedDocument) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length: got %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].DocumentID != want[i].DocumentID ||
			got[i].Score != want[i].Score ||
			got[i].TieID != want[i].TieID {
			t.Fatalf("row %d: got (%s,%v,%s), want (%s,%v,%s)",
				i, got[i].DocumentID, got[i].Score, got[i].TieID,
				want[i].DocumentID, want[i].Score, want[i].TieID)
		}
	}
}

func TestTopKMatchesExactFullOrder(t *testing.T) {
	updates := []ShardUpdate{
		{
			ShardID: "shard-a",
			Candidates: []Candidate{
				{DocumentID: "doc-1", Score: 9.5, TieID: "t-2"},
				{DocumentID: "doc-2", Score: 9.5, TieID: "t-1"},
				{DocumentID: "dup", Score: 7.0},
				{DocumentID: "doc-4", Score: 8.0},
			},
		},
		{
			ShardID: "shard-b",
			Candidates: []Candidate{
				{DocumentID: "doc-3", Score: 9.5, TieID: "t-1"},
				{DocumentID: "dup", Score: 7.0},
				{DocumentID: "doc-5", Score: 6.0},
			},
		},
	}

	full := exactOrder(t, updates)
	for k := 0; k <= len(full)+1; k++ {
		got, err := Merge(updates, k)
		if err != nil {
			t.Fatal(err)
		}
		want := full
		if k < len(want) {
			want = want[:k]
		}
		assertDocumentOrder(t, got.Top, want)
		for i := range got.Top {
			if got.Top[i].Rank != i+1 {
				t.Fatalf("rank %d: got %d", i, got.Top[i].Rank)
			}
		}
	}
}

func TestDuplicateDocumentUsesBestScoreOnce(t *testing.T) {
	updates := []ShardUpdate{
		{ShardID: "a", Candidates: []Candidate{
			{DocumentID: "same", Score: 4.0},
			{DocumentID: "same", Score: 7.0},
		}},
		{ShardID: "b", Candidates: []Candidate{
			{DocumentID: "same", Score: 7.0},
			{DocumentID: "other", Score: 5.0},
		}},
	}
	result, err := Merge(updates, 10)
	if err != nil {
		t.Fatal(err)
	}
	if result.TotalUnique != 2 || len(result.Top) != 2 {
		t.Fatalf("duplicate row was counted: %+v", result)
	}
	first := result.Top[0]
	if first.DocumentID != "same" || first.Score != 7.0 {
		t.Fatalf("unexpected winner: %+v", first)
	}
	if want := []string{"a", "b"}; !reflect.DeepEqual(first.Sources, want) {
		t.Fatalf("sources: got %v, want %v", first.Sources, want)
	}
}

func TestMergeOrderIsIrrelevant(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	updates := make([]ShardUpdate, 12)
	for s := range updates {
		updates[s].ShardID = "shard-" + string(rune('a'+s))
		updates[s].Candidates = make([]Candidate, 0, 40)
		for i := 0; i < 40; i++ {
			docID := "doc-" + string(rune('a'+rng.Intn(18)))
			updates[s].Candidates = append(updates[s].Candidates, Candidate{
				DocumentID: docID,
				Score:      float64(rng.Intn(7)),
				TieID:      string(rune('a' + rng.Intn(3))),
			})
		}
	}

	baseline, err := Merge(updates, 15)
	if err != nil {
		t.Fatal(err)
	}
	for round := 0; round < 100; round++ {
		shuffled := append([]ShardUpdate(nil), updates...)
		rng.Shuffle(len(shuffled), func(i, j int) {
			shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
		})
		for i := range shuffled {
			rows := shuffled[i].Candidates
			rng.Shuffle(len(rows), func(a, b int) { rows[a], rows[b] = rows[b], rows[a] })
			shuffled[i].Candidates = rows
		}
		got, err := Merge(shuffled, 15)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got.Top, baseline.Top) {
			t.Fatalf("round %d changed top-k:\n got %#v\nwant %#v",
				round, got.Top, baseline.Top)
		}
	}
}

func TestTieRuleUsesTieIDThenDocumentID(t *testing.T) {
	updates := []ShardUpdate{{ShardID: "s", Candidates: []Candidate{
		{DocumentID: "doc-z", Score: 10, TieID: "a"},
		{DocumentID: "doc-a", Score: 10, TieID: "a"},
		{DocumentID: "doc-m", Score: 10, TieID: "b"},
		{DocumentID: "doc-b", Score: 10},
	}}}
	result, err := Merge(updates, 10)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"doc-a", "doc-z", "doc-m", "doc-b"}
	for i, id := range want {
		if result.Top[i].DocumentID != id {
			t.Fatalf("row %d: got %q, want %q", i, result.Top[i].DocumentID, id)
		}
	}
}

func TestMergeRejectsInvalidCandidates(t *testing.T) {
	for name, candidate := range map[string]Candidate{
		"empty id": {Score: 1},
		"NaN":      {DocumentID: "x", Score: nan()},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := Merge([]ShardUpdate{{
				ShardID: "s", Candidates: []Candidate{candidate},
			}}, 1)
			if err == nil {
				t.Fatal("expected validation error")
			}
		})
	}
}

func nan() float64 {
	var zero float64
	return zero / zero
}

func TestLocalTopKIsSufficientForGlobalTopK(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	updates := make([]ShardUpdate, 20)
	for s := range updates {
		updates[s].ShardID = "s" + string(rune('a'+s))
		for i := 0; i < 50; i++ {
			updates[s].Candidates = append(updates[s].Candidates, Candidate{
				DocumentID: "d" + string(rune('a'+rng.Intn(35))),
				Score:      float64(rng.Intn(1000)),
			})
		}
	}
	all, err := Merge(updates, 25)
	if err != nil {
		t.Fatal(err)
	}

	pruned := make([]ShardUpdate, len(updates))
	for i, update := range updates {
		pruned[i] = ShardUpdate{ShardID: update.ShardID}
		view := newMergeView()
		for _, candidate := range update.Candidates {
			if err := view.add(candidate, update.ShardID); err != nil {
				t.Fatal(err)
			}
		}
		for _, row := range topDocuments(view, 25) {
			pruned[i].Candidates = append(pruned[i].Candidates, Candidate{
				DocumentID: row.DocumentID,
				Score:      row.Score,
				TieID:      row.TieID,
			})
		}
	}
	got, err := Merge(pruned, 25)
	if err != nil {
		t.Fatal(err)
	}
	assertDocumentOrder(t, got.Top, all.Top)
}

func TestSortedStringHelper(t *testing.T) {
	got := sortedDocumentIDs(map[string]*canonicalCandidate{
		"a": {}, "c": {}, "b": {},
	})
	if !sort.StringsAreSorted(got) || len(got) != 3 {
		t.Fatalf("unexpected ids: %v", got)
	}
}
