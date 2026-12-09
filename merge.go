package ranking

import (
	"container/heap"
	"fmt"
	"sort"
	"strings"
)

type canonicalCandidate struct {
	docID   string
	score   float64
	tieID   string
	source  string
	extra   []string
}

type shardState struct {
	shardID    string
	version    uint64
	missing    bool
	candidates []Candidate
}

type mergeView struct {
	documents map[string]canonicalCandidate
	rows      int
}

func newMergeView() mergeView {
	return mergeView{documents: make(map[string]canonicalCandidate)}
}

func (v *mergeView) add(c Candidate, fallbackSource string) error {
	if err := validateCandidate(c); err != nil {
		return err
	}
	source := c.Source
	if source == "" {
		source = fallbackSource
	}
	v.rows++

	current, exists := v.documents[c.DocumentID]
	if !exists {
		v.documents[c.DocumentID] = canonicalCandidate{
			docID:  c.DocumentID,
			score:  c.Score,
			tieID:  c.TieID,
			source: source,
		}
		return nil
	}
	incoming := canonicalCandidate{
		docID:  c.DocumentID,
		score:  c.Score,
		tieID:  c.TieID,
		source: source,
	}
	if better(incoming, *current) {
		current.score = incoming.score
		current.tieID = incoming.tieID
	}
	current = addSource(current, source)
	v.documents[c.DocumentID] = current
	return nil
}

func addSource(candidate canonicalCandidate, source string) canonicalCandidate {
	if candidate.source == source {
		return candidate
	}
	for _, existing := range candidate.extra {
		if existing == source {
			return candidate
		}
	}
	candidate.extra = append(candidate.extra, source)
	return candidate
}

func candidateSources(candidate canonicalCandidate) []string {
	sources := make([]string, 0, len(candidate.extra)+1)
	sources = append(sources, candidate.source)
	sources = append(sources, candidate.extra...)
	sort.Strings(sources)
	return sources
}

func collectView(states []shardState) (mergeView, error) {
	view := newMergeView()
	for _, state := range states {
		if state.missing {
			continue
		}
		fallback := state.shardID
		if fallback == "" {
			fallback = "unknown"
		}
		for _, candidate := range state.candidates {
			if err := view.add(candidate, fallback); err != nil {
				return mergeView{}, fmt.Errorf("shard %q: %w", state.shardID, err)
			}
		}
	}
	return view, nil
}

type worstHeap []canonicalCandidate

func (h worstHeap) Len() int { return len(h) }
func (h worstHeap) Less(i, j int) bool {
	return better(h[j], h[i])
}
func (h worstHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *worstHeap) Push(value any) {
	*h = append(*h, value.(canonicalCandidate))
}
func (h *worstHeap) Pop() any {
	old := *h
	n := len(old)
	value := old[n-1]
	*h = old[:n-1]
	return value
}

func topDocuments(view mergeView, k int) []RankedDocument {
	if k <= 0 || len(view.documents) == 0 {
		return []RankedDocument{}
	}

	var selected []canonicalCandidate
	if k >= len(view.documents) {
		selected = make([]canonicalCandidate, 0, len(view.documents))
		for _, candidate := range view.documents {
			selected = append(selected, candidate)
		}
		sort.Slice(selected, func(i, j int) bool {
			return better(selected[i], selected[j])
		})
	} else {
		h := make(worstHeap, 0, k+1)
		for _, candidate := range view.documents {
			heap.Push(&h, candidate)
			if h.Len() > k {
				heap.Pop(&h)
			}
		}
		selected = make([]canonicalCandidate, h.Len())
		copy(selected, h)
		sort.Slice(selected, func(i, j int) bool {
			return better(selected[i], selected[j])
		})
	}

	result := make([]RankedDocument, len(selected))
	for i, candidate := range selected {
		result[i] = RankedDocument{
			Rank:       i + 1,
			DocumentID: candidate.docID,
			Score:      candidate.score,
			TieID:      candidate.tieID,
			Sources:    candidateSources(candidate),
		}
	}
	return result
}

func communicationRatio(rows, unique int) float64 {
	if rows == 0 || unique == 0 {
		return 0
	}
	return float64(rows) / float64(unique)
}

func sortedDocumentIDs(documents map[string]canonicalCandidate) []string {
	ids := make([]string, 0, len(documents))
	for id := range documents {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

func validateShardID(shardID string) error {
	if strings.TrimSpace(shardID) == "" {
		return fmt.Errorf("%w: empty shard id", ErrInvalidShard)
	}
	return nil
}
