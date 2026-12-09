package ranking

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

var (
	// ErrStaleVersion means an update is older than, or equal to, the
	// version already accepted for that shard.
	ErrStaleVersion = errors.New("ranking: stale shard version")

	// ErrInvalidCandidate reports a candidate that cannot participate in a
	// total, deterministic ordering.
	ErrInvalidCandidate = errors.New("ranking: invalid candidate")

	// ErrInvalidShard reports an empty or otherwise unusable shard identity.
	ErrInvalidShard = errors.New("ranking: invalid shard")
)

// Candidate is one document as reported by one shard.
//
// Score is the authoritative exact score. Duplicate rows for a document are
// never summed: the highest score wins, and sources are retained as provenance.
// TieID is an optional stable tie-breaker. When it is empty, DocumentID is used
// as the tie-breaker. Ties are resolved lexicographically in ascending order.
type Candidate struct {
	DocumentID string  `json:"doc_id"`
	Score      float64 `json:"score"`
	TieID      string  `json:"tie_id,omitempty"`
	Source     string  `json:"source,omitempty"`
}

// ShardUpdate is an immutable ranking snapshot for one shard.
//
// Version is monotonically increasing per shard. An update with a version less
// than or equal to the accepted version is rejected atomically. Set Missing to
// true to publish the deterministic fact that this shard has no usable result;
// a later update with a newer version may replace that state.
type ShardUpdate struct {
	ShardID    string      `json:"shard_id,omitempty"`
	Version    uint64      `json:"version"`
	Candidates []Candidate `json:"candidates,omitempty"`
	Missing    bool        `json:"missing,omitempty"`
}

// RankedDocument is one row in the merged result.
type RankedDocument struct {
	Rank       int      `json:"rank"`
	DocumentID string   `json:"doc_id"`
	Score      float64  `json:"score"`
	TieID      string   `json:"tie_id,omitempty"`
	Sources    []string `json:"sources"`
}

// MergeSnapshot is a consistent, order-independent view of all currently
// accepted shard states.
type MergeSnapshot struct {
	Top           []RankedDocument  `json:"top"`
	TotalUnique   int               `json:"total_unique"`
	ReceivedRows  int               `json:"received_rows"`
	Communication float64           `json:"communication_ratio"`
	SeenShards    []string          `json:"seen_shards"`
	MissingShards []string          `json:"missing_shards"`
	PendingShards []string          `json:"pending_shards"`
	Versions      map[string]uint64 `json:"versions"`
	Complete      bool              `json:"complete"`
	EffectiveK    int               `json:"effective_k"`
}

func validateCandidate(c Candidate) error {
	if strings.TrimSpace(c.DocumentID) == "" {
		return fmt.Errorf("%w: empty document id", ErrInvalidCandidate)
	}
	if math.IsNaN(c.Score) || math.IsInf(c.Score, 0) {
		return fmt.Errorf("%w: non-finite score for %q", ErrInvalidCandidate, c.DocumentID)
	}
	return nil
}

func tieKey(docID, tieID string) string {
	if tieID != "" {
		return tieID
	}
	return docID
}

// better reports whether a precedes b in the exact merged order. The order is
// total: higher score, then smaller explicit tie id, then smaller document id.
func better(a, b canonicalCandidate) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	at, bt := tieKey(a.docID, a.tieID), tieKey(b.docID, b.tieID)
	if at != bt {
		return at < bt
	}
	return a.docID < b.docID
}
