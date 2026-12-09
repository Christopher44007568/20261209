package ranking

import (
	"fmt"
	"testing"
)

func buildBenchmarkAggregator(b *testing.B, shards, rowsPerShard, topK int) *Aggregator {
	b.Helper()
	aggregator, err := NewAggregator(Config{DefaultTopK: topK})
	if err != nil {
		b.Fatal(err)
	}
	for shard := 0; shard < shards; shard++ {
		candidates := make([]Candidate, rowsPerShard)
		for row := 0; row < rowsPerShard; row++ {
			candidates[row] = Candidate{
				DocumentID: fmt.Sprintf("doc-%05d", row),
				Score:      float64((row*37 + shard*11) % 100000),
				TieID:      fmt.Sprintf("tie-%05d", row%97),
			}
		}
		if err := aggregator.Submit(ShardUpdate{
			ShardID:    fmt.Sprintf("shard-%02d", shard),
			Version:    1,
			Candidates: candidates,
		}); err != nil {
			b.Fatal(err)
		}
	}
	return aggregator
}

func BenchmarkSnapshot500K(b *testing.B) {
	aggregator := buildBenchmarkAggregator(b, 50, 10_000, 100)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := aggregator.Snapshot(100); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSnapshotOneMillion(b *testing.B) {
	aggregator := buildBenchmarkAggregator(b, 100, 10_000, 100)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := aggregator.Snapshot(100); err != nil {
			b.Fatal(err)
		}
	}
}
