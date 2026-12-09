package main

import (
	"fmt"
	"math/rand"
	"time"

	"histogramagg"
)

func main() {
	const (
		streams   = 16
		perStream = 100000
		buckets   = 10
	)

	rng := rand.New(rand.NewSource(99))
	streamData := make([][]int64, streams)
	for s := range streamData {
		streamData[s] = make([]int64, perStream)
		for i := range streamData[s] {
			// Values span negatives, zero, and exact boundary points.
			streamData[s][i] = int64(rng.Intn(201)) - 100
		}
	}

	start := time.Now()
	streamHist := make([]*histogramagg.Histogram, streams)
	for s, data := range streamData {
		h, err := histogramagg.NewInt(0, 10, buckets)
		if err != nil {
			panic(err)
		}
		for _, v := range data {
			h.ObserveInt(v)
		}
		streamHist[s] = h
	}

	// Merge streams in shuffled order; result must match forward order.
	order := rng.Perm(streams)
	mergedShuffled, _ := histogramagg.NewInt(0, 10, buckets)
	mergedForward, _ := histogramagg.NewInt(0, 10, buckets)
	for _, j := range order {
		if err := mergedShuffled.Merge(streamHist[j]); err != nil {
			panic(err)
		}
	}
	for _, h := range streamHist {
		if err := mergedForward.Merge(h); err != nil {
			panic(err)
		}
	}
	elapsed := time.Since(start)

	reference, _ := histogramagg.NewInt(0, 10, buckets)
	for _, data := range streamData {
		for _, v := range data {
			reference.ObserveInt(v)
		}
	}

	fmt.Printf("batch time:        %v (limit 40ms)\n", elapsed)
	fmt.Printf("total observations: %d\n", mergedShuffled.Total())
	fmt.Printf("bucket state size:  %d (fixed %d inner + under/overflow)\n",
		len(mergedShuffled.Snapshot()), buckets)
	fmt.Printf("reorder identical:  %v\n",
		fmt.Sprint(mergedShuffled.Snapshot()) == fmt.Sprint(mergedForward.Snapshot()))
	fmt.Printf("zero merge error:   %v\n",
		fmt.Sprint(mergedShuffled.Snapshot()) == fmt.Sprint(reference.Snapshot()))
	fmt.Printf("snapshot:           %v\n", mergedShuffled.Snapshot())
}
