package main

import (
	"fmt"
	"sync"
	"time"

	"topk"
)

func main() {
	tr, err := topk.New(topk.Config{
		K:           3,
		WindowSize:  10 * time.Second,
		PaneWidth:   time.Second,
		MaxLateness: time.Second,
	})
	if err != nil {
		panic(err)
	}

	base := time.Unix(1_700_000_000, 0)
	stream := []struct {
		ts  time.Duration
		key string
	}{
		{0, "login"}, {1, "login"}, {2, "login"},
		{1, "click"}, {2, "click"},
		{3, "view"}, {4, "view"},
		{4, "late-view"},
		{14, "login"},
	}

	fmt.Println("== sequential event-time stream ==")
	for _, ev := range stream {
		ok := tr.Add(base.Add(ev.ts), ev.key)
		fmt.Printf("add %-9s @%02ds accepted=%v\n", ev.key, int(ev.ts.Seconds()), ok)
	}
	printTop(tr)
	fmt.Printf("state: %+v\n\n", tr.Snapshot())

	fmt.Println("== concurrent writers ==")
	var wg sync.WaitGroup
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				tr.Add(base.Add(15*time.Second+time.Duration(i)*10*time.Millisecond),
					[]string{"login", "click", "view"}[i%3])
			}
		}(w)
	}
	wg.Wait()
	printTop(tr)
}

func printTop(tr *topk.Tracker) {
	fmt.Println("top-K:")
	for i, item := range tr.TopK() {
		fmt.Printf("  %d. %-9s %d\n", i+1, item.Key, item.Count)
	}
}
