package pipeline

import (
	"sync"
	"testing"
)

func TestCustomSinkReceivesBoundOutput(t *testing.T) {
	var mu sync.Mutex
	got := map[BatchID][]Seq{}

	cfg := testConfig(tagStage(1), tagStage(2))
	cfg.Sink = func(env Envelope) {
		mu.Lock()
		got[env.Batch] = append(got[env.Batch], env.Seq)
		mu.Unlock()
	}

	p, err := Start(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.SubmitBatch(7, payloadsFor(7, 12)); err != nil {
		t.Fatal(err)
	}
	res := p.Wait()

	// With a custom sink the executor must not also buffer output itself.
	if len(res.Output) != 0 {
		t.Fatalf("expected no buffered output with custom sink, got %d", len(res.Output))
	}
	if res.Committed[7] != 12 {
		t.Fatalf("commit count = %d, want 12", res.Committed[7])
	}
	mu.Lock()
	defer mu.Unlock()
	if len(got[7]) != 12 {
		t.Fatalf("sink received %d records, want 12", len(got[7]))
	}
	seen := map[Seq]bool{}
	for _, s := range got[7] {
		if seen[s] {
			t.Fatalf("duplicate seq %d delivered to sink", s)
		}
		seen[s] = true
	}
}

func TestConfigValidation(t *testing.T) {
	cases := []struct {
		name string
		cfg  Config
	}{
		{"no stages", Config{Workers: 1, BufferSize: 1, MaxInflight: 1, MaxAttempts: 1}},
		{"bad workers", Config{Stages: []Stage{{Process: tagStage(1).Process}}, MaxAttempts: 1}},
		{"bad budget", Config{Stages: []Stage{{Process: tagStage(1).Process}}, Workers: 1, BufferSize: 1, MaxAttempts: 1}},
		{"nil process", Config{Stages: []Stage{{}}, Workers: 1, BufferSize: 1, MaxInflight: 1, MaxAttempts: 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Start(tc.cfg); err == nil {
				t.Fatal("expected validation error")
			}
		})
	}
}
