package pipeline

import (
	"testing"
	"time"
)

func TestReorderingKeepsBatchBinding(t *testing.T) {
	cfg := testConfig(
		tagStage(1),
		slowTagStage(2, 20*time.Millisecond, time.Millisecond),
		tagStage(3),
	)
	cfg.Workers = 8

	p, err := Start(cfg)
	if err != nil {
		t.Fatalf("start: %v", err)
	}

	const batches, size = 8, 20
	for b := BatchID(0); b < batches; b++ {
		if err := p.SubmitBatch(b, payloadsFor(b, size)); err != nil {
			t.Fatalf("submit %d: %v", b, err)
		}
	}
	res := p.Wait()

	if len(res.Outstanding) != 0 {
		t.Fatalf("dangling batches: %v", res.Outstanding)
	}
	if len(res.Output) != batches*size {
		t.Fatalf("output count = %d, want %d", len(res.Output), batches*size)
	}

	// Every output must carry the full stage chain and remain tagged with
	// its original batch/seq, regardless of arrival order.
	for _, env := range res.Output {
		s, _ := env.Payload.(string)
		want := "s3|s2|s1|b" + itoa(int(env.Batch)) + "-r" + itoa(int(env.Seq))
		if s != want {
			t.Fatalf("framing mismatch: got %q want %q (batch %d seq %d)",
				s, want, env.Batch, env.Seq)
		}
	}

	// Per-batch committed counts must be exact.
	for b := BatchID(0); b < batches; b++ {
		if got := res.Committed[b]; got != size {
			t.Fatalf("batch %d committed %d records, want %d", b, got, size)
		}
		if res.States[b] != StateCommitted {
			t.Fatalf("batch %d state = %d, want committed", b, res.States[b])
		}
	}

	// Confirm reordering actually happened: arrival order must differ from
	// strict batch order because odd batches raced past slowed even ones.
	arrival := make([]BatchID, 0, len(res.Output))
	seenOrderChange := false
	prev := BatchID(0)
	for i, env := range res.Output {
		arrival = append(arrival, env.Batch)
		if i > 0 && env.Batch < prev {
			seenOrderChange = true
		}
		prev = env.Batch
	}
	if !seenOrderChange {
		t.Fatalf("expected inter-batch reordering, got %v", arrival[:min(20, len(arrival))])
	}

	// Group arrivals by batch: seqs within each batch must be a complete set.
	seqs := map[BatchID]map[Seq]bool{}
	for _, env := range res.Output {
		if seqs[env.Batch] == nil {
			seqs[env.Batch] = map[Seq]bool{}
		}
		if seqs[env.Batch][env.Seq] {
			t.Fatalf("duplicate output batch %d seq %d", env.Batch, env.Seq)
		}
		seqs[env.Batch][env.Seq] = true
	}
	for b := BatchID(0); b < batches; b++ {
		if len(seqs[b]) != size {
			t.Fatalf("batch %d has %d unique seqs, want %d", b, len(seqs[b]), size)
		}
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	for n > 0 {
		b = append([]byte{byte('0' + n%10)}, b...)
		n /= 10
	}
	return string(b)
}
