package wsasm

import (
	"bytes"
	"fmt"
	"math/rand"
	"testing"
	"unicode/utf8"
)

func TestRandomizedFramesAndChunks(t *testing.T) {
	rng := rand.New(rand.NewSource(29))
	for caseNo := 0; caseNo < 200; caseNo++ {
		numMessages := 1 + rng.Intn(8)
		var want [][]byte
		var stream []byte
		for msgNo := 0; msgNo < numMessages; msgNo++ {
			size := rng.Intn(5000)
			payload := make([]byte, size)
			rng.Read(payload)
			want = append(want, payload)
			op := Binary
			if msgNo%2 == 0 {
				op = Text
				for len(payload) > 0 && !utf8.Valid(payload) {
					payload = payload[:len(payload)-1]
				}
				want[msgNo] = payload
			}
			for pos := 0; pos < len(payload); {
				step := 1 + rng.Intn(700)
				end := pos + step
				if end > len(payload) {
					end = len(payload)
				}
				fragOp := op
				if pos > 0 {
					fragOp = Continuation
				}
				fin := end == len(payload)
				stream = append(stream, mustFrame(t, fragOp, fin, payload[pos:end], true)...)
				pos = end
			}
			if len(payload) == 0 {
				stream = append(stream, mustFrame(t, op, true, nil, true)...)
			}
			if rng.Intn(3) == 0 {
				stream = append(stream, mustFrame(t, Ping, true, []byte{byte(msgNo)}, true)...)
			}
		}

		a := NewAssembler(DefaultConfig())
		pos := 0
		for pos < len(stream) {
			n := 1 + rng.Intn(4096)
			if n > len(stream)-pos {
				n = len(stream) - pos
			}
			if err := a.Feed(stream[pos : pos+n]); err != nil {
				t.Fatalf("case %d at %d: %v", caseNo, pos, err)
			}
			pos += n
		}
		msgs := a.Messages()
		if len(msgs) != len(want) {
			t.Fatalf("case %d: got %d messages, want %d", caseNo, len(msgs), len(want))
		}
		for i := range want {
			if !bytes.Equal(msgs[i].Data, want[i]) {
				t.Fatalf("case %d message %d mismatch: got %d bytes, want %d",
					caseNo, i, len(msgs[i].Data), len(want[i]))
			}
		}
	}
}

func Example_controlFrame() {
	stream, _ := BuildFrame(Ping, true, []byte("hi"))
	a := NewAssembler(DefaultConfig())
	_ = a.Feed(stream)
	control, _ := a.NextControl()
	fmt.Println(control.Opcode, string(control.Data))
	// Output: 9 hi
}
