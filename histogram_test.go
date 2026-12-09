package histogramagg

import (
	"math"
	"testing"
)

func TestIntBoundaryPoints(t *testing.T) {
	h, err := NewInt(0, 10, 3)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range []int64{0, 9, 10, 19, 20, 29, 30, -1, -10, -11} {
		h.ObserveInt(v)
	}
	got := h.Snapshot()
	want := []uint64{
		3, // underflow: -1, -10 (floor = -1), -11 (floor = -2)
		2, // [0,10): 0, 9
		2, // 10, 19
		2, // 20, 29
		1, // 30
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("bucket %d: got %d want %d (snapshot %v)", i, got[i], want[i], got)
		}
	}
}

func TestNegativeFloorMapping(t *testing.T) {
	h, _ := NewInt(-20, 10, 4) // buckets [-20,-10) [-10,0) [0,10) [10,20)
	cases := map[int64]int{
		-20: 0, -11: 0,
		-10: 1, -1: 1,
		0: 2, 9: 2,
		10: 3, 19: 3,
		-21: -1, // underflow
		20:  4,  // overflow
	}
	for v, wantInner := range cases {
		idx := h.intIndex(v)
		wantIdx := wantInner + 1
		if idx != wantIdx {
			t.Errorf("value %d: stored index %d, want %d", v, idx, wantIdx)
		}
	}
}

func TestFloatBoundaryAndSpecialValues(t *testing.T) {
	h, _ := New(0.0, 1.0, 3) // [0,1) [1,2) [2,3)
	for _, v := range []float64{0.0, 1.0, 2.0, 3.0, -0.5, 2.999999} {
		if err := h.Observe(v); err != nil {
			t.Fatal(err)
		}
	}
	if err := h.Observe(math.NaN()); err != ErrNaN {
		t.Fatalf("NaN: got %v want ErrNaN", err)
	}
	if err := h.Observe(math.Inf(1)); err != nil {
		t.Fatal(err)
	}
	if err := h.Observe(math.Inf(-1)); err != nil {
		t.Fatal(err)
	}
	got := h.Snapshot()
	want := []uint64{
		2, // underflow: -0.5, -Inf
		1, // [0,1): 0.0
		1, // [1,2): 1.0
		2, // [2,3): 2.0, 2.999999
		2, // overflow: 3.0, +Inf
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("bucket %d: got %d want %d (%v)", i, got[i], want[i], got)
		}
	}
}
