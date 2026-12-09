package tp

import "testing"

func TestDefaultFourWayPartitionCanonical4096(t *testing.T) {
	partition, err := NewDefaultFourWayPartition(4096)
	if err != nil {
		t.Fatal(err)
	}
	wantSizes := []int{900, 1100, 800, 1296}
	if got := partition.Sizes; !equalInts(got, wantSizes) {
		t.Fatalf("sizes = %v, want %v", got, wantSizes)
	}
	wantOffsets := []int{0, 900, 2000, 2800}
	if got := partition.Offsets; !equalInts(got, wantOffsets) {
		t.Fatalf("offsets = %v, want %v", got, wantOffsets)
	}
	if partition.Total != 4096 || !partition.Uneven() {
		t.Fatalf("unexpected partition total=%d uneven=%v", partition.Total, partition.Uneven())
	}
}

func TestDefaultFourWaySizesAllPositiveAndSum(t *testing.T) {
	for _, total := range []int{4, 5, 7, 16, 64, 1024, 4096} {
		sizes, err := DefaultFourWaySizes(total)
		if err != nil {
			t.Fatalf("total %d: %v", total, err)
		}
		sum := 0
		for _, size := range sizes {
			if size <= 0 {
				t.Fatalf("total %d produced non-positive size %v", total, sizes)
			}
			sum += size
		}
		if sum != total {
			t.Fatalf("total %d: sizes %v sum %d", total, sizes, sum)
		}
	}
}

func TestNewFourWayPartitionRejectsInvalid(t *testing.T) {
	if _, err := NewFourWayPartition([]int{1, 2, 3}); err == nil {
		t.Fatal("expected three-shard rejection")
	}
	if _, err := NewFourWayPartition([]int{1, 2, 0, 4}); err == nil {
		t.Fatal("expected zero-size rejection")
	}
	if _, err := NewDefaultFourWayPartition(3); err == nil {
		t.Fatal("expected output smaller than four ranks rejection")
	}
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
