package tp

import (
	"reflect"
	"testing"
)

const float64Epsilon = 2.220446049250313e-16

func TestMatMulKnownValues(t *testing.T) {
	a := MatrixFromDataMust(2, 2, []float64{1, 2, 3, 4})
	b := MatrixFromDataMust(2, 2, []float64{5, 6, 7, 8})
	got, err := MatMul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{19, 22, 43, 50}
	if !reflect.DeepEqual(got.Data, want) {
		t.Fatalf("matmul = %v, want %v", got.Data, want)
	}
}

func MatrixFromDataMust(rows, cols int, data []float64) *Matrix {
	m, err := MatrixFromData(rows, cols, data)
	if err != nil {
		panic(err)
	}
	return m
}

func TestConcatColumnsAndDifference(t *testing.T) {
	first := MatrixFromDataMust(2, 2, []float64{1, 2, 3, 4})
	second := MatrixFromDataMust(2, 3, []float64{5, 6, 7, 8, 9, 10})
	merged, err := ConcatColumns([]*Matrix{first, second})
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 2, 5, 6, 7, 3, 4, 8, 9, 10}
	if !reflect.DeepEqual(merged.Data, want) {
		t.Fatalf("concat = %v, want %v", merged.Data, want)
	}
	diff, err := MaxAbsDifference(merged, merged)
	if err != nil || diff != 0 {
		t.Fatalf("zero difference check failed: diff=%v err=%v", diff, err)
	}
}

func TestMatMulRejectsMismatch(t *testing.T) {
	a := NewMatrix(2, 3)
	b := NewMatrix(4, 2)
	if _, err := MatMul(a, b); err == nil {
		t.Fatal("expected shape mismatch error")
	}
}

func TestMaxAbsDifferenceReportsRoundoff(t *testing.T) {
	a := MatrixFromDataMust(1, 2, []float64{1, 2})
	b := MatrixFromDataMust(1, 2, []float64{1 + float64Epsilon, 2})
	diff, err := MaxAbsDifference(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if diff != float64Epsilon {
		t.Fatalf("diff = %v, want %v", diff, float64Epsilon)
	}
}
