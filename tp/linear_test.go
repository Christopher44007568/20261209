package tp

import (
	"math/rand"
	"reflect"
	"testing"
)

type linearCase struct {
	name   string
	batch  int
	input  int
	output int
	sizes  []int
}

func newTestLinearInputs(t *testing.T, tc linearCase) (x, dy, weight *Matrix, bias []float64) {
	t.Helper()
	rng := rand.New(rand.NewSource(int64(tc.batch*100003 + tc.input*97 + tc.output)))
	weight = NewMatrix(tc.input, tc.output)
	for i := range weight.Data {
		weight.Data[i] = rng.Float64()*0.4 - 0.2
	}
	bias = make([]float64, tc.output)
	for i := range bias {
		bias[i] = rng.Float64()*0.04 - 0.02
	}
	x = NewMatrix(tc.batch, tc.input)
	for i := range x.Data {
		x.Data[i] = rng.Float64()*0.8 - 0.4
	}
	dy = NewMatrix(tc.batch, tc.output)
	for i := range dy.Data {
		dy.Data[i] = rng.Float64()*0.2 - 0.1
	}
	return x, dy, weight, bias
}

func TestForwardBackwardMatchesSingleProcess(t *testing.T) {
	cases := []linearCase{
		{name: "small-uneven", batch: 3, input: 7, output: 13, sizes: []int{2, 5, 1, 5}},
		{name: "canonical-small", batch: 4, input: 16, output: 64, sizes: []int{12, 20, 8, 24}},
		{name: "odd-widths", batch: 5, input: 13, output: 31, sizes: []int{7, 9, 4, 11}},
		{name: "skewed-shards", batch: 2, input: 5, output: 20, sizes: []int{1, 2, 3, 14}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			partition, err := NewFourWayPartition(tc.sizes)
			if err != nil {
				t.Fatal(err)
			}
			x, dy, weight, bias := newTestLinearInputs(t, tc)
			reference, err := NewSingleProcessLinear(tc.input, tc.output, partition, weight, bias)
			if err != nil {
				t.Fatal(err)
			}
			parallel, err := NewParallelLinear(tc.input, tc.output, partition, DefaultLinkConfig(), weight, bias)
			if err != nil {
				t.Fatal(err)
			}

			refForward, err := reference.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			parForward, err := parallel.Forward(x)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(refForward.Data, parForward.Output.Data) {
				diff, _ := MaxAbsDifference(refForward, parForward.Output)
				t.Fatalf("forward mismatch: max diff %v", diff)
			}

			refBackward, err := reference.Backward(x, dy)
			if err != nil {
				t.Fatal(err)
			}
			parBackward, err := parallel.Backward(x, dy)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(refBackward.WeightGrad.Data, parBackward.Grads.WeightGrad.Data) {
				diff, _ := MaxAbsDifference(refBackward.WeightGrad, parBackward.Grads.WeightGrad)
				t.Fatalf("weight gradient mismatch: max diff %v", diff)
			}
			if !reflect.DeepEqual(refBackward.BiasGrad, parBackward.Grads.BiasGrad) {
				t.Fatalf("bias gradient mismatch: ref=%v par=%v", refBackward.BiasGrad, parBackward.Grads.BiasGrad)
			}
			if !reflect.DeepEqual(refBackward.InputGrad.Data, parBackward.Grads.InputGrad.Data) {
				diff, _ := MaxAbsDifference(refBackward.InputGrad, parBackward.Grads.InputGrad)
				t.Fatalf("input gradient mismatch: max diff %v", diff)
			}
			if len(parBackward.Grads.ShardWeightGrads) != RankCount || len(parBackward.Grads.ShardBiasGrads) != RankCount {
				t.Fatalf("expected four sharded gradients, got %d weight / %d bias",
					len(parBackward.Grads.ShardWeightGrads), len(parBackward.Grads.ShardBiasGrads))
			}
		})
	}
}

func TestConventionalSequentialDXRemainsAtRoundoff(t *testing.T) {
	tc := linearCase{name: "roundoff", batch: 8, input: 32, output: 128, sizes: []int{28, 36, 20, 44}}
	partition, err := NewFourWayPartition(tc.sizes)
	if err != nil {
		t.Fatal(err)
	}
	x, dy, weight, _ := newTestLinearInputs(t, tc)
	reference, err := NewSingleProcessLinear(tc.input, tc.output, partition, weight, make([]float64, tc.output))
	if err != nil {
		t.Fatal(err)
	}
	backward, err := reference.Backward(x, dy)
	if err != nil {
		t.Fatal(err)
	}
	sequential := naiveSequentialInputGrad(dy, weight)
	diff, err := MaxAbsDifference(sequential, backward.InputGrad)
	if err != nil {
		t.Fatal(err)
	}
	if diff > 1e-10 {
		t.Fatalf("block-order dX differs from sequential reference by %.3e", diff)
	}
}

func TestLinearRejectsInvalidShapes(t *testing.T) {
	partition, err := NewFourWayPartition([]int{4, 4, 4, 4})
	if err != nil {
		t.Fatal(err)
	}
	weight := NewMatrix(3, 16)
	bias := make([]float64, 16)
	if _, err := NewParallelLinear(4, 16, partition, DefaultLinkConfig(), weight, bias); err == nil {
		t.Fatal("expected weight input-width validation error")
	}

	weight = NewMatrix(4, 16)
	layer, err := NewParallelLinear(4, 16, partition, DefaultLinkConfig(), weight, bias)
	if err != nil {
		t.Fatal(err)
	}
	badX := NewMatrix(2, 5)
	if _, err := layer.Forward(badX); err == nil {
		t.Fatal("expected forward input width error")
	}
	x := NewMatrix(2, 4)
	goodY := NewMatrix(2, 16)
	badDY := NewMatrix(3, 16)
	if _, err := layer.Backward(x, badDY); err == nil {
		t.Fatal("expected backward batch mismatch error")
	}
	if _, err := layer.Backward(x, goodY); err != nil {
		t.Fatalf("valid backward failed: %v", err)
	}
}
