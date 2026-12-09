package tp

import (
	"fmt"
)

type Gradients struct {
	InputGrad        *Matrix
	WeightGrad       *Matrix
	BiasGrad         []float64
	ShardWeightGrads []*Matrix
	ShardBiasGrads   [][]float64
}

type ForwardResult struct {
	Output *Matrix
	Comm   *CommReport
}

type BackwardResult struct {
	Grads *Gradients
	Comm  *CommReport
}

type LinearPair struct {
	Input     int
	Output    int
	Partition *Partition
	Link      LinkConfig
}

func validateLinearPair(input, output int, partition *Partition) error {
	if input <= 0 || output <= 0 {
		return fmt.Errorf("tp: linear dimensions must be positive, got in=%d out=%d", input, output)
	}
	if partition == nil {
		return fmt.Errorf("tp: partition is required")
	}
	if partition.Total != output || len(partition.Sizes) != RankCount {
		return fmt.Errorf("tp: partition total %d does not match output %d", partition.Total, output)
	}
	return nil
}

func validateWeightBias(input, output int, weight *Matrix, bias []float64) error {
	if err := weight.Validate("weight"); err != nil {
		return err
	}
	if weight.Rows != input || weight.Cols != output {
		return fmt.Errorf("tp: weight shape %dx%d does not match %dx%d", weight.Rows, weight.Cols, input, output)
	}
	if len(bias) != output {
		return fmt.Errorf("tp: bias length %d does not match output %d", len(bias), output)
	}
	return nil
}

func copyColumnShard(matrix *Matrix, segment Segment) *Matrix {
	shard := NewMatrix(matrix.Rows, segment.Size)
	for row := 0; row < matrix.Rows; row++ {
		sourceStart := row*matrix.Cols + segment.Offset
		targetStart := row * segment.Size
		copy(shard.Data[targetStart:targetStart+segment.Size], matrix.Data[sourceStart:sourceStart+segment.Size])
	}
	return shard
}

func copyColumnSlice(values []float64, segment Segment) []float64 {
	return append([]float64(nil), values[segment.Offset:segment.Offset+segment.Size]...)
}

func concatFloatSlices(parts [][]float64) []float64 {
	total := 0
	for _, part := range parts {
		total += len(part)
	}
	out := make([]float64, 0, total)
	for _, part := range parts {
		out = append(out, part...)
	}
	return out
}

// SingleProcessLinear is the deterministic one-process reference. Its backward
// input-gradient block order is identical to the four-rank ordered reduction.
type SingleProcessLinear struct {
	Input     int
	Output    int
	Partition *Partition
	Weight    *Matrix
	Bias      []float64
}

func NewSingleProcessLinear(input, output int, partition *Partition, weight *Matrix, bias []float64) (*SingleProcessLinear, error) {
	if err := validateLinearPair(input, output, partition); err != nil {
		return nil, err
	}
	if err := validateWeightBias(input, output, weight, bias); err != nil {
		return nil, err
	}
	return &SingleProcessLinear{
		Input: input, Output: output, Partition: partition,
		Weight: weight.Clone(), Bias: append([]float64(nil), bias...),
	}, nil
}

func (l *SingleProcessLinear) Forward(x *Matrix) (*Matrix, error) {
	if err := x.Validate("input"); err != nil {
		return nil, err
	}
	if x.Cols != l.Input {
		return nil, fmt.Errorf("tp: input width %d does not match layer input %d", x.Cols, l.Input)
	}
	y := NewMatrix(x.Rows, l.Output)
	MatMulInto(y, x, l.Weight)
	if err := AddBias(y, l.Bias); err != nil {
		return nil, err
	}
	return y, nil
}

func computeDXBlock(dst, dy, weight *Matrix, segment Segment) {
	batch := dy.Rows
	for b := 0; b < batch; b++ {
		dyBase := b * dy.Cols
		dxBase := b * dst.Cols
		for in := 0; in < weight.Rows; in++ {
			wBase := in * weight.Cols
			acc := 0.0
			for out := segment.Offset; out < segment.Offset+segment.Size; out++ {
				acc += dy.Data[dyBase+out] * weight.Data[wBase+out]
			}
			dst.Data[dxBase+in] = acc
		}
	}
}

func (l *SingleProcessLinear) Backward(x, dy *Matrix) (*Gradients, error) {
	if err := x.Validate("input"); err != nil {
		return nil, err
	}
	if err := dy.Validate("upstream gradient"); err != nil {
		return nil, err
	}
	if x.Rows != dy.Rows || x.Cols != l.Input || dy.Cols != l.Output {
		return nil, fmt.Errorf("tp: backward shapes mismatch X=%dx%d dY=%dx%d", x.Rows, x.Cols, dy.Rows, dy.Cols)
	}
	weightGrad, err := MatMulXTransposeDY(x, dy)
	if err != nil {
		return nil, err
	}
	biasGrad, err := BiasGradient(dy)
	if err != nil {
		return nil, err
	}
	inputGrad := NewMatrix(dy.Rows, l.Input)
	for rank := 0; rank < RankCount; rank++ {
		partial := NewMatrix(dy.Rows, l.Input)
		computeDXBlock(partial, dy, l.Weight, l.Partition.Segment(rank))
		if err := inputGrad.AddInto(partial); err != nil {
			return nil, err
		}
	}
	return &Gradients{
		InputGrad:  inputGrad,
		WeightGrad: weightGrad,
		BiasGrad:   biasGrad,
	}, nil
}

// ParallelLinear simulates four uneven tensor-parallel ranks in one process.
// Each rank owns a contiguous output-column weight shard; collectives are
// explicit packed copies plus deterministic communication accounting.
type ParallelLinear struct {
	Input       int
	Output      int
	Partition   *Partition
	Link        LinkConfig
	RankWeights []*Matrix
	RankBiases  [][]float64
}

func NewParallelLinear(input, output int, partition *Partition, link LinkConfig, weight *Matrix, bias []float64) (*ParallelLinear, error) {
	if err := validateLinearPair(input, output, partition); err != nil {
		return nil, err
	}
	if err := link.Validate(); err != nil {
		return nil, err
	}
	if err := validateWeightBias(input, output, weight, bias); err != nil {
		return nil, err
	}
	layer := &ParallelLinear{
		Input: input, Output: output, Partition: partition, Link: link,
		RankWeights: make([]*Matrix, RankCount),
		RankBiases:  make([][]float64, RankCount),
	}
	for rank := 0; rank < RankCount; rank++ {
		segment := partition.Segment(rank)
		layer.RankWeights[rank] = copyColumnShard(weight, segment)
		layer.RankBiases[rank] = copyColumnSlice(bias, segment)
	}
	return layer, nil
}

func (l *ParallelLinear) shape(batch int) Shape {
	return Shape{Batch: batch, Input: l.Input, Output: l.Output}
}

func (l *ParallelLinear) Forward(x *Matrix) (*ForwardResult, error) {
	if err := x.Validate("input"); err != nil {
		return nil, err
	}
	if x.Cols != l.Input {
		return nil, fmt.Errorf("tp: input width %d does not match layer input %d", x.Cols, l.Input)
	}
	localOutputs := make([]*Matrix, RankCount)
	for rank := 0; rank < RankCount; rank++ {
		y, err := MatMul(x, l.RankWeights[rank])
		if err != nil {
			return nil, err
		}
		if err := AddBias(y, l.RankBiases[rank]); err != nil {
			return nil, err
		}
		localOutputs[rank] = y
	}
	output, err := ConcatColumns(localOutputs)
	if err != nil {
		return nil, err
	}
	comm, err := OptimizedForwardCommProfile(l.Link, l.shape(x.Rows), l.Partition)
	if err != nil {
		return nil, err
	}
	return &ForwardResult{Output: output, Comm: comm}, nil
}

func (l *ParallelLinear) scatterDY(dy *Matrix) []*Matrix {
	shards := make([]*Matrix, RankCount)
	for rank := 0; rank < RankCount; rank++ {
		segment := l.Partition.Segment(rank)
		shards[rank] = copyColumnShard(dy, segment)
	}
	return shards
}

func (l *ParallelLinear) Backward(x, dy *Matrix) (*BackwardResult, error) {
	if err := x.Validate("input"); err != nil {
		return nil, err
	}
	if err := dy.Validate("upstream gradient"); err != nil {
		return nil, err
	}
	if x.Rows != dy.Rows || x.Cols != l.Input || dy.Cols != l.Output {
		return nil, fmt.Errorf("tp: backward shapes mismatch X=%dx%d dY=%dx%d", x.Rows, x.Cols, dy.Rows, dy.Cols)
	}
	dyShards := l.scatterDY(dy)
	weightGradShards := make([]*Matrix, RankCount)
	biasGradShards := make([][]float64, RankCount)
	inputGradPartials := make([]*Matrix, RankCount)
	for rank := 0; rank < RankCount; rank++ {
		weightGrad, err := MatMulXTransposeDY(x, dyShards[rank])
		if err != nil {
			return nil, err
		}
		biasGrad, err := BiasGradient(dyShards[rank])
		if err != nil {
			return nil, err
		}
		inputPartial, err := MatMulDYTransposeW(dyShards[rank], l.RankWeights[rank])
		if err != nil {
			return nil, err
		}
		weightGradShards[rank] = weightGrad
		biasGradShards[rank] = biasGrad
		inputGradPartials[rank] = inputPartial
	}
	weightGrad, err := ConcatColumns(weightGradShards)
	if err != nil {
		return nil, err
	}
	biasGrad := concatFloatSlices(biasGradShards)
	inputGrad := NewMatrix(dy.Rows, l.Input)
	for _, partial := range inputGradPartials {
		if err := inputGrad.AddInto(partial); err != nil {
			return nil, err
		}
	}
	comm, err := OptimizedBackwardCommProfile(l.Link, l.shape(dy.Rows), l.Partition)
	if err != nil {
		return nil, err
	}
	return &BackwardResult{
		Grads: &Gradients{
			InputGrad:        inputGrad,
			WeightGrad:       weightGrad,
			BiasGrad:         biasGrad,
			ShardWeightGrads: weightGradShards,
			ShardBiasGrads:   biasGradShards,
		},
		Comm: comm,
	}, nil
}

func (l *ParallelLinear) ForwardBackward(x, dy *Matrix) (*ForwardResult, *BackwardResult, *CommReport, error) {
	forward, err := l.Forward(x)
	if err != nil {
		return nil, nil, nil, err
	}
	backward, err := l.Backward(x, dy)
	if err != nil {
		return forward, nil, nil, err
	}
	return forward, backward, MergeCommReports(forward.Comm, backward.Comm), nil
}
