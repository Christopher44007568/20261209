package tp

import (
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"time"
)

type BenchmarkConfig struct {
	Batch             int
	Input             int
	Output            int
	Iters             int
	Sizes             []int
	Link              LinkConfig
	Seed              int64
	RoundoffTolerance float64
	SimulateCommDelay bool
}

func DefaultBenchmarkConfig() BenchmarkConfig {
	return BenchmarkConfig{
		Batch:             256,
		Input:             128,
		Output:            4096,
		Iters:             3,
		Sizes:             []int{900, 1100, 800, 1296},
		Link:              DefaultLinkConfig(),
		Seed:              5008,
		RoundoffTolerance: 1e-9,
		SimulateCommDelay: true,
	}
}

func (c BenchmarkConfig) Partition() (*Partition, error) {
	if c.Batch <= 0 || c.Input <= 0 || c.Output <= 0 || c.Iters <= 0 {
		return nil, fmt.Errorf("tp: benchmark dimensions and iterations must be positive")
	}
	if len(c.Sizes) == 0 {
		sizes, err := DefaultFourWaySizes(c.Output)
		if err != nil {
			return nil, err
		}
		return NewFourWayPartition(sizes)
	}
	if len(c.Sizes) != RankCount {
		return nil, fmt.Errorf("tp: benchmark requires four shard sizes, got %d", len(c.Sizes))
	}
	sum := 0
	for _, size := range c.Sizes {
		if size <= 0 {
			return nil, fmt.Errorf("tp: benchmark shard sizes must be positive")
		}
		sum += size
	}
	if sum != c.Output {
		return nil, fmt.Errorf("tp: shard sizes sum %d does not match output %d", sum, c.Output)
	}
	return NewFourWayPartition(c.Sizes)
}

type CorrectnessReport struct {
	ExactForward      bool    `json:"exact_forward"`
	ExactWeightGrad   bool    `json:"exact_weight_grad"`
	ExactBiasGrad     bool    `json:"exact_bias_grad"`
	ExactInputGrad    bool    `json:"exact_input_grad"`
	MaxNaiveInputDiff float64 `json:"max_naive_input_grad_diff"`
	RoundoffOK        bool    `json:"roundoff_ok"`
	AllExact          bool    `json:"all_exact"`
}

type BenchmarkReport struct {
	Config                BenchmarkConfig   `json:"-"`
	Shape                 Shape             `json:"shape"`
	Partition             *Partition        `json:"partition"`
	Correctness           CorrectnessReport `json:"correctness"`
	OptimizedComm         *CommReport       `json:"optimized_comm"`
	NaiveComm             *CommReport       `json:"naive_comm"`
	CommReduction         float64           `json:"comm_reduction"`
	MeasuredCommReduction float64           `json:"measured_comm_reduction,omitempty"`
	CommGatePass          bool              `json:"comm_gate_pass"`
	Memory                *MemoryReport     `json:"memory"`
	MemoryGatePass        bool              `json:"memory_gate_pass"`
	ComputeWall           time.Duration     `json:"-"`
	ComputeWallMS         float64           `json:"compute_wall_ms"`
	SimulatedCommMS       float64           `json:"simulated_comm_ms,omitempty"`
	Pass                  bool              `json:"pass"`
	Failures              []string          `json:"failures,omitempty"`
}

func randomBenchmarkInputs(cfg BenchmarkConfig, partition *Partition) (x, dy, weight *Matrix, bias []float64) {
	rng := rand.New(rand.NewSource(cfg.Seed))
	weightScale := 1 / math.Sqrt(float64(cfg.Input))
	weight = NewMatrix(cfg.Input, cfg.Output)
	for i := range weight.Data {
		weight.Data[i] = rng.NormFloat64() * weightScale
	}
	bias = make([]float64, cfg.Output)
	for i := range bias {
		bias[i] = rng.NormFloat64() * 0.01
	}
	x = NewMatrix(cfg.Batch, cfg.Input)
	for i := range x.Data {
		x.Data[i] = rng.NormFloat64() * 0.5
	}
	dy = NewMatrix(cfg.Batch, cfg.Output)
	for i := range dy.Data {
		dy.Data[i] = rng.NormFloat64() * 0.1
	}
	_ = partition
	return
}

func naiveSequentialInputGrad(dy, weight *Matrix) *Matrix {
	dx := NewMatrix(dy.Rows, weight.Rows)
	for batch := 0; batch < dy.Rows; batch++ {
		dyBase := batch * dy.Cols
		dxBase := batch * dx.Cols
		for in := 0; in < weight.Rows; in++ {
			wBase := in * weight.Cols
			acc := 0.0
			for out := 0; out < dy.Cols; out++ {
				acc += dy.Data[dyBase+out] * weight.Data[wBase+out]
			}
			dx.Data[dxBase+in] = acc
		}
	}
	return dx
}

func RunBenchmark(cfg BenchmarkConfig) (*BenchmarkReport, error) {
	partition, err := cfg.Partition()
	if err != nil {
		return nil, err
	}
	if err := cfg.Link.Validate(); err != nil {
		return nil, err
	}
	shape := Shape{Batch: cfg.Batch, Input: cfg.Input, Output: cfg.Output}
	x, dy, weight, bias := randomBenchmarkInputs(cfg, partition)

	reference, err := NewSingleProcessLinear(cfg.Input, cfg.Output, partition, weight, bias)
	if err != nil {
		return nil, err
	}
	parallel, err := NewParallelLinear(cfg.Input, cfg.Output, partition, cfg.Link, weight, bias)
	if err != nil {
		return nil, err
	}

	referenceForward, err := reference.Forward(x)
	if err != nil {
		return nil, err
	}
	referenceBackward, err := reference.Backward(x, dy)
	if err != nil {
		return nil, err
	}
	parallelForward, err := parallel.Forward(x)
	if err != nil {
		return nil, err
	}
	parallelBackward, err := parallel.Backward(x, dy)
	if err != nil {
		return nil, err
	}

	correctness := CorrectnessReport{
		ExactForward:    reflect.DeepEqual(referenceForward.Data, parallelForward.Output.Data),
		ExactWeightGrad: reflect.DeepEqual(referenceBackward.WeightGrad.Data, parallelBackward.Grads.WeightGrad.Data),
		ExactBiasGrad:   reflect.DeepEqual(referenceBackward.BiasGrad, parallelBackward.Grads.BiasGrad),
		ExactInputGrad:  reflect.DeepEqual(referenceBackward.InputGrad.Data, parallelBackward.Grads.InputGrad.Data),
	}
	naiveDX := naiveSequentialInputGrad(dy, weight)
	maxDiff, err := MaxAbsDifference(naiveDX, referenceBackward.InputGrad)
	if err != nil {
		return nil, err
	}
	correctness.MaxNaiveInputDiff = maxDiff
	tolerance := cfg.RoundoffTolerance
	if tolerance <= 0 {
		tolerance = 1e-9
	}
	correctness.RoundoffOK = maxDiff <= tolerance
	correctness.AllExact = correctness.ExactForward && correctness.ExactWeightGrad &&
		correctness.ExactBiasGrad && correctness.ExactInputGrad

	optimizedComm := MergeCommReports(parallelForward.Comm, parallelBackward.Comm)
	naiveComm, err := NaiveCommProfile(cfg.Link, shape, partition)
	if err != nil {
		return nil, err
	}
	reduction := CommReduction(optimizedComm, naiveComm)
	memory, err := EstimateMemory(shape, partition)
	if err != nil {
		return nil, err
	}

	start := time.Now()
	for iteration := 0; iteration < cfg.Iters; iteration++ {
		if _, _, _, err := parallel.ForwardBackward(x, dy); err != nil {
			return nil, err
		}
	}
	computeWall := time.Since(start)

	simulatedCommMS := 0.0
	if cfg.SimulateCommDelay {
		measureSleep := func(duration time.Duration) time.Duration {
			start := time.Now()
			time.Sleep(duration)
			return time.Since(start)
		}
		optimizedComm.MeasuredTime = measureSleep(optimizedComm.ModelTime)
		optimizedComm.MeasuredTimeMS = float64(optimizedComm.MeasuredTime.Microseconds()) / 1000.0
		naiveComm.MeasuredTime = measureSleep(naiveComm.ModelTime)
		naiveComm.MeasuredTimeMS = float64(naiveComm.MeasuredTime.Microseconds()) / 1000.0
		simulatedCommMS = optimizedComm.MeasuredTimeMS
	}
	measuredReduction := 0.0
	if cfg.SimulateCommDelay && naiveComm.MeasuredTime > 0 {
		measuredReduction = 1 - float64(optimizedComm.MeasuredTime)/float64(naiveComm.MeasuredTime)
	}

	report := &BenchmarkReport{
		Config: cfg, Shape: shape, Partition: partition,
		Correctness: correctness, OptimizedComm: optimizedComm, NaiveComm: naiveComm,
		CommReduction: reduction, MeasuredCommReduction: measuredReduction, CommGatePass: reduction >= 0.5,
		Memory: memory, MemoryGatePass: memory.WithinBudget,
		ComputeWall: computeWall, ComputeWallMS: float64(computeWall.Microseconds()) / 1000.0,
		SimulatedCommMS: simulatedCommMS,
	}
	if !correctness.AllExact {
		report.Failures = append(report.Failures, "sharded outputs/gradients are not bitwise equal to single-process ordered reference")
	}
	if !correctness.RoundoffOK {
		report.Failures = append(report.Failures, "conventional sequential input-gradient roundoff exceeds tolerance")
	}
	if !report.CommGatePass {
		report.Failures = append(report.Failures, "communication time reduction is below 50%")
	}
	if !report.MemoryGatePass {
		report.Failures = append(report.Failures, "peak per-rank memory exceeds 1.5x single-process budget")
	}
	report.Pass = len(report.Failures) == 0
	return report, nil
}
