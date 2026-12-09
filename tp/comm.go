package tp

import (
	"fmt"
	"time"
)

// LinkConfig is a deterministic network cost model for the four in-process
// ranks. It keeps communication benchmarks reproducible on machines without
// four physical GPUs or a real MPI runtime.
type LinkConfig struct {
	BandwidthBytesPerSecond float64
	Latency                 time.Duration
}

func DefaultLinkConfig() LinkConfig {
	return LinkConfig{
		BandwidthBytesPerSecond: 2_000_000_000,
		Latency:                 20 * time.Microsecond,
	}
}

func (l LinkConfig) Validate() error {
	if l.BandwidthBytesPerSecond <= 0 {
		return fmt.Errorf("tp: network bandwidth must be positive")
	}
	if l.Latency < 0 {
		return fmt.Errorf("tp: network latency cannot be negative")
	}
	return nil
}

func (l LinkConfig) transferTime(bytes int64) time.Duration {
	return time.Duration(float64(bytes) / l.BandwidthBytesPerSecond * float64(time.Second))
}

func (l LinkConfig) roundTrip(bytes int64, rounds int) time.Duration {
	if rounds <= 0 {
		rounds = 1
	}
	return l.Latency*time.Duration(rounds) + l.transferTime(bytes)
}

type CommPhase struct {
	Name        string        `json:"name"`
	Strategy    string        `json:"strategy"`
	Bytes       int64         `json:"bytes"`
	Rounds      int           `json:"rounds"`
	ModelTime   time.Duration `json:"-"`
	ModelTimeMS float64       `json:"model_time_ms"`
}

type CommReport struct {
	Phases         []CommPhase   `json:"phases"`
	Bytes          int64         `json:"bytes"`
	Rounds         int           `json:"rounds"`
	ModelTime      time.Duration `json:"-"`
	TimeMS         float64       `json:"model_time_ms"`
	Link           LinkConfig    `json:"-"`
	MeasuredTime   time.Duration `json:"-"`
	MeasuredTimeMS float64       `json:"measured_time_ms,omitempty"`
}

func (r *CommReport) add(link LinkConfig, name, strategy string, bytes int64, rounds int) {
	if rounds <= 0 {
		rounds = 1
	}
	phaseTime := link.roundTrip(bytes, rounds)
	phase := CommPhase{
		Name:        name,
		Strategy:    strategy,
		Bytes:       bytes,
		Rounds:      rounds,
		ModelTime:   phaseTime,
		ModelTimeMS: float64(phaseTime.Microseconds()) / 1000.0,
	}
	r.Phases = append(r.Phases, phase)
	r.Bytes += bytes
	r.Rounds += rounds
	r.ModelTime += phaseTime
	r.TimeMS = float64(r.ModelTime.Microseconds()) / 1000.0
}

type Shape struct {
	Batch  int
	Input  int
	Output int
}

func (s Shape) Validate() error {
	if s.Batch <= 0 || s.Input <= 0 || s.Output <= 0 {
		return fmt.Errorf("tp: shape dimensions must be positive, got batch=%d input=%d output=%d", s.Batch, s.Input, s.Output)
	}
	return nil
}

func (s Shape) OutputBytes() int64 {
	return int64(s.Batch) * int64(s.Output) * 8
}

func (s Shape) InputGradBytes() int64 {
	return int64(s.Batch) * int64(s.Input) * 8
}

func (s Shape) WeightBytes() int64 {
	return int64(s.Input) * int64(s.Output) * 8
}

func validateCommInputs(link LinkConfig, shape Shape, partition *Partition) error {
	if err := link.Validate(); err != nil {
		return err
	}
	if err := shape.Validate(); err != nil {
		return err
	}
	if partition == nil || len(partition.Sizes) != RankCount || partition.Total != shape.Output {
		return fmt.Errorf("tp: partition does not match output width %d", shape.Output)
	}
	return nil
}

func MergeCommReports(reports ...*CommReport) *CommReport {
	merged := &CommReport{}
	for _, report := range reports {
		if report == nil {
			continue
		}
		merged.Link = report.Link
		merged.Phases = append(merged.Phases, report.Phases...)
		merged.Bytes += report.Bytes
		merged.Rounds += report.Rounds
		merged.ModelTime += report.ModelTime
	}
	merged.TimeMS = float64(merged.ModelTime.Microseconds()) / 1000.0
	return merged
}

func OptimizedForwardCommProfile(link LinkConfig, shape Shape, partition *Partition) (*CommReport, error) {
	if err := validateCommInputs(link, shape, partition); err != nil {
		return nil, err
	}
	report := &CommReport{Link: link}
	report.add(link, "gather_forward_output", "packed_variable_segments", shape.OutputBytes(), 1)
	return report, nil
}

func OptimizedBackwardCommProfile(link LinkConfig, shape Shape, partition *Partition) (*CommReport, error) {
	if err := validateCommInputs(link, shape, partition); err != nil {
		return nil, err
	}
	report := &CommReport{Link: link}
	report.add(link, "scatter_upstream_grad", "packed_variable_segments", shape.OutputBytes(), 1)

	dxBytes := shape.InputGradBytes()
	chunkBytes := dxBytes / RankCount
	ringBytes := int64(2*(RankCount-1)) * chunkBytes
	ringRounds := 2 * (RankCount - 1)
	report.add(link, "allreduce_input_grad", "ring_sum", ringBytes, ringRounds)
	return report, nil
}

// OptimizedCommProfile models end-to-end forward and backward communication.
func OptimizedCommProfile(link LinkConfig, shape Shape, partition *Partition) (*CommReport, error) {
	forward, err := OptimizedForwardCommProfile(link, shape, partition)
	if err != nil {
		return nil, err
	}
	backward, err := OptimizedBackwardCommProfile(link, shape, partition)
	if err != nil {
		return nil, err
	}
	return MergeCommReports(forward, backward), nil
}

// NaiveCommProfile models the straightforward baseline: padding every shard
// to the widest rank, broadcasting full upstream gradients, and using a
// root gather/sum/broadcast all-reduce instead of a ring.
func NaiveCommProfile(link LinkConfig, shape Shape, partition *Partition) (*CommReport, error) {
	if err := link.Validate(); err != nil {
		return nil, err
	}
	if err := shape.Validate(); err != nil {
		return nil, err
	}
	if partition == nil || len(partition.Sizes) != RankCount || partition.Total != shape.Output {
		return nil, fmt.Errorf("tp: partition does not match output width %d", shape.Output)
	}
	maxWidth := partition.MaxSize()
	report := &CommReport{Link: link}

	fullDYBytes := shape.OutputBytes()
	report.add(link, "broadcast_upstream_grad", "full_tensor_to_each_rank", int64(RankCount-1)*fullDYBytes, RankCount-1)

	paddedOutputBytes := int64(RankCount) * int64(shape.Batch) * int64(maxWidth) * 8
	report.add(link, "gather_forward_output_padded", "fixed_width_padding", paddedOutputBytes, 1)
	report.add(link, "broadcast_forward_output", "full_result_to_each_rank", int64(RankCount-1)*shape.OutputBytes(), RankCount-1)

	dxBytes := shape.InputGradBytes()
	report.add(link, "allreduce_input_grad_root", "gather_sum_broadcast", int64(2*(RankCount-1))*dxBytes, 2*(RankCount-1))
	return report, nil
}

func CommReduction(optimized, naive *CommReport) float64 {
	if naive == nil || naive.ModelTime <= 0 || optimized == nil {
		return 0
	}
	return 1 - float64(optimized.ModelTime)/float64(naive.ModelTime)
}
