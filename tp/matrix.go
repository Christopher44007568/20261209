package tp

import (
	"fmt"
	"math"
)

// Matrix is a dense row-major float64 matrix.
type Matrix struct {
	Rows int
	Cols int
	Data []float64
}

func NewMatrix(rows, cols int) *Matrix {
	if rows < 0 || cols < 0 {
		panic(fmt.Sprintf("tp: negative matrix dimensions %dx%d", rows, cols))
	}
	return &Matrix{Rows: rows, Cols: cols, Data: make([]float64, rows*cols)}
}

func MatrixFromData(rows, cols int, data []float64) (*Matrix, error) {
	if rows < 0 || cols < 0 {
		return nil, fmt.Errorf("tp: negative matrix dimensions %dx%d", rows, cols)
	}
	if len(data) != rows*cols {
		return nil, fmt.Errorf("tp: matrix data length %d does not match %dx%d", len(data), rows, cols)
	}
	copied := append([]float64(nil), data...)
	return &Matrix{Rows: rows, Cols: cols, Data: copied}, nil
}

func (m *Matrix) At(row, col int) float64 {
	return m.Data[row*m.Cols+col]
}

func (m *Matrix) Set(row, col int, value float64) {
	m.Data[row*m.Cols+col] = value
}

func (m *Matrix) Clone() *Matrix {
	return &Matrix{Rows: m.Rows, Cols: m.Cols, Data: append([]float64(nil), m.Data...)}
}

func (m *Matrix) Validate(name string) error {
	if m == nil {
		return fmt.Errorf("tp: %s is nil", name)
	}
	if m.Rows <= 0 || m.Cols <= 0 {
		return fmt.Errorf("tp: %s has invalid dimensions %dx%d", name, m.Rows, m.Cols)
	}
	if len(m.Data) != m.Rows*m.Cols {
		return fmt.Errorf("tp: %s data length %d does not match %dx%d", name, len(m.Data), m.Rows, m.Cols)
	}
	return nil
}

func (m *Matrix) AddInto(other *Matrix) error {
	if err := m.Validate("destination"); err != nil {
		return err
	}
	if err := other.Validate("addend"); err != nil {
		return err
	}
	if m.Rows != other.Rows || m.Cols != other.Cols {
		return fmt.Errorf("tp: add shape mismatch %dx%d vs %dx%d", m.Rows, m.Cols, other.Rows, other.Cols)
	}
	for i := range m.Data {
		m.Data[i] += other.Data[i]
	}
	return nil
}

// MatMul computes C = A * B. The accumulation order is fixed by the
// outer-batch / inner-reduction / contiguous-output loop below so sharded and
// single-process paths evaluate the same column with the same operation order.
func MatMul(a, b *Matrix) (*Matrix, error) {
	if err := a.Validate("A"); err != nil {
		return nil, err
	}
	if err := b.Validate("B"); err != nil {
		return nil, err
	}
	if a.Cols != b.Rows {
		return nil, fmt.Errorf("tp: matmul shape mismatch %dx%d * %dx%d", a.Rows, a.Cols, b.Rows, b.Cols)
	}
	c := NewMatrix(a.Rows, b.Cols)
	MatMulInto(c, a, b)
	return c, nil
}

func MatMulInto(c, a, b *Matrix) {
	for row := 0; row < a.Rows; row++ {
		cBase := row * c.Cols
		aBase := row * a.Cols
		for k := 0; k < a.Cols; k++ {
			scale := a.Data[aBase+k]
			if scale == 0 {
				continue
			}
			bBase := k * b.Cols
			for col := 0; col < b.Cols; col++ {
				c.Data[cBase+col] += scale * b.Data[bBase+col]
			}
		}
	}
}

// MatMulXTransposeDY computes dW = X^T * dY for row-major X [B,K] and
// dY [B,O]. Updates for each weight-gradient element happen in batch order.
func MatMulXTransposeDY(x, dy *Matrix) (*Matrix, error) {
	if err := x.Validate("X"); err != nil {
		return nil, err
	}
	if err := dy.Validate("dY"); err != nil {
		return nil, err
	}
	if x.Rows != dy.Rows {
		return nil, fmt.Errorf("tp: backward batch mismatch X rows %d, dY rows %d", x.Rows, dy.Rows)
	}
	dw := NewMatrix(x.Cols, dy.Cols)
	for batch := 0; batch < x.Rows; batch++ {
		xBase := batch * x.Cols
		dyBase := batch * dy.Cols
		for in := 0; in < x.Cols; in++ {
			scale := x.Data[xBase+in]
			if scale == 0 {
				continue
			}
			dwBase := in * dy.Cols
			for out := 0; out < dy.Cols; out++ {
				dw.Data[dwBase+out] += scale * dy.Data[dyBase+out]
			}
		}
	}
	return dw, nil
}

// MatMulDYTransposeW computes dX = dY * W^T for contiguous output shards.
// Each element uses one accumulator and the shard-local output order.
func MatMulDYTransposeW(dy, w *Matrix) (*Matrix, error) {
	if err := dy.Validate("dY"); err != nil {
		return nil, err
	}
	if err := w.Validate("W"); err != nil {
		return nil, err
	}
	if dy.Cols != w.Cols {
		return nil, fmt.Errorf("tp: dY/W output-width mismatch %d vs %d", dy.Cols, w.Cols)
	}
	dx := NewMatrix(dy.Rows, w.Rows)
	for batch := 0; batch < dy.Rows; batch++ {
		dyBase := batch * dy.Cols
		dxBase := batch * dx.Cols
		for in := 0; in < w.Rows; in++ {
			wBase := in * w.Cols
			acc := 0.0
			for out := 0; out < w.Cols; out++ {
				acc += dy.Data[dyBase+out] * w.Data[wBase+out]
			}
			dx.Data[dxBase+in] = acc
		}
	}
	return dx, nil
}

func AddBias(y *Matrix, bias []float64) error {
	if err := y.Validate("Y"); err != nil {
		return err
	}
	if len(bias) != y.Cols {
		return fmt.Errorf("tp: bias length %d does not match output width %d", len(bias), y.Cols)
	}
	for row := 0; row < y.Rows; row++ {
		base := row * y.Cols
		for col := range bias {
			y.Data[base+col] += bias[col]
		}
	}
	return nil
}

func BiasGradient(dy *Matrix) ([]float64, error) {
	if err := dy.Validate("dY"); err != nil {
		return nil, err
	}
	bias := make([]float64, dy.Cols)
	for row := 0; row < dy.Rows; row++ {
		base := row * dy.Cols
		for col := 0; col < dy.Cols; col++ {
			bias[col] += dy.Data[base+col]
		}
	}
	return bias, nil
}

func MaxAbsDifference(a, b *Matrix) (float64, error) {
	if err := a.Validate("A"); err != nil {
		return 0, err
	}
	if err := b.Validate("B"); err != nil {
		return 0, err
	}
	if a.Rows != b.Rows || a.Cols != b.Cols {
		return 0, fmt.Errorf("tp: comparison shape mismatch %dx%d vs %dx%d", a.Rows, a.Cols, b.Rows, b.Cols)
	}
	maxDiff := 0.0
	for i := range a.Data {
		maxDiff = math.Max(maxDiff, math.Abs(a.Data[i]-b.Data[i]))
	}
	return maxDiff, nil
}

func MaxAbsSliceDifference(a, b []float64) float64 {
	maxDiff := 0.0
	for i := range a {
		maxDiff = math.Max(maxDiff, math.Abs(a[i]-b[i]))
	}
	return maxDiff
}

func ConcatColumns(parts []*Matrix) (*Matrix, error) {
	if len(parts) == 0 {
		return nil, fmt.Errorf("tp: no matrix parts to concatenate")
	}
	rows := parts[0].Rows
	totalCols := 0
	for i, part := range parts {
		if err := part.Validate(fmt.Sprintf("part[%d]", i)); err != nil {
			return nil, err
		}
		if part.Rows != rows {
			return nil, fmt.Errorf("tp: concatenated row mismatch at part %d", i)
		}
		totalCols += part.Cols
	}
	out := NewMatrix(rows, totalCols)
	offset := 0
	for _, part := range parts {
		for row := 0; row < rows; row++ {
			src := row * part.Cols
			dst := row*totalCols + offset
			copy(out.Data[dst:dst+part.Cols], part.Data[src:src+part.Cols])
		}
		offset += part.Cols
	}
	return out, nil
}
