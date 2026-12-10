package arrowipc

// Deterministic dataset model shared by the golden-file generator and the
// per-column baseline checks. Values are pure functions of the global row
// index, so any batch split or column reordering can be verified exactly.

import (
	"encoding/binary"
	"testing"

	"arrowipc/internal/ipcbuild"
)

const dictSize = 6

func rowNull(globalRow int) bool { return globalRow%5 == 0 }

func rowInt64(globalRow int) int64 { return int64(globalRow)*1_000_003 - 17 }
func rowFloat64(globalRow int) float64 {
	// Deterministic bit pattern so NaN-free equality is exact.
	return float64(globalRow)*0.5 + 0.25
}
func rowBool(globalRow int) bool { return globalRow%2 == 0 }
func rowString(globalRow int) string {
	return string(rune('a'+globalRow%26)) + "-" + itoa(globalRow)
}
func rowBytes(globalRow int) []byte {
	return []byte{byte(globalRow), byte(globalRow >> 8), byte(0xA0 + globalRow%16)}
}

// colSpec binds a schema field to its body emitter and baseline checker.
type colSpec struct {
	field ipcbuild.FieldSpec
	emit  func(bb *ipcbuild.BodyBuilder, base, n int)
	check func(t *testing.T, a *Array, base, n int)
}

func validityBits(base, n int) []bool {
	bits := make([]bool, n)
	for i := 0; i < n; i++ {
		bits[i] = !rowNull(base + i)
	}
	return bits
}

func nullCount(base, n int) int {
	c := 0
	for i := 0; i < n; i++ {
		if rowNull(base + i) {
			c++
		}
	}
	return c
}

func checkValidity(t *testing.T, a *Array, base, n int, name string) {
	t.Helper()
	for i := 0; i < n; i++ {
		if got := a.IsNull(i); got != rowNull(base+i) {
			t.Fatalf("%s[%d] null=%v want %v", name, i, got, rowNull(base+i))
		}
	}
}

func int32Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "i32", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 32, Signed: true}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			vals := make([]byte, n*4)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(vals[i*4:], uint32(int32(rowInt64(base+i))))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "i32")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := a.Int64(i); got != rowInt64(base+i) {
					t.Fatalf("i32[%d]=%d want %d", i, got, rowInt64(base+i))
				}
			}
		},
	}
}
