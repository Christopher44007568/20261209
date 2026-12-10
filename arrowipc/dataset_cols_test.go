package arrowipc

import (
	"encoding/binary"
	"math"
	"testing"

	"arrowipc/internal/ipcbuild"
)

func int64Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "i64", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 64, Signed: true}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			vals := make([]byte, n*8)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(vals[i*8:], uint64(rowInt64(base+i)))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "i64")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := a.Int64(i); got != rowInt64(base+i) {
					t.Fatalf("i64[%d]=%d want %d", i, got, rowInt64(base+i))
				}
			}
		},
	}
}

func float64Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "f64", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TFloatingPoint, BitWidth: 64}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			vals := make([]byte, n*8)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(vals[i*8:], math.Float64bits(rowFloat64(base+i)))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "f64")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := a.Float64(i); got != rowFloat64(base+i) {
					t.Fatalf("f64[%d]=%v want %v", i, got, rowFloat64(base+i))
				}
			}
		},
	}
}

func boolCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "flag", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TBool}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			values := make([]bool, n)
			for i := 0; i < n; i++ {
				values[i] = rowBool(base + i)
			}
			bb.Buffer(ipcbuild.ValidityBitmap(values))
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "flag")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := a.Bool(i); got != rowBool(base+i) {
					t.Fatalf("flag[%d]=%v want %v", i, got, rowBool(base+i))
				}
			}
		},
	}
}

func utf8Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "text", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TUtf8}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			offsets := make([]byte, (n+1)*4)
			var data []byte
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(offsets[i*4:], uint32(len(data)))
				if !rowNull(base + i) {
					data = append(data, rowString(base+i)...)
				}
			}
			binary.LittleEndian.PutUint32(offsets[n*4:], uint32(len(data)))
			bb.Buffer(offsets)
			bb.Buffer(data)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "text")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := string(a.View(i)); got != rowString(base+i) {
					t.Fatalf("text[%d]=%q want %q", i, got, rowString(base+i))
				}
			}
		},
	}
}

func binaryCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "blob", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TBinary}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			offsets := make([]byte, (n+1)*4)
			var data []byte
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(offsets[i*4:], uint32(len(data)))
				if !rowNull(base + i) {
					data = append(data, rowBytes(base+i)...)
				}
			}
			binary.LittleEndian.PutUint32(offsets[n*4:], uint32(len(data)))
			bb.Buffer(offsets)
			bb.Buffer(data)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "blob")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				want := rowBytes(base + i)
				got := a.View(i)
				if len(got) != len(want) {
					t.Fatalf("blob[%d] len=%d want %d", i, len(got), len(want))
				}
				for j := range want {
					if got[j] != want[j] {
						t.Fatalf("blob[%d][%d]=%x want %x", i, j, got[j], want[j])
					}
				}
			}
		},
	}
}

func fsbCol() colSpec {
	const width = 4
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "fsb4", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TFixedSizeBinary, ByteWidth: width}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			vals := make([]byte, n*width)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(vals[i*width:], uint32(base+i))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "fsb4")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				got := a.View(i)
				want := binary.LittleEndian.Uint32([]byte{byte(base + i), byte((base + i) >> 8), 0, 0})
				_ = want
				if binary.LittleEndian.Uint32(got) != uint32(base+i) {
					t.Fatalf("fsb4[%d]=%x want %d", i, got, base+i)
				}
			}
		},
	}
}
