package arrowipc

// Coverage for the remaining supported logical type families: temporal,
// decimal, large variable-width, and the null type.

import (
	"bytes"
	"encoding/binary"
	"testing"

	"arrowipc/internal/ipcbuild"
)

func TestExtraTypes(t *testing.T) {
	specs := []colSpec{
		timestampCol(), durationCol(), dateMilliCol(),
		decimal128Col(), largeUtf8Col(), nullTypedCol(),
	}
	stream := buildStream(specs, []int{0, 5, 3})
	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatalf("NewStreamReader: %v", err)
	}
	base := 0
	for _, wantRows := range []int{0, 5, 3} {
		batch, err := r.Next()
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if batch.Rows != wantRows {
			t.Fatalf("rows=%d want %d", batch.Rows, wantRows)
		}
		verifyBatch(t, specs, batch, base)
		base += wantRows
	}
}

func timestampCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "ts", Nullable: true, Type: ipcbuild.TypeSpec{
			Kind: ipcbuild.TTimestamp, Unit: 2, Timezone: "UTC"}}, // microsecond
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			vals := make([]byte, n*8)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(vals[i*8:], uint64(rowInt64(base+i)*1000))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "ts")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				want := rowInt64(base+i) * 1000
				if got := a.Int64(i); got != want {
					t.Fatalf("ts[%d]=%d want %d", i, got, want)
				}
			}
		},
	}
}

func durationCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "dur", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TDuration, Unit: 1}}, // ms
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
			checkValidity(t, a, base, n, "dur")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := a.Int64(i); got != rowInt64(base+i) {
					t.Fatalf("dur[%d]=%d", i, got)
				}
			}
		},
	}
}

func dateMilliCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "daten", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TDate, Unit: 1}}, // 64-bit ms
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
			checkValidity(t, a, base, n, "daten")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := a.Int64(i); got != rowInt64(base+i) {
					t.Fatalf("daten[%d]=%d", i, got)
				}
			}
		},
	}
}

func decimal128Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "dec", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TDecimal, Precision: 20, Scale: 4}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			vals := make([]byte, n*16)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(vals[i*16:], uint64(rowInt64(base+i)))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "dec")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				raw := a.Decimal(i)
				lo := binary.LittleEndian.Uint64(raw)
				if int64(lo) != rowInt64(base+i) {
					t.Fatalf("dec[%d]=%d", i, int64(lo))
				}
			}
		},
	}
}

func largeUtf8Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "ltext", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TLargeUtf8}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			offsets := make([]byte, (n+1)*8)
			var data []byte
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(offsets[i*8:], uint64(len(data)))
				if !rowNull(base + i) {
					data = append(data, rowString(base+i)...)
				}
			}
			binary.LittleEndian.PutUint64(offsets[n*8:], uint64(len(data)))
			bb.Buffer(offsets)
			bb.Buffer(data)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "ltext")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := string(a.View(i)); got != rowString(base+i) {
					t.Fatalf("ltext[%d]=%q want %q", i, got, rowString(base+i))
				}
			}
		},
	}
}

func nullTypedCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "nothing", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TNull}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			// Null type: node only, no validity or value buffers.
			bb.Node(int64(n), int64(n))
		},
		check: func(t *testing.T, a *Array, base, n int) {
			if a.Length != n {
				t.Fatalf("nothing length=%d want %d", a.Length, n)
			}
			for i := 0; i < n; i++ {
				if !a.IsNull(i) {
					t.Fatalf("nothing[%d] should be null", i)
				}
			}
		},
	}
}
