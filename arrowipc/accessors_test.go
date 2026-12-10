package arrowipc

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"arrowipc/internal/ipcbuild"
)

func uint16Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "u16", Nullable: false,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 16, Signed: false}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), 0)
			bb.Buffer(ipcbuild.ValidityBitmap(allValid(n)))
			vals := make([]byte, n*2)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint16(vals[i*2:], uint16((base+i)*3))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			for i := 0; i < n; i++ {
				if got := a.Uint64(i); got != uint64((base+i)*3) {
					t.Fatalf("u16[%d]=%d want %d", i, got, (base+i)*3)
				}
			}
		},
	}
}

func float32Col() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "f32", Nullable: false,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TFloatingPoint, BitWidth: 32}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), 0)
			bb.Buffer(ipcbuild.ValidityBitmap(allValid(n)))
			vals := make([]byte, n*4)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(vals[i*4:], math.Float32bits(float32(base+i)+0.5))
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			for i := 0; i < n; i++ {
				want := float32(base+i) + 0.5
				if got := a.Float32(i); got != want {
					t.Fatalf("f32[%d]=%v want %v", i, got, want)
				}
			}
		},
	}
}

func TestUnsignedAndFloat32(t *testing.T) {
	specs := []colSpec{uint16Col(), float32Col()}
	stream := buildStream(specs, []int{0, 7})
	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatal(err)
	}
	base := 0
	for _, rows := range []int{0, 7} {
		batch, err := r.Next()
		if err != nil {
			t.Fatal(err)
		}
		verifyBatch(t, specs, batch, base)
		base += rows
	}
	if _, err := r.Next(); err != ErrEOS {
		t.Fatalf("terminal=%v", err)
	}
}

func TestSchemaAndBatchAccessors(t *testing.T) {
	specs := []colSpec{int32Col(), utf8Col()}
	stream := buildStream(specs, []int{3})
	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatal(err)
	}
	if idx := r.Schema().FieldIndex("text"); idx != 1 {
		t.Fatalf("FieldIndex(text)=%d", idx)
	}
	if r.Schema().FieldIndex("missing") != -1 {
		t.Fatal("expected -1 for missing field")
	}
	if r.Schema().FieldByName("i32") == nil {
		t.Fatal("FieldByName returned nil")
	}
	batch, err := r.Next()
	if err != nil {
		t.Fatal(err)
	}
	if batch.Schema() != r.Schema() {
		t.Fatal("batch schema mismatch")
	}
	if _, err := batch.ColumnByName("missing"); err == nil {
		t.Fatal("expected error for missing column")
	}
	if col := batch.Column(1); col.Length != 3 {
		t.Fatalf("column length=%d", col.Length)
	}
	if r.LiveBytes() <= 0 {
		t.Fatal("LiveBytes should be positive after a batch")
	}
}
