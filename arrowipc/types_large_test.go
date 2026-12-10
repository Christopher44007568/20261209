package arrowipc

import (
	"bytes"
	"encoding/binary"
	"testing"

	"arrowipc/internal/ipcbuild"
)

func TestLargeListAndBinary(t *testing.T) {
	specs := []colSpec{largeListCol(), largeBinaryCol()}
	stream := buildStream(specs, []int{0, 4, 2})
	r, err := NewStreamReader(bytes.NewReader(stream))
	if err != nil {
		t.Fatal(err)
	}
	base := 0
	for _, wantRows := range []int{0, 4, 2} {
		batch, err := r.Next()
		if err != nil {
			t.Fatal(err)
		}
		verifyBatch(t, specs, batch, base)
		base += wantRows
	}
}

func largeListCol() colSpec {
	elem := ipcbuild.FieldSpec{Name: "item", Nullable: true,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 64, Signed: true}}
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "bigNums", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TLargeList,
				Children: []ipcbuild.FieldSpec{elem}}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			offsets := make([]byte, (n+1)*8)
			total := 0
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(offsets[i*8:], uint64(total))
				total += listLen(base + i)
			}
			binary.LittleEndian.PutUint64(offsets[n*8:], uint64(total))
			bb.Buffer(offsets)

			bb.Node(int64(total), 0)
			bb.Buffer(ipcbuild.ValidityBitmap(allValid(total)))
			vals := make([]byte, total*8)
			k := 0
			for i := 0; i < n; i++ {
				for j := 0; j < listLen(base+i); j++ {
					binary.LittleEndian.PutUint64(vals[k*8:], uint64(listChildValue(base+i, j)))
					k++
				}
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "bigNums")
			child := a.Elem()
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				start, end := a.ListRange(i)
				if end-start != listLen(base+i) {
					t.Fatalf("bigNums[%d] len=%d want %d", i, end-start, listLen(base+i))
				}
				for j := start; j < end; j++ {
					if got := child.Int64(j); got != int64(listChildValue(base+i, j-start)) {
						t.Fatalf("bigNums[%d][%d]=%d", i, j-start, got)
					}
				}
			}
		},
	}
}

func largeBinaryCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "lblob", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TLargeBinary}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			offsets := make([]byte, (n+1)*8)
			var data []byte
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint64(offsets[i*8:], uint64(len(data)))
				if !rowNull(base + i) {
					data = append(data, rowBytes(base+i)...)
				}
			}
			binary.LittleEndian.PutUint64(offsets[n*8:], uint64(len(data)))
			bb.Buffer(offsets)
			bb.Buffer(data)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "lblob")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				want := rowBytes(base + i)
				got := a.View(i)
				if len(got) != len(want) {
					t.Fatalf("lblob[%d] len=%d want %d", i, len(got), len(want))
				}
				for j := range want {
					if got[j] != want[j] {
						t.Fatalf("lblob[%d][%d] mismatch", i, j)
					}
				}
			}
		},
	}
}
