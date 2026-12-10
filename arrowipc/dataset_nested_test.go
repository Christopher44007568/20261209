package arrowipc

import (
	"encoding/binary"
	"testing"

	"arrowipc/internal/ipcbuild"
)

// listLen is the deterministic number of child elements per row.
func listLen(globalRow int) int { return globalRow % 4 } // includes 0 -> empty arrays

func listChildValue(globalRow, j int) int32 {
	return int32(globalRow*10 + j)
}

func listCol() colSpec {
	elem := ipcbuild.FieldSpec{Name: "item", Nullable: true,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 32, Signed: true}}
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "nums", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TList, Children: []ipcbuild.FieldSpec{elem}}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			// Parent node + validity + offsets.
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			offsets := make([]byte, (n+1)*4)
			total := 0
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(offsets[i*4:], uint32(total))
				total += listLen(base + i)
			}
			binary.LittleEndian.PutUint32(offsets[n*4:], uint32(total))
			bb.Buffer(offsets)

			// Child node (no nulls inside) + validity + values.
			bb.Node(int64(total), 0)
			bb.Buffer(ipcbuild.ValidityBitmap(allValid(total))) // explicit all-valid slot
			vals := make([]byte, total*4)
			k := 0
			for i := 0; i < n; i++ {
				for j := 0; j < listLen(base+i); j++ {
					binary.LittleEndian.PutUint32(vals[k*4:], uint32(listChildValue(base+i, j)))
					k++
				}
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "nums")
			child := a.Elem()
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				start, end := a.ListRange(i)
				if end-start != listLen(base+i) {
					t.Fatalf("nums[%d] len=%d want %d", i, end-start, listLen(base+i))
				}
				for j := start; j < end; j++ {
					want := listChildValue(base+i, j-start)
					if got := child.Int64(j); got != int64(want) {
						t.Fatalf("nums[%d][%d]=%d want %d", i, j-start, got, want)
					}
				}
			}
		},
	}
}

func allValid(n int) []bool {
	bits := make([]bool, n)
	for i := range bits {
		bits[i] = true
	}
	return bits
}

func fslCol() colSpec {
	const size = 3
	elem := ipcbuild.FieldSpec{Name: "slot", Nullable: false,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 64, Signed: true}}
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "triple", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TFixedSizeList, ListSize: size,
				Children: []ipcbuild.FieldSpec{elem}}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			// FSL has no type buffers of its own; child node + values.
			total := n * size
			bb.Node(int64(total), 0)
			bb.Buffer(ipcbuild.ValidityBitmap(allValid(total)))
			vals := make([]byte, total*8)
			k := 0
			for i := 0; i < n; i++ {
				for j := 0; j < size; j++ {
					binary.LittleEndian.PutUint64(vals[k*8:], uint64((base+i)*100+j))
					k++
				}
			}
			bb.Buffer(vals)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "triple")
			child := a.Elem()
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				start, end := a.ListRange(i)
				if end-start != size {
					t.Fatalf("triple[%d] len=%d want %d", i, end-start, size)
				}
				for j := start; j < end; j++ {
					want := int64((base+i)*100 + (j - start))
					if got := child.Int64(j); got != want {
						t.Fatalf("triple[%d][%d]=%d want %d", i, j-start, got, want)
					}
				}
			}
		},
	}
}

func structCol() colSpec {
	c1 := ipcbuild.FieldSpec{Name: "lo", Nullable: false,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 32, Signed: true}}
	c2 := ipcbuild.FieldSpec{Name: "hi", Nullable: false,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TUtf8}}
	return colSpec{
		field: ipcbuild.FieldSpec{Name: "pair", Nullable: true,
			Type: ipcbuild.TypeSpec{Kind: ipcbuild.TStruct,
				Children: []ipcbuild.FieldSpec{c1, c2}}},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			// Struct node + validity, no type buffers.
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			// child lo: node, all-valid validity, int32 values
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			loVals := make([]byte, n*4)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(loVals[i*4:], uint32((base+i)&0xffff))
			}
			bb.Buffer(loVals)
			// child hi: node, validity, offsets, utf8 data
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			offsets := make([]byte, (n+1)*4)
			var data []byte
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint32(offsets[i*4:], uint32(len(data)))
				data = append(data, rowString(base+i)...)
			}
			binary.LittleEndian.PutUint32(offsets[n*4:], uint32(len(data)))
			bb.Buffer(offsets)
			bb.Buffer(data)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "pair")
			lo := a.StructField("lo")
			hi := a.StructField("hi")
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				if got := lo.Int64(i); got != int64((base+i)&0xffff) {
					t.Fatalf("pair.lo[%d]=%d", i, got)
				}
				if got := string(hi.View(i)); got != rowString(base+i) {
					t.Fatalf("pair.hi[%d]=%q want %q", i, got, rowString(base+i))
				}
			}
		},
	}
}
