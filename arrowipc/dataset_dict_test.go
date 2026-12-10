package arrowipc

import (
	"encoding/binary"
	"testing"

	"arrowipc/internal/ipcbuild"
)

const dictColumnID int64 = 4242

// dictValue is the value at dictionary slot k.
func dictValue(k int) string {
	return "cat-" + itoa(k)
}

func dictCol() colSpec {
	return colSpec{
		field: ipcbuild.FieldSpec{
			Name:       "category",
			Nullable:   true,
			DictID:     dictColumnID,
			IndexWidth: 16,
			Type:       ipcbuild.TypeSpec{Kind: ipcbuild.TUtf8},
		},
		emit: func(bb *ipcbuild.BodyBuilder, base, n int) {
			bb.Node(int64(n), int64(nullCount(base, n)))
			bb.Buffer(ipcbuild.ValidityBitmap(validityBits(base, n)))
			idx := make([]byte, n*2)
			for i := 0; i < n; i++ {
				binary.LittleEndian.PutUint16(idx[i*2:], uint16((base+i)%dictSize))
			}
			bb.Buffer(idx)
		},
		check: func(t *testing.T, a *Array, base, n int) {
			checkValidity(t, a, base, n, "category")
			if a.Dictionary == nil {
				t.Fatal("category column has no resolved dictionary")
			}
			for i := 0; i < n; i++ {
				if rowNull(base + i) {
					continue
				}
				k := int(a.DictIndex(i))
				if k != (base+i)%dictSize {
					t.Fatalf("category[%d] index=%d want %d", i, k, (base+i)%dictSize)
				}
				if got := string(a.Dictionary.View(k)); got != dictValue(k) {
					t.Fatalf("category[%d] value=%q want %q", i, got, dictValue(k))
				}
			}
		},
	}
}

// emitDictionaryBatch writes the dictionary values as one DictionaryBatch
// frame. Dictionary layout: single field node, validity, offsets, data.
func emitDictionaryBatch(w *frameWriter) {
	bb := ipcbuild.NewBodyBuilder()
	bb.Node(int64(dictSize), 0)
	bb.Buffer(ipcbuild.ValidityBitmap(allValid(dictSize)))
	offsets := make([]byte, (dictSize+1)*4)
	var data []byte
	for k := 0; k < dictSize; k++ {
		binary.LittleEndian.PutUint32(offsets[k*4:], uint32(len(data)))
		data = append(data, dictValue(k)...)
	}
	binary.LittleEndian.PutUint32(offsets[dictSize*4:], uint32(len(data)))
	bb.Buffer(offsets)
	bb.Buffer(data)

	meta := ipcbuild.BuildDictionaryBatchMetadata(
		dictColumnID, int64(dictSize), bb.Nodes(), bb.Buffers(),
		int64(len(bb.Body())), false)
	w.write(meta, bb.Body())
}
