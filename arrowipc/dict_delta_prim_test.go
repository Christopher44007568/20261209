package arrowipc

import (
	"bytes"
	"encoding/binary"
	"testing"

	"arrowipc/internal/ipcbuild"
)

const primDictID int64 = 9090

// TestPrimitiveDeltaDictionary exercises the non-string dictionary merge
// path (int64 values, validity bitmap concatenation).
func TestPrimitiveDeltaDictionary(t *testing.T) {
	w := &frameWriter{}
	field := ipcbuild.FieldSpec{Name: "code", Nullable: true, DictID: primDictID,
		IndexWidth: 64, Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 64, Signed: true}}
	w.write(ipcbuild.BuildSchemaMetadata([]ipcbuild.FieldSpec{field}), nil)

	writeInt64DictFrame(w, primDictID, []int64{10, 20}, []bool{true, true}, false)
	writeInt64DictFrame(w, primDictID, []int64{0, 30}, []bool{false, true}, true)

	idxRows := []int64{0, 1, 2, 3}
	bb := ipcbuild.NewBodyBuilder()
	bb.Node(int64(len(idxRows)), 0)
	bb.Buffer(ipcbuild.ValidityBitmap(allValid(len(idxRows))))
	idx := make([]byte, len(idxRows)*8)
	for i, v := range idxRows {
		binary.LittleEndian.PutUint64(idx[i*8:], uint64(v))
	}
	bb.Buffer(idx)
	w.write(ipcbuild.BuildRecordBatchMetadata(int64(len(idxRows)), bb.Nodes(),
		bb.Buffers(), int64(len(bb.Body()))), bb.Body())
	w.eos()

	r, err := NewStreamReader(bytes.NewReader(w.bytes()))
	if err != nil {
		t.Fatal(err)
	}
	batch, err := r.Next()
	if err != nil {
		t.Fatal(err)
	}
	col := batch.Column(0)
	if col.Dictionary.Length != 4 {
		t.Fatalf("merged dict len=%d want 4", col.Dictionary.Length)
	}
	// Slot 2 came from the delta's null entry.
	if !col.Dictionary.IsNull(2) {
		t.Fatal("delta null entry should remain null after merge")
	}
	want := map[int]int64{0: 10, 1: 20, 3: 30}
	for i, slot := range idxRows {
		k := int(col.DictIndex(i))
		if k != int(slot) {
			t.Fatalf("row %d index=%d want %d", i, k, slot)
		}
		if v, ok := want[k]; ok && col.Dictionary.Int64(k) != v {
			t.Fatalf("dict[%d]=%d want %d", k, col.Dictionary.Int64(k), v)
		}
	}
}

func writeInt64DictFrame(w *frameWriter, id int64, values []int64, valid []bool, isDelta bool) {
	bb := ipcbuild.NewBodyBuilder()
	nulls := 0
	for _, ok := range valid {
		if !ok {
			nulls++
		}
	}
	bb.Node(int64(len(values)), int64(nulls))
	bb.Buffer(ipcbuild.ValidityBitmap(valid))
	raw := make([]byte, len(values)*8)
	for i, v := range values {
		binary.LittleEndian.PutUint64(raw[i*8:], uint64(v))
	}
	bb.Buffer(raw)
	meta := ipcbuild.BuildDictionaryBatchMetadata(id, int64(len(values)),
		bb.Nodes(), bb.Buffers(), int64(len(bb.Body())), isDelta)
	w.write(meta, bb.Body())
}
