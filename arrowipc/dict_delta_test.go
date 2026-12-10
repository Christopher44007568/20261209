package arrowipc

import (
	"bytes"
	"encoding/binary"
	"testing"

	"arrowipc/internal/ipcbuild"
)

const deltaDictID int64 = 777

// TestDeltaDictionary builds a base dictionary, appends a delta, then reads
// indices that reference values from both halves.
func TestDeltaDictionary(t *testing.T) {
	w := &frameWriter{}
	field := ipcbuild.FieldSpec{Name: "d", Nullable: true, DictID: deltaDictID,
		IndexWidth: 32, Type: ipcbuild.TypeSpec{Kind: ipcbuild.TUtf8}}
	w.write(ipcbuild.BuildSchemaMetadata([]ipcbuild.FieldSpec{field}), nil)

	// Base dictionary: 3 values.
	writeStringDictFrame(w, deltaDictID, []string{"x", "y", "z"}, false)
	// Delta: 2 more values appended.
	writeStringDictFrame(w, deltaDictID, []string{"p", "q"}, true)

	// Record batch indices reference slots across the merged dictionary.
	idxRows := []int32{0, 3, 1, 4, 2}
	bb := ipcbuild.NewBodyBuilder()
	bb.Node(int64(len(idxRows)), 0)
	bb.Buffer(ipcbuild.ValidityBitmap(allValid(len(idxRows))))
	idx := make([]byte, len(idxRows)*4)
	for i, v := range idxRows {
		binary.LittleEndian.PutUint32(idx[i*4:], uint32(v))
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
	want := []string{"x", "p", "y", "q", "z"}
	for i, wv := range want {
		k := int(col.DictIndex(i))
		if got := string(col.Dictionary.View(k)); got != wv {
			t.Fatalf("delta dict row %d = %q want %q", i, got, wv)
		}
	}
	if col.Dictionary.Length != 5 {
		t.Fatalf("merged dictionary length=%d want 5", col.Dictionary.Length)
	}
}

func writeStringDictFrame(w *frameWriter, id int64, values []string, isDelta bool) {
	bb := ipcbuild.NewBodyBuilder()
	bb.Node(int64(len(values)), 0)
	bb.Buffer(ipcbuild.ValidityBitmap(allValid(len(values))))
	offsets := make([]byte, (len(values)+1)*4)
	var data []byte
	for i, v := range values {
		binary.LittleEndian.PutUint32(offsets[i*4:], uint32(len(data)))
		data = append(data, v...)
	}
	binary.LittleEndian.PutUint32(offsets[len(values)*4:], uint32(len(data)))
	bb.Buffer(offsets)
	bb.Buffer(data)
	meta := ipcbuild.BuildDictionaryBatchMetadata(id, int64(len(values)),
		bb.Nodes(), bb.Buffers(), int64(len(bb.Body())), isDelta)
	w.write(meta, bb.Body())
}
