package arrowipc

import (
	"bytes"
	"testing"

	"arrowipc/internal/ipcbuild"
)

// TestBadOffsets constructs a utf8 batch whose offsets run past the data
// buffer; the offset validation must reject it.
func TestBadOffsets(t *testing.T) {
	w := &frameWriter{}
	field := ipcbuild.FieldSpec{Name: "t", Nullable: true,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TUtf8}}
	w.write(ipcbuild.BuildSchemaMetadata([]ipcbuild.FieldSpec{field}), nil)

	bb := ipcbuild.NewBodyBuilder()
	bb.Node(2, 0)
	bb.Buffer(ipcbuild.ValidityBitmap(allValid(2)))
	// End offset points beyond the 2-byte data buffer.
	bb.Buffer([]byte{0, 0, 0, 0, 99, 0, 0, 0})
	bb.Buffer([]byte{'a', 'b'})
	w.write(ipcbuild.BuildRecordBatchMetadata(2, bb.Nodes(), bb.Buffers(),
		int64(len(bb.Body()))), bb.Body())
	w.eos()

	r, err := NewStreamReader(bytes.NewReader(w.bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Next(); err == nil {
		t.Fatal("expected offset validation error")
	}
}

// TestUnsupportedType ensures an unknown type union tag is rejected.
func TestUnsupportedType(t *testing.T) {
	// Emit a field whose type union tag is Map (17), which the reader
	// deliberately does not implement. The builder can write the raw tag
	// via a dedicated helper.
	w := &frameWriter{}
	w.write(ipcbuild.BuildSchemaMetadataWithKind("weird", 17), nil)
	w.eos()
	if _, err := NewStreamReader(bytes.NewReader(w.bytes())); err == nil {
		t.Fatal("expected unsupported type error")
	}
}

// TestListChildMismatch builds a list whose final offset does not equal the
// child array length; structural validation must reject it.
func TestListChildMismatch(t *testing.T) {
	w := &frameWriter{}
	elem := ipcbuild.FieldSpec{Name: "item", Nullable: true,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 32, Signed: true}}
	field := ipcbuild.FieldSpec{Name: "nums", Nullable: true,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TList, Children: []ipcbuild.FieldSpec{elem}}}
	w.write(ipcbuild.BuildSchemaMetadata([]ipcbuild.FieldSpec{field}), nil)

	bb := ipcbuild.NewBodyBuilder()
	bb.Node(1, 0)
	bb.Buffer(ipcbuild.ValidityBitmap(allValid(1)))
	// Parent claims 2 child elements.
	bb.Buffer([]byte{0, 0, 0, 0, 2, 0, 0, 0})
	// But the child node only declares 1 element.
	bb.Node(1, 0)
	bb.Buffer(ipcbuild.ValidityBitmap(allValid(1)))
	bb.Buffer([]byte{7, 0, 0, 0})
	w.write(ipcbuild.BuildRecordBatchMetadata(1, bb.Nodes(), bb.Buffers(),
		int64(len(bb.Body()))), bb.Body())
	w.eos()

	r, err := NewStreamReader(bytes.NewReader(w.bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Next(); err == nil {
		t.Fatal("expected list/child length mismatch error")
	}
}

// TestNullCountMismatch flips a validity bit so the bitmap null count no
// longer matches the declared FieldNode nullCount.
func TestNullCountMismatch(t *testing.T) {
	w := &frameWriter{}
	field := ipcbuild.FieldSpec{Name: "i", Nullable: true,
		Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 32, Signed: true}}
	w.write(ipcbuild.BuildSchemaMetadata([]ipcbuild.FieldSpec{field}), nil)

	bb := ipcbuild.NewBodyBuilder()
	// Declare zero nulls but emit a bitmap that marks row 0 null.
	bb.Node(2, 0)
	bb.Buffer([]byte{0x02}) // only row 1 valid
	bb.Buffer([]byte{1, 0, 0, 0, 2, 0, 0, 0})
	w.write(ipcbuild.BuildRecordBatchMetadata(2, bb.Nodes(), bb.Buffers(),
		int64(len(bb.Body()))), bb.Body())
	w.eos()

	r, err := NewStreamReader(bytes.NewReader(w.bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Next(); err == nil {
		t.Fatal("expected null count mismatch error")
	}
}

// TestBufferOutOfRange emits a buffer descriptor that extends beyond the
// declared body length.
func TestBufferOutOfRange(t *testing.T) {
	specs := []colSpec{int32Col()}
	stream := buildStream(specs, []int{2})
	// Corrupt a buffer length inside the record-batch metadata by widening
	// the last buffer struct's length field to an impossible value.
	corrupt := append([]byte(nil), stream...)
	eos := bytes.LastIndex(corrupt, []byte{0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0})
	if eos < 0 {
		t.Fatal("no eos marker")
	}
	// Smash the final metadata bytes to force a range failure.
	second := bytes.Index(corrupt, []byte{0xff, 0xff, 0xff, 0xff})
	next := bytes.Index(corrupt[second+4:], []byte{0xff, 0xff, 0xff, 0xff})
	rbFrame := second + 4 + next
	metaLen := int(le.Uint32(corrupt[rbFrame+4:]))
	metaStart := rbFrame + 8
	for i := metaStart + metaLen - 8; i < metaStart+metaLen; i++ {
		corrupt[i] = 0xff
	}
	r, err := NewStreamReader(bytes.NewReader(corrupt))
	if err != nil {
		return // constructor rejection is acceptable
	}
	if _, err := r.Next(); err == nil {
		t.Fatal("expected corrupt buffer error")
	}
}
