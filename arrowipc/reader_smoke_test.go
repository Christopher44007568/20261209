package arrowipc

import (
	"bytes"
	"testing"

	"arrowipc/internal/ipcbuild"
)

func TestSmokeSchemaRoundTrip(t *testing.T) {
	fields := []ipcbuild.FieldSpec{
		{Name: "a", Nullable: true, Type: ipcbuild.TypeSpec{Kind: ipcbuild.TInt, BitWidth: 32, Signed: true}},
		{Name: "b", Nullable: true, Type: ipcbuild.TypeSpec{Kind: ipcbuild.TUtf8}},
	}
	meta := ipcbuild.BuildSchemaMetadata(fields)

	var stream bytes.Buffer
	ipcbuild.WriteFrame(&stream, meta, nil)

	// Minimal batch: two columns, one int32 row + one utf8 row.
	bb := ipcbuild.NewBodyBuilder()
	// column a: node, validity (all valid), values
	bb.Node(1, 0)
	bb.Buffer(ipcbuild.ValidityBitmap([]bool{true}))
	bb.Buffer([]byte{42, 0, 0, 0})
	// column b: node, validity, offsets, data
	bb.Node(1, 0)
	bb.Buffer(ipcbuild.ValidityBitmap([]bool{true}))
	bb.Buffer([]byte{0, 0, 0, 0, 2, 0, 0, 0})
	bb.Buffer([]byte{'h', 'i'})

	rbMeta := ipcbuild.BuildRecordBatchMetadata(1, bb.Nodes(), bb.Buffers(), int64(len(bb.Body())))
	ipcbuild.WriteFrame(&stream, rbMeta, bb.Body())
	ipcbuild.WriteEOS(&stream)

	r, err := NewStreamReader(bytes.NewReader(stream.Bytes()))
	if err != nil {
		t.Fatalf("NewStreamReader: %v", err)
	}
	if got := r.Schema().Fields[0].Name; got != "a" {
		t.Fatalf("field name = %q", got)
	}
	batch, err := r.Next()
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	if batch.Rows != 1 || batch.Column(0).Int64(0) != 42 {
		t.Fatalf("int column wrong: %+v", batch.Column(0))
	}
	if string(batch.Column(1).View(0)) != "hi" {
		t.Fatalf("utf8 column wrong: %q", batch.Column(1).View(0))
	}
	if _, err := r.Next(); err != ErrEOS {
		t.Fatalf("want ErrEOS, got %v", err)
	}
}
