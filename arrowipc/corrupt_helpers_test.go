package arrowipc

import (
	"testing"

	"arrowipc/internal/ipcbuild"
)

// buildExtraBufferStream constructs a valid schema followed by a record batch
// whose metadata declares one buffer more than the schema fields consume.
func buildExtraBufferStream(t *testing.T) []byte {
	t.Helper()
	specs := []colSpec{int32Col()}
	w := &frameWriter{}
	w.write(ipcbuild.BuildSchemaMetadata([]ipcbuild.FieldSpec{specs[0].field}), nil)

	// One field node, but three buffer entries (validity, values, extra).
	nodes := []ipcbuild.NodeSpec{{Length: 2, NullCount: 0}}
	bufs := []ipcbuild.BufferSpec{
		{Offset: 0, Length: 8},
		{Offset: 8, Length: 8},
		{Offset: 16, Length: 8}, // unconsumed by any field
	}
	body := make([]byte, 24)
	body[0] = 0x03 // validity bitmap: both rows valid
	meta := ipcbuild.BuildRecordBatchMetadata(2, nodes, bufs, int64(len(body)))
	w.write(meta, body)
	w.eos()
	return w.bytes()
}
