package arrowipc

// Minimal, allocation-free FlatBuffers reader used to parse Arrow IPC metadata.
// Only the subset of the FlatBuffers wire format required by the Arrow
// specification is implemented; every accessor is bounds-checked.

import "errors"

var (
	errFlatbufferTruncated = errors.New("arrowipc: flatbuffer metadata truncated or malformed")
	errFlatbufferBadVTable = errors.New("arrowipc: flatbuffer vtable malformed")
)

type fbTable struct {
	buf    []byte
	pos    int // absolute position of the table's soffset field
	vtable int // absolute position of the vtable
	vsize  int // vtable size in bytes
}

// fbRoot returns the table stored at the root of a size-prefixed flatbuffer.
func fbRoot(buf []byte) (fbTable, error) {
	if len(buf) < 4 {
		return fbTable{}, errFlatbufferTruncated
	}
	root := int(int32(le.Uint32(buf)))
	pos := root
	if pos < 4 || pos+4 > len(buf) {
		return fbTable{}, errFlatbufferTruncated
	}
	return fbTableAt(buf, pos)
}

func fbTableAt(buf []byte, pos int) (fbTable, error) {
	if pos < 0 || pos+4 > len(buf) {
		return fbTable{}, errFlatbufferTruncated
	}
	rel := int(int32(le.Uint32(buf[pos:])))
	vtable := pos - rel
	if vtable < 0 || vtable+4 > len(buf) {
		return fbTable{}, errFlatbufferBadVTable
	}
	vsize := int(le.Uint16(buf[vtable:]))
	if vsize < 4 || vsize%2 != 0 || vtable+vsize > len(buf) {
		return fbTable{}, errFlatbufferBadVTable
	}
	return fbTable{buf: buf, pos: pos, vtable: vtable, vsize: vsize}, nil
}

// fieldOffset returns the absolute offset of field slot id, or 0 when absent.
func (t fbTable) fieldSlot(id int) int {
	slot := 4 + id*2
	if slot+2 > t.vsize {
		return 0
	}
	off := int(le.Uint16(t.buf[t.vtable+slot:]))
	if off == 0 {
		return 0
	}
	return t.pos + off
}

func (t fbTable) i8(id int, def int8) int8 {
	off := t.fieldSlot(id)
	if off == 0 || off+1 > len(t.buf) {
		return def
	}
	return int8(t.buf[off])
}

func (t fbTable) u8(id int, def uint8) uint8 {
	off := t.fieldSlot(id)
	if off == 0 || off+1 > len(t.buf) {
		return def
	}
	return t.buf[off]
}

func (t fbTable) i16(id int, def int16) int16 {
	off := t.fieldSlot(id)
	if off == 0 || off+2 > len(t.buf) {
		return def
	}
	return int16(le.Uint16(t.buf[off:]))
}

func (t fbTable) i32(id int, def int32) int32 {
	off := t.fieldSlot(id)
	if off == 0 || off+4 > len(t.buf) {
		return def
	}
	return int32(le.Uint32(t.buf[off:]))
}

func (t fbTable) i64(id int, def int64) int64 {
	off := t.fieldSlot(id)
	if off == 0 || off+8 > len(t.buf) {
		return def
	}
	return int64(le.Uint64(t.buf[off:]))
}

// vector returns (start, length, elemsize) of a typed vector field.
func (t fbTable) vector(id int, elemSize int) (int, int, error) {
	off := t.fieldSlot(id)
	if off == 0 {
		return 0, 0, nil
	}
	if off+4 > len(t.buf) {
		return 0, 0, errFlatbufferTruncated
	}
	rel := int(le.Uint32(t.buf[off:]))
	start := off + rel
	if start < 0 || start+4 > len(t.buf) {
		return 0, 0, errFlatbufferTruncated
	}
	n := int(le.Uint32(t.buf[start:]))
	data := start + 4
	if elemSize > 0 {
		if data > len(t.buf) || n > (len(t.buf)-data)/elemSize {
			return 0, 0, errFlatbufferTruncated
		}
	}
	return data, n, nil
}

func (t fbTable) stringField(id int) (string, error) {
	off := t.fieldSlot(id)
	if off == 0 {
		return "", nil
	}
	if off+4 > len(t.buf) {
		return "", errFlatbufferTruncated
	}
	rel := int(le.Uint32(t.buf[off:]))
	start := off + rel
	if start < 0 || start+4 > len(t.buf) {
		return "", errFlatbufferTruncated
	}
	n := int(le.Uint32(t.buf[start:]))
	data := start + 4
	if n < 0 || data+n > len(t.buf) {
		return "", errFlatbufferTruncated
	}
	return string(t.buf[data : data+n]), nil
}

// tableField dereferences an inline table reference.
func (t fbTable) tableField(id int) (fbTable, bool, error) {
	off := t.fieldSlot(id)
	if off == 0 {
		return fbTable{}, false, nil
	}
	if off+4 > len(t.buf) {
		return fbTable{}, false, errFlatbufferTruncated
	}
	rel := int(le.Uint32(t.buf[off:]))
	inner, err := fbTableAt(t.buf, off+rel)
	if err != nil {
		return fbTable{}, false, err
	}
	return inner, true, nil
}
