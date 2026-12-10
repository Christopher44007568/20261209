package arrowipc

import (
	"errors"
	"math"
)

// Array is a zero-copy view over one column of a record batch.
// Byte slices reference the reader's single body buffer and become invalid
// once the next batch is read; copy values that must outlive it.
type Array struct {
	Type      DataType
	Length    int
	NullCount int

	// Validity bitmap, LSB-first (bit i holds row i). Nil when the writer
	// omitted the validity buffer, in which case every row is valid.
	Validity []byte

	// Type buffers, in layout order:
	//   primitive/bool       : [values]
	//   utf8/binary          : [offsets int32, data]
	//   large utf8/binary    : [offsets int64, data]
	//   fixed-size binary    : [data]
	//   list                 : [offsets int32]
	//   large list           : [offsets int64]
	//   fixed-size list      : (none)
	//   struct/null          : (none)
	//   decimal              : [values]
	Bufs [][]byte

	// Children in schema order (list element, struct fields, FSL element).
	Children []*Array

	// Dictionary values for a dictionary-encoded array; the array itself
	// then carries the index values in Bufs[0].
	Dictionary *Array
}

// IsNull reports whether row i is null according to the validity bitmap.
func (a *Array) IsNull(i int) bool {
	if i < 0 || i >= a.Length {
		return true
	}
	if _, ok := a.Type.(NullType); ok {
		return true
	}
	if a.Validity == nil {
		return false
	}
	return a.Validity[i>>3]&(1<<uint(i&7)) == 0
}

// Bool reads a BooleanType value.
func (a *Array) Bool(i int) bool {
	return a.Bufs[0][i>>3]&(1<<uint(i&7)) != 0
}

// Int64 reads a signed integer of any supported width.
func (a *Array) Int64(i int) int64 {
	width := 0
	if it, ok := a.Type.(IntType); ok {
		width = it.BitWidth
	} else if d, ok := a.Type.(DictionaryType); ok {
		if it, ok2 := d.Index.(IntType); ok2 {
			width = it.BitWidth
		}
	}
	if width != 0 {
		switch width {
		case 8:
			return int64(int8(a.Bufs[0][i]))
		case 16:
			return int64(int16(le.Uint16(a.Bufs[0][i*2:])))
		case 32:
			return int64(int32(le.Uint32(a.Bufs[0][i*4:])))
		case 64:
			return int64(le.Uint64(a.Bufs[0][i*8:]))
		}
	}
	// Dictionary index arrays also carry an IntType logical type.
	switch {
	case len(a.Bufs[0]) >= (i+1)*8:
		return int64(le.Uint64(a.Bufs[0][i*8:]))
	case len(a.Bufs[0]) >= (i+1)*4:
		return int64(int32(le.Uint32(a.Bufs[0][i*4:])))
	case len(a.Bufs[0]) >= (i+1)*2:
		return int64(int16(le.Uint16(a.Bufs[0][i*2:])))
	default:
		return int64(int8(a.Bufs[0][i]))
	}
}

// Uint64 reads an unsigned integer of any supported width.
func (a *Array) Uint64(i int) uint64 {
	width := 0
	if it, ok := a.Type.(IntType); ok {
		width = it.BitWidth
	} else if d, ok := a.Type.(DictionaryType); ok {
		if it, ok2 := d.Index.(IntType); ok2 {
			width = it.BitWidth
		}
	}
	if width != 0 {
		switch width {
		case 8:
			return uint64(a.Bufs[0][i])
		case 16:
			return uint64(le.Uint16(a.Bufs[0][i*2:]))
		case 32:
			return uint64(le.Uint32(a.Bufs[0][i*4:]))
		case 64:
			return le.Uint64(a.Bufs[0][i*8:])
		}
	}
	switch {
	case len(a.Bufs[0]) >= (i+1)*8:
		return le.Uint64(a.Bufs[0][i*8:])
	case len(a.Bufs[0]) >= (i+1)*4:
		return uint64(le.Uint32(a.Bufs[0][i*4:]))
	case len(a.Bufs[0]) >= (i+1)*2:
		return uint64(le.Uint16(a.Bufs[0][i*2:]))
	default:
		return uint64(a.Bufs[0][i])
	}
}

// Float32 reads a 32-bit floating point value.
func (a *Array) Float32(i int) float32 {
	return math.Float32frombits(le.Uint32(a.Bufs[0][i*4:]))
}

// Float64 reads a 64-bit floating point value.
func (a *Array) Float64(i int) float64 {
	return math.Float64frombits(le.Uint64(a.Bufs[0][i*8:]))
}

// View returns the variable-width bytes (Utf8/Binary and large variants) or
// the fixed-width byte slot for row i. The slice aliases the stream body.
func (a *Array) View(i int) []byte {
	switch a.Type.(type) {
	case Utf8Type, BinaryType:
		start := int32(le.Uint32(a.Bufs[0][i*4:]))
		end := int32(le.Uint32(a.Bufs[0][(i+1)*4:]))
		return a.Bufs[1][start:end]
	case LargeUtf8Type, LargeBinaryType:
		start := int64(le.Uint64(a.Bufs[0][i*8:]))
		end := int64(le.Uint64(a.Bufs[0][(i+1)*8:]))
		return a.Bufs[1][start:end]
	case FixedSizeBinaryType:
		w := a.Type.(FixedSizeBinaryType).ByteWidth
		return a.Bufs[0][i*w : (i+1)*w]
	default:
		panic("arrowipc: View on non-binary/utf8 type " + typeString(a.Type))
	}
}

// Decimal returns the raw little-endian fixed-point bytes (16 or 32 bytes).
func (a *Array) Decimal(i int) []byte {
	w := 16
	if _, ok := a.Type.(Decimal256Type); ok {
		w = 32
	}
	return a.Bufs[0][i*w : (i+1)*w]
}

// ListRange returns the [start,end) child offset of a list row.
func (a *Array) ListRange(i int) (int, int) {
	switch a.Type.(type) {
	case ListType:
		start := int32(le.Uint32(a.Bufs[0][i*4:]))
		end := int32(le.Uint32(a.Bufs[0][(i+1)*4:]))
		return int(start), int(end)
	case LargeListType:
		start := int64(le.Uint64(a.Bufs[0][i*8:]))
		end := int64(le.Uint64(a.Bufs[0][(i+1)*8:]))
		return int(start), int(end)
	case FixedSizeListType:
		size := a.Type.(FixedSizeListType).ListSize
		return i * size, (i + 1) * size
	default:
		panic("arrowipc: ListRange on non-list type " + typeString(a.Type))
	}
}

// Elem returns the child element array of a list type.
func (a *Array) Elem() *Array { return a.Children[0] }

// StructField returns the nested array of a struct row group by name.
func (a *Array) StructField(name string) *Array {
	st, ok := a.Type.(StructType)
	if !ok {
		panic("arrowipc: StructField on non-struct type " + typeString(a.Type))
	}
	for i, f := range st.Fields {
		if f.Name == name {
			return a.Children[i]
		}
	}
	return nil
}

// DictIndex returns the dictionary index value of an encoded row.
func (a *Array) DictIndex(i int) int64 { return a.Int64(i) }

// RecordBatch is one validated batch of rows in stream column order.
type RecordBatch struct {
	Rows    int
	Columns []*Array
	schema  *Schema
}

// Column returns column i.
func (r *RecordBatch) Column(i int) *Array { return r.Columns[i] }

// ColumnByName resolves a column by schema field name.
func (r *RecordBatch) ColumnByName(name string) (*Array, error) {
	if i := r.schema.FieldIndex(name); i >= 0 {
		return r.Columns[i], nil
	}
	return nil, errors.New("arrowipc: no column named " + name)
}

// Schema returns the stream schema associated with the batch.
func (r *RecordBatch) Schema() *Schema { return r.schema }
