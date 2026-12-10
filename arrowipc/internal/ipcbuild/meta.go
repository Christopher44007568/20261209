package ipcbuild

// FlatBuffers field ids mirrored from Arrow's Schema.fbs.
const (
	// Schema
	sEndianness = 0
	sFields     = 1
	sFeatures   = 3

	// Field
	fName       = 0
	fNullable   = 1
	fTypeType   = 2
	fType       = 3
	fDictionary = 4
	fChildren   = 5

	// DictionaryEncoding
	dID        = 0
	dIndexType = 1
	dIsOrdered = 2

	// Int
	iBitWidth = 0
	iIsSigned = 1

	fpPrecision = 0

	decPrecision = 0
	decScale     = 1
	decBitWidth  = 2

	dateUnitField = 0
	timeUnitField = 0
	timeBitWidth  = 1
	tsUnitField   = 0
	tsTimezone    = 1
	durUnitField  = 0
	fsbByteWidth  = 0
	fslListSize   = 0

	// Message
	mVersion    = 0
	mHeaderType = 1
	mHeader     = 2
	mBodyLength = 3

	// RecordBatch
	rbLength  = 0
	rbNodes   = 1
	rbBuffers = 2

	// DictionaryBatch
	dbID      = 0
	dbData    = 1
	dbIsDelta = 2
)

// Type union tags
const (
	TNull            uint8 = 1
	TInt             uint8 = 2
	TFloatingPoint   uint8 = 3
	TBinary          uint8 = 4
	TUtf8            uint8 = 5
	TBool            uint8 = 6
	TDecimal         uint8 = 7
	TDate            uint8 = 8
	TTime            uint8 = 9
	TTimestamp       uint8 = 10
	TList            uint8 = 12
	TStruct          uint8 = 13
	TFixedSizeBinary uint8 = 15
	TFixedSizeList   uint8 = 16
	TDuration        uint8 = 18
	TLargeBinary     uint8 = 19
	TLargeUtf8       uint8 = 20
	TLargeList       uint8 = 21
)

const (
	HeaderSchema          uint8 = 1
	HeaderDictionaryBatch uint8 = 2
	HeaderRecordBatch     uint8 = 3

	VersionV5 int16 = 4
)

// Logical type descriptors accepted by the schema builder.
type TypeSpec struct {
	Kind      uint8
	BitWidth  int
	Signed    bool
	Precision int
	Scale     int
	ByteWidth int
	ListSize  int
	Unit      int16
	Timezone  string
	Children  []FieldSpec
}

type FieldSpec struct {
	Name        string
	Nullable    bool
	Type        TypeSpec
	DictID      int64 // non-zero => dictionary encoded
	DictOrdered bool
	IndexWidth  int // dictionary index width (8/16/32/64)
}

func buildIntTable(b *Builder, bitWidth int, signed bool) int {
	b.StartObject(2)
	b.AddInt32(iBitWidth, int32(bitWidth), 0)
	b.AddInt8(iIsSigned, b2i8(signed), 0)
	return b.EndObject()
}

func b2i8(v bool) int8 {
	if v {
		return 1
	}
	return 0
}

func buildTypeTable(b *Builder, t TypeSpec) int {
	switch t.Kind {
	case TNull, TBool, TBinary, TUtf8, TLargeBinary, TLargeUtf8, TList, TStruct, TLargeList:
		b.StartObject(0)
		return b.EndObject()
	case TInt:
		return buildIntTable(b, t.BitWidth, t.Signed)
	case TFloatingPoint:
		b.StartObject(1)
		prec := int16(1)
		if t.BitWidth == 16 {
			prec = 0
		} else if t.BitWidth == 64 {
			prec = 2
		}
		b.AddInt16(fpPrecision, prec, 0)
		return b.EndObject()
	case TDecimal:
		b.StartObject(3)
		b.AddInt32(decPrecision, int32(t.Precision), 0)
		b.AddInt32(decScale, int32(t.Scale), 0)
		bw := int32(128)
		if t.Precision > 38 {
			bw = 256
		}
		b.AddInt32(decBitWidth, bw, 0)
		return b.EndObject()
	case TDate:
		b.StartObject(1)
		b.AddInt16(dateUnitField, t.Unit, 0)
		return b.EndObject()
	case TTime:
		b.StartObject(2)
		b.AddInt16(timeUnitField, t.Unit, 0)
		b.AddInt32(timeBitWidth, int32(t.BitWidth), 0)
		return b.EndObject()
	case TTimestamp:
		b.StartObject(2)
		b.AddInt16(tsUnitField, t.Unit, 0)
		if t.Timezone != "" {
			off := b.CreateString(t.Timezone)
			b.AddOffset(tsTimezone, off, 0)
		}
		return b.EndObject()
	case TDuration:
		b.StartObject(1)
		b.AddInt16(durUnitField, t.Unit, 0)
		return b.EndObject()
	case TFixedSizeBinary:
		b.StartObject(1)
		b.AddInt32(fsbByteWidth, int32(t.ByteWidth), 0)
		return b.EndObject()
	case TFixedSizeList:
		b.StartObject(1)
		b.AddInt32(fslListSize, int32(t.ListSize), 0)
		return b.EndObject()
	}
	panic("ipcbuild: unknown type kind")
}

func buildField(b *Builder, f FieldSpec) int {
	childOffsets := make([]int, len(f.Type.Children))
	for i := len(f.Type.Children) - 1; i >= 0; i-- {
		childOffsets[i] = buildField(b, f.Type.Children[i])
	}

	typeOff := buildTypeTable(b, f.Type)
	nameOff := b.CreateString(f.Name)

	b.StartObject(6)
	b.AddOffset(fName, nameOff, 0)
	b.AddInt8(fNullable, b2i8(f.Nullable), 0)
	b.AddUint8(fTypeType, f.Type.Kind, 0)
	b.AddOffset(fType, typeOff, 0)
	if f.DictID != 0 {
		b.StartObject(3)
		b.AddInt64(dID, f.DictID, 0)
		width := f.IndexWidth
		if width == 0 {
			width = 32
		}
		idx := buildIntTable(b, width, true)
		b.AddOffset(dIndexType, idx, 0)
		b.AddInt8(dIsOrdered, b2i8(f.DictOrdered), 0)
		dictOff := b.EndObject()
		b.AddOffset(fDictionary, dictOff, 0)
	}
	if len(childOffsets) > 0 {
		vec := b.CreateOffsetVector(childOffsets)
		b.AddOffset(fChildren, vec, 0)
	}
	return b.EndObject()
}

// BuildSchemaMetadata emits a complete size-prefixed Schema flatbuffer.
func BuildSchemaMetadata(fields []FieldSpec) []byte {
	b := NewBuilder(1024)
	offs := make([]int, len(fields))
	for i := len(fields) - 1; i >= 0; i-- {
		offs[i] = buildField(b, fields[i])
	}
	fieldVec := b.CreateOffsetVector(offs)
	b.StartObject(4)
	b.AddInt16(sEndianness, 0, 0) // little endian
	b.AddOffset(sFields, fieldVec, 0)
	schemaOff := b.EndObject()

	b.StartObject(4)
	b.AddInt16(mVersion, VersionV5, 0)
	b.AddUint8(mHeaderType, HeaderSchema, 0)
	b.AddOffset(mHeader, schemaOff, 0)
	b.ForceInt64(mBodyLength, 0)
	root := b.EndObject()
	return b.Finish(root)
}

// BuildSchemaMetadataWithKind emits a one-field schema with a raw type union
// tag and an empty type table, used to exercise reader rejection of types the
// implementation does not support.
func BuildSchemaMetadataWithKind(name string, kind uint8) []byte {
	b := NewBuilder(256)
	typeOff := func() int {
		b.StartObject(0)
		return b.EndObject()
	}()
	nameOff := b.CreateString(name)
	b.StartObject(6)
	b.AddOffset(fName, nameOff, 0)
	b.AddInt8(fNullable, 1, 0)
	b.AddUint8(fTypeType, kind, 0)
	b.AddOffset(fType, typeOff, 0)
	fieldOff := b.EndObject()
	fieldVec := b.CreateOffsetVector([]int{fieldOff})

	b.StartObject(4)
	b.AddInt16(sEndianness, 0, 0)
	b.AddOffset(sFields, fieldVec, 0)
	schemaOff := b.EndObject()

	b.StartObject(4)
	b.AddInt16(mVersion, VersionV5, 0)
	b.AddUint8(mHeaderType, HeaderSchema, 0)
	b.AddOffset(mHeader, schemaOff, 0)
	b.ForceInt64(mBodyLength, 0)
	return b.Finish(b.EndObject())
}

// NodeSpec / BufferSpec describe one record batch body.
type NodeSpec struct {
	Length    int64
	NullCount int64
}

type BufferSpec struct {
	Offset int64
	Length int64
}

func buildRecordBatchTable(b *Builder, rows int64, nodes []NodeSpec, bufs []BufferSpec) int {
	nodeRaw := make([]byte, len(nodes)*16)
	for i, n := range nodes {
		put.PutUint64(nodeRaw[i*16:], uint64(n.Length))
		put.PutUint64(nodeRaw[i*16+8:], uint64(n.NullCount))
	}
	bufRaw := make([]byte, len(bufs)*16)
	for i, bf := range bufs {
		put.PutUint64(bufRaw[i*16:], uint64(bf.Offset))
		put.PutUint64(bufRaw[i*16+8:], uint64(bf.Length))
	}
	nodeVec := b.CreateStruct16Vector(nodeRaw)
	bufVec := b.CreateStruct16Vector(bufRaw)

	b.StartObject(3)
	b.ForceInt64(rbLength, rows)
	b.AddOffset(rbNodes, nodeVec, 0)
	b.AddOffset(rbBuffers, bufVec, 0)
	return b.EndObject()
}

// BuildRecordBatchMetadata emits a Message wrapping a RecordBatch header.
func BuildRecordBatchMetadata(rows int64, nodes []NodeSpec, bufs []BufferSpec, bodyLength int64) []byte {
	b := NewBuilder(1024)
	rbOff := buildRecordBatchTable(b, rows, nodes, bufs)
	b.StartObject(4)
	b.AddInt16(mVersion, VersionV5, 0)
	b.AddUint8(mHeaderType, HeaderRecordBatch, 0)
	b.AddOffset(mHeader, rbOff, 0)
	b.ForceInt64(mBodyLength, bodyLength)
	root := b.EndObject()
	return b.Finish(root)
}

// BuildDictionaryBatchMetadata emits a Message wrapping a DictionaryBatch.
func BuildDictionaryBatchMetadata(id int64, rows int64, nodes []NodeSpec, bufs []BufferSpec, bodyLength int64, isDelta bool) []byte {
	b := NewBuilder(1024)
	rbOff := buildRecordBatchTable(b, rows, nodes, bufs)
	b.StartObject(3)
	b.AddInt64(dbID, id, 0)
	b.AddOffset(dbData, rbOff, 0)
	b.AddInt8(dbIsDelta, b2i8(isDelta), 0)
	dbOff := b.EndObject()

	b.StartObject(4)
	b.AddInt16(mVersion, VersionV5, 0)
	b.AddUint8(mHeaderType, HeaderDictionaryBatch, 0)
	b.AddOffset(mHeader, dbOff, 0)
	b.ForceInt64(mBodyLength, bodyLength)
	root := b.EndObject()
	return b.Finish(root)
}
