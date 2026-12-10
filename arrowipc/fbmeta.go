package arrowipc

import "encoding/binary"

var le = binary.LittleEndian

// MetadataVersion (org.apache.arrow.flatbuf.MetadataVersion)
const (
	mvV1 int16 = 0
	mvV2 int16 = 1
	mvV3 int16 = 2
	mvV4 int16 = 3
	mvV5 int16 = 4
)

// Message header table type (org.apache.arrow.flatbuf.MessageHeader)
const (
	mtNone            uint8 = 0
	mtSchema          uint8 = 1
	mtDictionaryBatch uint8 = 2
	mtRecordBatch     uint8 = 3
	mtTensor          uint8 = 4
	mtSparseTensor    uint8 = 5
)

// org.apache.arrow.flatbuf.Type union discriminants
const (
	ttNull            uint8 = 1
	ttInt             uint8 = 2
	ttFloatingPoint   uint8 = 3
	ttBinary          uint8 = 4
	ttUtf8            uint8 = 5
	ttBool            uint8 = 6
	ttDecimal         uint8 = 7
	ttDate            uint8 = 8
	ttTime            uint8 = 9
	ttTimestamp       uint8 = 10
	ttInterval        uint8 = 11
	ttList            uint8 = 12
	ttStruct          uint8 = 13
	ttUnion           uint8 = 14
	ttFixedSizeBinary uint8 = 15
	ttFixedSizeList   uint8 = 16
	ttMap             uint8 = 17
	ttDuration        uint8 = 18
	ttLargeBinary     uint8 = 19
	ttLargeUtf8       uint8 = 20
	ttLargeList       uint8 = 21
	ttRunEndEncoded   uint8 = 22
	ttBinaryView      uint8 = 23
	ttUtf8View        uint8 = 24
	ttListView        uint8 = 25
	ttLargeListView   uint8 = 26
)

// Schema table field ids
const (
	sfEndianness     = 0
	sfFields         = 1
	sfCustomMetadata = 2
	sfFeatures       = 3
)

// Field table field ids
const (
	fldName           = 0
	fldNullable       = 1
	fldTypeType       = 2
	fldType           = 3
	fldDictionary     = 4
	fldChildren       = 5
	fldCustomMetadata = 6
)

// DictionaryEncoding field ids
const (
	deID             = 0
	deIndexType      = 1
	deIsOrdered      = 2
	deDictionaryKind = 3
)

// Int / FloatingPoint / type tables
const (
	intBitWidth = 0
	intIsSigned = 1

	fpPrecision = 0

	decPrecision = 0
	decScale     = 1
	decBitWidth  = 2

	dateUnit = 0

	timeUnit     = 0
	timeBitWidth = 1

	tsUnit     = 0
	tsTimezone = 1

	durUnit = 0

	fsbByteWidth = 0
	fslListSize  = 0
)

// Message field ids
const (
	msgVersion        = 0
	msgHeaderType     = 1
	msgHeader         = 2
	msgBodyLength     = 3
	msgCustomMetadata = 4
)

// RecordBatch field ids
const (
	rbLength        = 0
	rbNodes         = 1
	rbBuffers       = 2
	rbCompression   = 3
	rbVarBufLayouts = 4
)

// DictionaryBatch field ids
const (
	dbID      = 0
	dbData    = 1
	dbIsDelta = 2
)

// FieldNode field ids (struct, stored inline in a vector of tables)
const (
	fnLength    = 0
	fnNullCount = 1
)

// Buffer field ids
const (
	bufOffset = 0
	bufLength = 1
)

// Date / Time / Timestamp / Interval / Duration units
const (
	unitSecond      int16 = 0
	unitMilliSecond int16 = 1
	unitMicroSecond int16 = 2
	unitNanoSecond  int16 = 3

	dateUnitDay   int16 = 0
	dateUnitMilli int16 = 1

	fpHalf   int16 = 0
	fpSingle int16 = 1
	fpDouble int16 = 2
)

// BodyCompressionMethod
const (
	compressionLZ4Frame uint8 = 0
	compressionZSTD     uint8 = 1
)

// Feature flags used in Schema.features
const (
	featDictionaryReplacement int64 = 0
	featCompressedBody        int64 = 1
	featLargeBinaryTypes      int64 = 3
	featLargeUtf8Type         int64 = 4
	featViewTypes             int64 = 6
	featRunEndEncoded         int64 = 7
	featListView              int64 = 9
	featLargeListView         int64 = 10
)
