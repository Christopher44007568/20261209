package arrowipc

import "fmt"

// DataType describes a single Arrow logical type.
type DataType interface {
	typeName() string
}

type NullType struct{}
type BooleanType struct{}
type IntType struct {
	BitWidth int
	Signed   bool
}
type FloatType struct {
	BitWidth int // 16, 32 or 64
}
type Utf8Type struct{}
type LargeUtf8Type struct{}
type BinaryType struct{}
type LargeBinaryType struct{}
type FixedSizeBinaryType struct {
	ByteWidth int
}
type DateType struct {
	Unit int // DateUnitDay (32-bit) or DateUnitMilli (64-bit)
}
type TimeType struct {
	Unit     int
	BitWidth int
}
type TimestampType struct {
	Unit     int
	Timezone string
}
type DurationType struct {
	Unit int
}
type Decimal128Type struct {
	Precision int
	Scale     int
}
type Decimal256Type struct {
	Precision int
	Scale     int
}
type ListType struct {
	Elem *Field
}
type LargeListType struct {
	Elem *Field
}
type FixedSizeListType struct {
	Elem     *Field
	ListSize int
}
type StructType struct {
	Fields []*Field
}
type DictionaryType struct {
	Index         DataType
	Value         DataType
	ID            int64
	Ordered       bool
	indexBitWidth int
	indexSigned   bool
}

func (NullType) typeName() string            { return "null" }
func (BooleanType) typeName() string         { return "bool" }
func (IntType) typeName() string             { return "int" }
func (FloatType) typeName() string           { return "float" }
func (Utf8Type) typeName() string            { return "utf8" }
func (LargeUtf8Type) typeName() string       { return "large_utf8" }
func (BinaryType) typeName() string          { return "binary" }
func (LargeBinaryType) typeName() string     { return "large_binary" }
func (FixedSizeBinaryType) typeName() string { return "fixed_size_binary" }
func (DateType) typeName() string            { return "date" }
func (TimeType) typeName() string            { return "time" }
func (TimestampType) typeName() string       { return "timestamp" }
func (DurationType) typeName() string        { return "duration" }
func (Decimal128Type) typeName() string      { return "decimal128" }
func (Decimal256Type) typeName() string      { return "decimal256" }
func (ListType) typeName() string            { return "list" }
func (LargeListType) typeName() string       { return "large_list" }
func (FixedSizeListType) typeName() string   { return "fixed_size_list" }
func (StructType) typeName() string          { return "struct" }
func (DictionaryType) typeName() string      { return "dictionary" }

// Unit/kind constants exposed by the package.
const (
	UnitSecond = iota
	UnitMilliSecond
	UnitMicroSecond
	UnitNanoSecond

	DateUnitDay = iota
	DateUnitMilli
)

// Field is a named, typed column with optional dictionary encoding.
type Field struct {
	Name       string
	Nullable   bool
	Type       DataType
	Dictionary *DictionaryType // non-nil when the field is dictionary encoded
	Children   []*Field
}

// Schema is the ordered collection of top-level fields of a stream.
type Schema struct {
	Fields []*Field
}

// FieldIndex returns the position of a column by name, or -1.
func (s *Schema) FieldIndex(name string) int {
	for i, f := range s.Fields {
		if f.Name == name {
			return i
		}
	}
	return -1
}

// FieldByName returns the field with the given name, or nil.
func (s *Schema) FieldByName(name string) *Field {
	if i := s.FieldIndex(name); i >= 0 {
		return s.Fields[i]
	}
	return nil
}

func typeString(t DataType) string {
	switch v := t.(type) {
	case IntType:
		return fmt.Sprintf("int%d", v.BitWidth)
	case FloatType:
		return fmt.Sprintf("float%d", v.BitWidth)
	case Decimal128Type:
		return fmt.Sprintf("decimal128(%d,%d)", v.Precision, v.Scale)
	case Decimal256Type:
		return fmt.Sprintf("decimal256(%d,%d)", v.Precision, v.Scale)
	default:
		return t.typeName()
	}
}

// TypeName returns a human-readable name for a logical type.
func TypeName(t DataType) string { return typeString(t) }
