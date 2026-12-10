package arrowipc

import "errors"

type fbFieldNode struct {
	length    int64
	nullCount int64
}

type fbBuffer struct {
	offset int64
	length int64
}

// plannedField records where one field's buffers live inside the body.
type plannedField struct {
	field    *Field
	node     fbFieldNode
	validity *fbBuffer // nil when the writer omitted the validity buffer
	buffers  []*fbBuffer
	children []*plannedField
}

func readNodes(t fbTable) ([]fbFieldNode, error) {
	start, n, err := t.vector(rbNodes, 16)
	if err != nil {
		return nil, err
	}
	out := make([]fbFieldNode, n)
	for i := range out {
		p := start + i*16
		out[i] = fbFieldNode{
			length:    int64(le.Uint64(t.buf[p:])),
			nullCount: int64(le.Uint64(t.buf[p+8:])),
		}
	}
	return out, nil
}

func readBuffers(t fbTable) ([]fbBuffer, error) {
	start, n, err := t.vector(rbBuffers, 16)
	if err != nil {
		return nil, err
	}
	out := make([]fbBuffer, n)
	for i := range out {
		p := start + i*16
		out[i] = fbBuffer{
			offset: int64(le.Uint64(t.buf[p:])),
			length: int64(le.Uint64(t.buf[p+8:])),
		}
	}
	return out, nil
}

// countNodes returns the number of FieldNodes a field requires.
func countNodes(f *Field) int {
	n := 1
	for _, c := range f.Children {
		n += countNodes(c)
	}
	return n
}

// expectedBuffers returns the number of non-validity type buffers for a field.
func expectedBuffers(t DataType) int {
	switch t.(type) {
	case NullType, StructType:
		return 0
	case Utf8Type, BinaryType, LargeUtf8Type, LargeBinaryType:
		return 2
	case ListType, LargeListType:
		// Nested types own only their offsets; child buffers belong to the
		// child field node and must not be counted on the parent.
		return 1
	case FixedSizeListType:
		return 0
	default:
		// primitives, bool, FSB, decimal, date/time/timestamp/duration
		return 1
	}
}

// planLayout walks schema fields in pre-order DFS and consumes nodes and
// buffers in the exact order Arrow writers emit them.
func planLayout(field *Field, nodes []fbFieldNode, nodePos *int, bufs []fbBuffer, bufPos *int, bodyLen int) (*plannedField, error) {
	if *nodePos >= len(nodes) {
		return nil, errors.Join(ErrCorrupt, errors.New("not enough field nodes"))
	}
	node := nodes[*nodePos]
	*nodePos++
	if node.length < 0 || node.nullCount < 0 || node.nullCount > node.length {
		return nil, errors.Join(ErrCorrupt, errors.New("invalid field node counts for "+field.Name))
	}

	pf := &plannedField{field: field, node: node}
	// A dictionary-encoded column physically stores its index array, whose
	// buffer layout is always a single primitive values buffer.
	layoutType := underlyingType(field.Type)
	if _, isDict := field.Type.(DictionaryType); isDict {
		layoutType = IntType{}
	}
	typeBufs := expectedBuffers(layoutType)
	_, isNullType := layoutType.(NullType)

	if isNullType {
		// The Null type carries neither validity nor value buffers.
		pf.validity = nil
	} else {
		// Every non-null field emits a validity slot (zero-length if empty).
		if *bufPos >= len(bufs) {
			return nil, errors.Join(ErrCorrupt, errors.New("not enough buffers for field "+field.Name))
		}
		pf.validity = &bufs[*bufPos]
		*bufPos++
	}

	pf.buffers = make([]*fbBuffer, typeBufs)
	for i := 0; i < typeBufs; i++ {
		if *bufPos >= len(bufs) {
			return nil, errors.Join(ErrCorrupt, errors.New("buffer underrun for field "+field.Name))
		}
		pf.buffers[i] = &bufs[*bufPos]
		*bufPos++
	}

	for _, c := range field.Children {
		child, err := planLayout(c, nodes, nodePos, bufs, bufPos, bodyLen)
		if err != nil {
			return nil, err
		}
		pf.children = append(pf.children, child)
	}
	return pf, nil
}

func underlyingType(t DataType) DataType {
	if d, ok := t.(DictionaryType); ok {
		return d.Value
	}
	return t
}

// validateRanges confirms every buffer fits inside the body and offsets are
// 8-byte aligned where the format requires alignment.
func validateRanges(bufs []fbBuffer, bodyLen int) error {
	for i, b := range bufs {
		if b.offset < 0 || b.length < 0 || b.offset+b.length > int64(bodyLen) {
			return errors.Join(ErrCorrupt, errors.New("buffer extends past body"))
		}
		if b.offset%bodyAlign != 0 {
			return errors.Join(ErrCorrupt, errors.New("buffer offset not 8-byte aligned"))
		}
		_ = i
	}
	return nil
}

// validateSchemaFeatures rejects stream features this reader does not decode,
// failing loudly instead of silently misaligning.
func validateSchemaFeatures(schemaTable fbTable, s *Schema) error {
	start, n, err := schemaTable.vector(sfFeatures, 8)
	if err != nil {
		return err
	}
	for i := 0; i < n; i++ {
		feat := int64(le.Uint64(schemaTable.buf[start+i*8:]))
		switch feat {
		case featCompressedBody, featViewTypes, featRunEndEncoded,
			featListView, featLargeListView:
			return errors.Join(ErrUnsupported, errors.New("schema feature flag not supported"))
		}
	}
	return validateFieldTypes(s.Fields)
}

func validateFieldTypes(fields []*Field) error {
	for _, f := range fields {
		switch underlyingType(f.Type).(type) {
		case NullType, BooleanType, IntType, FloatType,
			Utf8Type, LargeUtf8Type, BinaryType, LargeBinaryType,
			FixedSizeBinaryType, DateType, TimeType, TimestampType,
			DurationType, Decimal128Type, Decimal256Type,
			ListType, LargeListType, FixedSizeListType, StructType:
		default:
			return errors.Join(ErrUnsupported, errors.New("unsupported column type for field "+f.Name))
		}
		if f.Dictionary != nil {
			switch f.Dictionary.indexBitWidth {
			case 8, 16, 32, 64:
			default:
				return errors.Join(ErrUnsupported, errors.New("dictionary index width must be 8/16/32/64"))
			}
		}
		if err := validateFieldTypes(f.Children); err != nil {
			return err
		}
	}
	return nil
}
