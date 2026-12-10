package arrowipc

import "errors"

// parseSchema decodes an Arrow Schema flatbuffer table.
func parseSchema(t fbTable) (*Schema, error) {
	start, n, err := t.vector(sfFields, 4)
	if err != nil {
		return nil, err
	}
	s := &Schema{Fields: make([]*Field, 0, n)}
	for i := 0; i < n; i++ {
		offPos := start + i*4
		if offPos+4 > len(t.buf) {
			return nil, errFlatbufferTruncated
		}
		rel := int(le.Uint32(t.buf[offPos:]))
		ft, err := fbTableAt(t.buf, offPos+rel)
		if err != nil {
			return nil, err
		}
		f, err := parseField(ft)
		if err != nil {
			return nil, err
		}
		s.Fields = append(s.Fields, f)
	}
	return s, nil
}

func parseChildren(t fbTable) ([]*Field, error) {
	start, n, err := t.vector(fldChildren, 4)
	if err != nil {
		return nil, err
	}
	out := make([]*Field, 0, n)
	for i := 0; i < n; i++ {
		offPos := start + i*4
		if offPos+4 > len(t.buf) {
			return nil, errFlatbufferTruncated
		}
		rel := int(le.Uint32(t.buf[offPos:]))
		ft, err := fbTableAt(t.buf, offPos+rel)
		if err != nil {
			return nil, err
		}
		f, err := parseField(ft)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, nil
}

func parseField(t fbTable) (*Field, error) {
	name, err := t.stringField(fldName)
	if err != nil {
		return nil, err
	}
	f := &Field{
		Name:     name,
		Nullable: t.i8(fldNullable, 0) != 0,
	}
	typeType := t.u8(fldTypeType, 0)

	if dict, ok, err := t.tableField(fldDictionary); err != nil {
		return nil, err
	} else if ok {
		d, err := parseDictionary(dict)
		if err != nil {
			return nil, err
		}
		f.Dictionary = d
	}

	f.Children, err = parseChildren(t)
	if err != nil {
		return nil, err
	}

	tt, ok, err := t.tableField(fldType)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, errors.New("arrowipc: field " + name + " has no type table")
	}

	f.Type, err = parseType(typeType, tt, f)
	if err != nil {
		return nil, err
	}

	// Dictionary encoding wraps the value type and records the index type.
	if f.Dictionary != nil {
		indexType, err := indexTypeFrom(f.Dictionary, f.Type)
		if err != nil {
			return nil, err
		}
		f.Dictionary.Index = indexType
		f.Dictionary.Value = f.Type
		f.Type = *f.Dictionary
	}
	return f, nil
}

func indexTypeFrom(d *DictionaryType, valueType DataType) (DataType, error) {
	// The index type table is carried inside DictionaryEncoding.indexType.
	if d.indexBitWidth == 0 {
		return IntType{BitWidth: 32, Signed: true}, nil
	}
	return IntType{BitWidth: d.indexBitWidth, Signed: d.indexSigned}, nil
}

func parseDictionary(t fbTable) (*DictionaryType, error) {
	d := &DictionaryType{
		ID:      t.i64(deID, 0),
		Ordered: t.i8(deIsOrdered, 0) != 0,
	}
	if idx, ok, err := t.tableField(deIndexType); err != nil {
		return nil, err
	} else if ok {
		d.indexBitWidth = int(idx.i32(intBitWidth, 32))
		d.indexSigned = idx.i8(intIsSigned, 1) != 0
	} else {
		d.indexBitWidth = 32
		d.indexSigned = true
	}
	return d, nil
}

func parseType(kind uint8, t fbTable, f *Field) (DataType, error) {
	switch kind {
	case ttNull:
		return NullType{}, nil
	case ttBool:
		return BooleanType{}, nil
	case ttInt:
		return IntType{
			BitWidth: int(t.i32(intBitWidth, 32)),
			Signed:   t.i8(intIsSigned, 1) != 0,
		}, nil
	case ttFloatingPoint:
		switch t.i16(fpPrecision, fpSingle) {
		case fpHalf:
			return FloatType{BitWidth: 16}, nil
		case fpSingle:
			return FloatType{BitWidth: 32}, nil
		case fpDouble:
			return FloatType{BitWidth: 64}, nil
		}
		return nil, errors.New("arrowipc: unknown floating point precision")
	case ttUtf8:
		return Utf8Type{}, nil
	case ttLargeUtf8:
		return LargeUtf8Type{}, nil
	case ttBinary:
		return BinaryType{}, nil
	case ttLargeBinary:
		return LargeBinaryType{}, nil
	case ttFixedSizeBinary:
		return FixedSizeBinaryType{ByteWidth: int(t.i32(fsbByteWidth, 0))}, nil
	case ttDate:
		return DateType{Unit: int(t.i16(dateUnit, dateUnitDay))}, nil
	case ttTime:
		return TimeType{Unit: int(t.i16(timeUnit, unitMicroSecond)), BitWidth: int(t.i32(timeBitWidth, 32))}, nil
	case ttTimestamp:
		tz, err := t.stringField(tsTimezone)
		if err != nil {
			return nil, err
		}
		return TimestampType{Unit: int(t.i16(tsUnit, unitMilliSecond)), Timezone: tz}, nil
	case ttDuration:
		return DurationType{Unit: int(t.i16(durUnit, unitMilliSecond))}, nil
	case ttDecimal:
		bw := int(t.i32(decBitWidth, 128))
		d := struct {
			p, s int
		}{int(t.i32(decPrecision, 0)), int(t.i32(decScale, 0))}
		if bw == 256 {
			return Decimal256Type{Precision: d.p, Scale: d.s}, nil
		}
		return Decimal128Type{Precision: d.p, Scale: d.s}, nil
	case ttList:
		if len(f.Children) != 1 {
			return nil, errors.New("arrowipc: list field must have exactly one child")
		}
		return ListType{Elem: f.Children[0]}, nil
	case ttLargeList:
		if len(f.Children) != 1 {
			return nil, errors.New("arrowipc: large list field must have exactly one child")
		}
		return LargeListType{Elem: f.Children[0]}, nil
	case ttFixedSizeList:
		if len(f.Children) != 1 {
			return nil, errors.New("arrowipc: fixed-size list field must have exactly one child")
		}
		return FixedSizeListType{Elem: f.Children[0], ListSize: int(t.i32(fslListSize, 0))}, nil
	case ttStruct:
		return StructType{Fields: f.Children}, nil
	default:
		return nil, errors.New("arrowipc: unsupported type union tag " + itoa(int(kind)))
	}
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	neg := i < 0
	if neg {
		i = -i
	}
	var b [20]byte
	p := len(b)
	for i > 0 {
		p--
		b[p] = byte('0' + i%10)
		i /= 10
	}
	if neg {
		p--
		b[p] = '-'
	}
	return string(b[p:])
}
