package arrowipc

import (
	"errors"
	"fmt"
)

func (s *StreamReader) buildRecordBatch(msg message, body []byte) (*RecordBatch, error) {
	nodes, err := readNodes(msg.header)
	if err != nil {
		return nil, errors.Join(ErrCorrupt, err)
	}
	bufs, err := readBuffers(msg.header)
	if err != nil {
		return nil, errors.Join(ErrCorrupt, err)
	}
	rowCount := msg.header.i64(rbLength, -1)
	if rowCount < 0 {
		return nil, errors.Join(ErrCorrupt, errors.New("record batch missing length"))
	}
	if msg.bodyLength != int64(len(body)) {
		return nil, errors.Join(ErrCorrupt, fmt.Errorf("declared body %d != framed body %d", msg.bodyLength, len(body)))
	}
	if comp, ok, _ := msg.header.tableField(rbCompression); ok {
		_ = comp
		return nil, errors.Join(ErrUnsupported, errors.New("compressed record batches are not supported"))
	}
	if err := validateRanges(bufs, len(body)); err != nil {
		return nil, err
	}

	expectedNodes := 0
	for _, f := range s.schema.Fields {
		expectedNodes += countNodes(f)
	}
	if len(nodes) != expectedNodes {
		return nil, errors.Join(ErrCorrupt, fmt.Errorf("field node count %d != schema-required %d", len(nodes), expectedNodes))
	}

	nodePos, bufPos := 0, 0
	plans := make([]*plannedField, 0, len(s.schema.Fields))
	for _, f := range s.schema.Fields {
		pf, perr := planLayout(f, nodes, &nodePos, bufs, &bufPos, len(body))
		if perr != nil {
			return nil, perr
		}
		plans = append(plans, pf)
	}
	if nodePos != len(nodes) {
		return nil, errors.Join(ErrCorrupt, errors.New("unconsumed field nodes"))
	}
	if bufPos != len(bufs) {
		return nil, errors.Join(ErrCorrupt, errors.New("unconsumed buffers"))
	}

	rb := &RecordBatch{Rows: int(rowCount), schema: s.schema, Columns: make([]*Array, len(plans))}
	for i, pf := range plans {
		if pf.node.length != rowCount {
			return nil, errors.Join(ErrCorrupt, fmt.Errorf("top-level field %q length %d != batch rows %d",
				pf.field.Name, pf.node.length, rowCount))
		}
		arr, verr := s.buildArray(pf, body)
		if verr != nil {
			return nil, verr
		}
		rb.Columns[i] = arr
	}

	s.retainBody(len(body))
	return rb, nil
}

func bodySlice(body []byte, b *fbBuffer) []byte {
	if b == nil || b.length == 0 {
		return nil
	}
	return body[b.offset : b.offset+b.length]
}

func (s *StreamReader) buildArray(pf *plannedField, body []byte) (*Array, error) {
	field := pf.field
	t := underlyingType(field.Type)
	if d, isDict := field.Type.(DictionaryType); isDict {
		t = d.Index
	}
	a := &Array{
		Type:      field.Type,
		Length:    int(pf.node.length),
		NullCount: int(pf.node.nullCount),
	}
	if pf.validity != nil {
		a.Validity = bodySlice(body, pf.validity)
		need := int((pf.node.length + 7) / 8)
		if len(a.Validity) < need {
			if pf.node.length == 0 && len(a.Validity) == 0 {
				a.Validity = nil
			} else {
				return nil, errors.Join(ErrCorrupt, errors.New("validity bitmap too short for "+field.Name))
			}
		}
	}
	if err := validateNulls(pf, a.Validity); err != nil {
		return nil, err
	}

	for _, b := range pf.buffers {
		a.Bufs = append(a.Bufs, bodySlice(body, b))
	}
	for _, cp := range pf.children {
		child, err := s.buildArray(cp, body)
		if err != nil {
			return nil, err
		}
		a.Children = append(a.Children, child)
	}

	if err := validateArrayBuffers(field.Name, t, a); err != nil {
		return nil, err
	}

	if d, ok := field.Type.(DictionaryType); ok {
		dict, present := s.dicts[d.ID]
		if !present {
			return nil, errors.Join(ErrCorrupt, fmt.Errorf("dictionary id %d used before definition", d.ID))
		}
		a.Dictionary = dict
	}
	return a, nil
}

// validateNulls verifies the declared null count against the bitmap when one
// is present, so a wrong nullCount cannot hide corrupt rows.
func validateNulls(pf *plannedField, bitmap []byte) error {
	if bitmap == nil {
		if _, isNullType := underlyingType(pf.field.Type).(NullType); isNullType {
			return nil
		}
		if pf.node.nullCount != 0 {
			return errors.Join(ErrCorrupt, errors.New("nullCount>0 without validity bitmap: "+pf.field.Name))
		}
		return nil
	}
	var nulls int
	n := int(pf.node.length)
	for i := 0; i < n; i++ {
		if bitmap[i>>3]&(1<<uint(i&7)) == 0 {
			nulls++
		}
	}
	if int64(nulls) != pf.node.nullCount {
		return errors.Join(ErrCorrupt, fmt.Errorf("nullCount mismatch on %s: declared %d, bitmap %d",
			pf.field.Name, pf.node.nullCount, nulls))
	}
	return nil
}

func validateArrayBuffers(name string, t DataType, a *Array) error {
	n := a.Length
	switch v := t.(type) {
	case NullType:
	case BooleanType:
		if len(a.Bufs[0]) < (n+7)/8 {
			return shortBuf(name, "boolean values")
		}
	case IntType:
		if len(a.Bufs[0]) < n*(v.BitWidth/8) {
			return shortBuf(name, "int values")
		}
	case FloatType:
		if len(a.Bufs[0]) < n*(v.BitWidth/8) {
			return shortBuf(name, "float values")
		}
	case FixedSizeBinaryType:
		if len(a.Bufs[0]) < n*v.ByteWidth {
			return shortBuf(name, "fsb values")
		}
	case Decimal128Type:
		if len(a.Bufs[0]) < n*16 {
			return shortBuf(name, "decimal128 values")
		}
	case Decimal256Type:
		if len(a.Bufs[0]) < n*32 {
			return shortBuf(name, "decimal256 values")
		}
	case DateType:
		width := 4
		if v.Unit == DateUnitMilli {
			width = 8
		}
		if len(a.Bufs[0]) < n*width {
			return shortBuf(name, "date values")
		}
	case TimeType:
		if len(a.Bufs[0]) < n*(v.BitWidth/8) {
			return shortBuf(name, "time values")
		}
	case TimestampType, DurationType:
		if len(a.Bufs[0]) < n*8 {
			return shortBuf(name, "timestamp/duration values")
		}
	case Utf8Type, BinaryType:
		if err := checkOffsets32(name, n, a.Bufs[0], len(a.Bufs[1])); err != nil {
			return err
		}
	case LargeUtf8Type, LargeBinaryType:
		if err := checkOffsets64(name, n, a.Bufs[0], len(a.Bufs[1])); err != nil {
			return err
		}
	case ListType:
		if err := checkOffsets32(name, n, a.Bufs[0], a.Children[0].Length); err != nil {
			return err
		}
		if err := checkChildMatch(a.Children[0], int(int32(le.Uint32(a.Bufs[0][n*4:])))); err != nil {
			return err
		}
	case LargeListType:
		if err := checkOffsets64(name, n, a.Bufs[0], a.Children[0].Length); err != nil {
			return err
		}
		if err := checkChildMatch(a.Children[0], int(le.Uint64(a.Bufs[0][n*8:]))); err != nil {
			return err
		}
	case FixedSizeListType:
		if a.Children[0].Length != n*v.ListSize {
			return errors.Join(ErrCorrupt, fmt.Errorf("FSL child length mismatch on %s", name))
		}
	case StructType:
		for _, c := range a.Children {
			if c.Length != n {
				return errors.Join(ErrCorrupt, fmt.Errorf("struct child length mismatch on %s", name))
			}
		}
	default:
		return errors.Join(ErrUnsupported, errors.New("no buffer validation for "+name))
	}
	return nil
}

func checkChildMatch(child *Array, finalOffset int) error {
	if child.Length != finalOffset {
		return errors.Join(ErrCorrupt, fmt.Errorf("list final offset %d != child length %d", finalOffset, child.Length))
	}
	return nil
}

func checkOffsets32(name string, n int, ob []byte, dataLen int) error {
	if len(ob) < (n+1)*4 {
		return shortBuf(name, "int32 offsets")
	}
	prev := int32(0)
	for i := 0; i <= n; i++ {
		v := int32(le.Uint32(ob[i*4:]))
		if v < prev || int(v) > dataLen {
			return errors.Join(ErrCorrupt, fmt.Errorf("int32 offset out of range on %s", name))
		}
		prev = v
	}
	return nil
}

func checkOffsets64(name string, n int, ob []byte, dataLen int) error {
	if len(ob) < (n+1)*8 {
		return shortBuf(name, "int64 offsets")
	}
	prev := int64(0)
	for i := 0; i <= n; i++ {
		v := int64(le.Uint64(ob[i*8:]))
		if v < prev || v > int64(dataLen) {
			return errors.Join(ErrCorrupt, fmt.Errorf("int64 offset out of range on %s", name))
		}
		prev = v
	}
	return nil
}

func shortBuf(name, what string) error {
	return errors.Join(ErrCorrupt, fmt.Errorf("buffer too short for %s (%s)", name, what))
}

func (s *StreamReader) applyDictionary(msg message, body []byte) error {
	id := msg.header.i64(dbID, 0)
	isDelta := msg.header.i8(dbIsDelta, 0) != 0
	def, ok := s.dictDef[id]
	if !ok {
		return errors.Join(ErrCorrupt, fmt.Errorf("dictionary batch for unknown id %d", id))
	}
	// Dictionaries outlive the streaming body buffer, so keep a private copy
	// that later batches cannot overwrite.
	dictBody := make([]byte, len(body))
	copy(dictBody, body)
	body = dictBody
	rbTable, ok2, err := msg.header.tableField(dbData)
	if err != nil || !ok2 {
		return errors.Join(ErrCorrupt, errors.New("dictionary batch missing embedded record batch"))
	}

	// Reuse the record-batch pipeline by wrapping the embedded RB table.
	nodes, err := readNodes(rbTable)
	if err != nil {
		return errors.Join(ErrCorrupt, err)
	}
	bufs, err := readBuffers(rbTable)
	if err != nil {
		return errors.Join(ErrCorrupt, err)
	}
	if err := validateRanges(bufs, len(body)); err != nil {
		return err
	}
	valuesField := &Field{
		Name:     "dict_values",
		Nullable: true,
		Type:     def.Value,
		Children: valueChildren(def.Value),
	}
	nodePos, bufPos := 0, 0
	pf, err := planLayout(valuesField, nodes, &nodePos, bufs, &bufPos, len(body))
	if err != nil {
		return err
	}
	if nodePos != len(nodes) || bufPos != len(bufs) {
		return errors.Join(ErrCorrupt, errors.New("dictionary layout leaves unconsumed nodes/buffers"))
	}
	arr, err := s.buildArray(pf, body)
	if err != nil {
		return err
	}

	if isDelta {
		prev, exists := s.dicts[id]
		if !exists {
			return errors.Join(ErrCorrupt, errors.New("delta dictionary before base dictionary"))
		}
		merged, err := concatArrays(prev, arr)
		if err != nil {
			return err
		}
		s.dicts[id] = merged
	} else {
		if _, exists := s.dicts[id]; exists {
			// Dictionary replacement is an explicit V5 feature.
			s.account(-arrayDeepSize(s.dicts[id]))
		}
		s.dicts[id] = arr
	}
	s.account(arrayDeepSize(arr))
	return nil
}

func valueChildren(t DataType) []*Field {
	switch v := t.(type) {
	case ListType:
		return []*Field{v.Elem}
	case LargeListType:
		return []*Field{v.Elem}
	case FixedSizeListType:
		return []*Field{v.Elem}
	case StructType:
		return v.Fields
	}
	return nil
}

func arrayDeepSize(a *Array) int {
	n := len(a.Validity)
	for _, b := range a.Bufs {
		n += len(b)
	}
	for _, c := range a.Children {
		n += arrayDeepSize(c)
	}
	return n
}
