package arrowipc

import "errors"

// concatArrays appends delta dictionary values onto a base dictionary.
// Supports the value types the test streams use; unsupported nested deltas
// are rejected rather than mis-merged.
func concatArrays(base, delta *Array) (*Array, error) {
	out := &Array{
		Type:      base.Type,
		Length:    base.Length + delta.Length,
		NullCount: base.NullCount + delta.NullCount,
	}
	out.Validity = concatValidity(base, delta)

	switch base.Type.(type) {
	case BooleanType:
		out.Bufs = [][]byte{concatBitmaps(base.Bufs[0], base.Length, delta.Bufs[0], delta.Length)}
	case IntType, FloatType, DateType, TimeType, TimestampType, DurationType,
		FixedSizeBinaryType, Decimal128Type, Decimal256Type:
		out.Bufs = [][]byte{append(append([]byte(nil), base.Bufs[0]...), delta.Bufs[0]...)}
	case Utf8Type, BinaryType, LargeUtf8Type, LargeBinaryType:
		ob, data := concatVarWidth(base, delta)
		out.Bufs = [][]byte{ob, data}
	default:
		return nil, errors.Join(ErrUnsupported, errors.New("delta dictionaries for this value type are not supported"))
	}
	return out, nil
}

func concatValidity(base, delta *Array) []byte {
	n := (base.Length + delta.Length + 7) / 8
	out := make([]byte, n)
	copyValidity(out, 0, base)
	copyValidity(out, base.Length, delta)
	return out
}

func copyValidity(dst []byte, offset int, a *Array) {
	if a.Validity == nil {
		for i := 0; i < a.Length; i++ {
			dst[(offset+i)>>3] |= 1 << uint((offset+i)&7)
		}
		return
	}
	for i := 0; i < a.Length; i++ {
		if a.Validity[i>>3]&(1<<uint(i&7)) != 0 {
			dst[(offset+i)>>3] |= 1 << uint((offset+i)&7)
		}
	}
}

func concatBitmaps(b1 []byte, n1 int, b2 []byte, n2 int) []byte {
	n := (n1 + n2 + 7) / 8
	out := make([]byte, n)
	for i := 0; i < n1; i++ {
		if b1[i>>3]&(1<<uint(i&7)) != 0 {
			out[i>>3] |= 1 << uint(i&7)
		}
	}
	for i := 0; i < n2; i++ {
		if b2[i>>3]&(1<<uint(i&7)) != 0 {
			out[(n1+i)>>3] |= 1 << uint((n1+i)&7)
		}
	}
	return out
}

func concatVarWidth(base, delta *Array) (offsets, data []byte) {
	switch base.Type.(type) {
	case Utf8Type, BinaryType:
		data = append(append([]byte(nil), base.Bufs[1]...), delta.Bufs[1]...)
		baseShift := uint32(len(base.Bufs[1]))
		offsets = make([]byte, (base.Length+delta.Length+1)*4)
		for i := 0; i <= base.Length; i++ {
			le.PutUint32(offsets[i*4:], le.Uint32(base.Bufs[0][i*4:]))
		}
		for i := 0; i <= delta.Length; i++ {
			v := le.Uint32(delta.Bufs[0][i*4:]) + baseShift
			le.PutUint32(offsets[(base.Length+i)*4:], v)
		}
	default:
		data = append(append([]byte(nil), base.Bufs[1]...), delta.Bufs[1]...)
		baseShift := uint64(len(base.Bufs[1]))
		offsets = make([]byte, (base.Length+delta.Length+1)*8)
		for i := 0; i <= base.Length; i++ {
			le.PutUint64(offsets[i*8:], le.Uint64(base.Bufs[0][i*8:]))
		}
		for i := 0; i <= delta.Length; i++ {
			v := le.Uint64(delta.Bufs[0][i*8:]) + baseShift
			le.PutUint64(offsets[(base.Length+i)*8:], v)
		}
	}
	return offsets, data
}
