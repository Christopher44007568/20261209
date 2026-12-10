package arrowipc

import (
	"errors"
	"io"
)

// readSchema consumes frames until the leading Schema message.
func (s *StreamReader) readSchema() error {
	for {
		meta, body, _, err := s.readFrame()
		if err != nil {
			return err
		}
		_ = body
		msg, err := decodeMessage(meta)
		if err != nil {
			return err
		}
		if msg.headerType == mtSchema {
			schema, err := parseSchema(msg.header)
			if err != nil {
				return err
			}
			if err := validateSchemaFeatures(msg.header, schema); err != nil {
				return err
			}
			s.schema = schema
			s.indexDictionaries(schema.Fields)
			return nil
		}
		// Tolerate interspersed custom/unknown messages before schema.
	}
}

type message struct {
	version    int16
	headerType uint8
	header     fbTable
	bodyLength int64
}

func decodeMessage(meta []byte) (message, error) {
	root, err := fbRoot(meta)
	if err != nil {
		return message{}, errors.Join(ErrCorrupt, err)
	}
	m := message{
		version:    root.i16(msgVersion, -1),
		headerType: root.u8(msgHeaderType, mtNone),
		bodyLength: root.i64(msgBodyLength, 0),
	}
	if m.version < mvV4 || m.version > mvV5 {
		return m, errors.Join(ErrUnsupported, errors.New("metadata version not V4/V5"))
	}
	h, ok, err := root.tableField(msgHeader)
	if err != nil {
		return m, errors.Join(ErrCorrupt, err)
	}
	if !ok {
		if m.headerType != mtNone {
			return m, errors.Join(ErrCorrupt, errors.New("message header missing"))
		}
		return m, nil
	}
	m.header = h
	return m, nil
}

func (s *StreamReader) indexDictionaries(fields []*Field) {
	for _, f := range fields {
		if d, ok := f.Type.(DictionaryType); ok {
			s.dictDef[d.ID] = &d
		}
		s.indexDictionaries(f.Children)
	}
}

// Next returns the next validated record batch. io.EOF is returned when the
// stream is exhausted without an explicit EOS marker; ErrEOS when it is not.
func (s *StreamReader) Next() (*RecordBatch, error) {
	for {
		meta, body, ok, err := s.readFrame()
		if err != nil {
			if errors.Is(err, ErrEOS) {
				return nil, ErrEOS
			}
			if errors.Is(err, io.EOF) {
				return nil, io.EOF
			}
			return nil, err
		}
		if !ok {
			continue
		}
		msg, err := decodeMessage(meta)
		if err != nil {
			return nil, err
		}
		switch msg.headerType {
		case mtSchema:
			// A repeated schema must be identical; refresh index map.
			schema, perr := parseSchema(msg.header)
			if perr != nil {
				return nil, perr
			}
			if !schemasEqual(s.schema, schema) {
				return nil, errors.Join(ErrCorrupt, errors.New("in-stream schema change is not allowed"))
			}
			continue
		case mtDictionaryBatch:
			if err := s.applyDictionary(msg, body); err != nil {
				return nil, err
			}
			continue
		case mtRecordBatch:
			return s.buildRecordBatch(msg, body)
		default:
			// Unknown header types (tensor etc.) are skipped; their bodies
			// have already been consumed by the framer.
			continue
		}
	}
}

func schemasEqual(a, b *Schema) bool {
	if a == nil || b == nil || len(a.Fields) != len(b.Fields) {
		return false
	}
	for i := range a.Fields {
		if a.Fields[i].Name != b.Fields[i].Name ||
			typeString(a.Fields[i].Type) != typeString(b.Fields[i].Type) {
			return false
		}
	}
	return true
}
