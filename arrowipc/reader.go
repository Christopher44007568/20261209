package arrowipc

import (
	"errors"
	"io"
)

const (
	framePrefix = 4 // continuation marker / metadata length prefix
	bodyAlign   = 8

	legacyV4Marker = 0xFFFFFFFF // also used as continuation marker
	eosMarker      = 0
)

// StreamReader incrementally decodes an Arrow IPC stream from any io.Reader.
// Input may be fed at arbitrary byte boundaries: partial message metadata and
// bodies are buffered internally until a full frame is available. At most one
// message body plus a small header buffer is retained.
type StreamReader struct {
	r       io.Reader
	schema  *Schema
	dicts   map[int64]*Array
	dictDef map[int64]*DictionaryType

	// Scratch space for the next frame; reused across messages.
	metaLenBuf [4]byte
	padBuf     [8]byte
	meta       []byte // flatbuffer metadata bytes
	body       []byte // body bytes of the current message

	// Bytes observed after the EOS marker.
	trailing []byte
	eos      bool
	closed   bool

	// Retained live payload size: current body plus held dictionaries.
	liveBytes int
	maxLive   int
	bodyBytes int
}

// NewStreamReader constructs a reader. The first Schema message is parsed
// eagerly so Schema() is available before the first batch.
func NewStreamReader(r io.Reader) (*StreamReader, error) {
	sr := &StreamReader{
		r:       r,
		dicts:   make(map[int64]*Array),
		dictDef: make(map[int64]*DictionaryType),
	}
	if err := sr.readSchema(); err != nil {
		return nil, err
	}
	return sr, nil
}

// Schema returns the decoded stream schema.
func (s *StreamReader) Schema() *Schema { return s.schema }

// Trailing returns any bytes present after the EOS marker, if any.
func (s *StreamReader) Trailing() []byte { return s.trailing }

// LiveBytes reports currently retained payload bytes (body + dictionaries).
func (s *StreamReader) LiveBytes() int { return s.liveBytes }

// MaxLiveBytes reports the high-water mark of retained payload bytes.
func (s *StreamReader) MaxLiveBytes() int { return s.maxLive }

// readFrame reads one complete (metadata, body) frame, honoring arbitrary
// byte boundaries via io.ReadFull. It returns ok=false at clean EOS.
func (s *StreamReader) readFrame() (meta, body []byte, ok bool, err error) {
	if s.eos {
		return nil, nil, false, ErrEOS
	}
	// First 4 bytes: either 0xFFFFFFFF continuation marker (V5 / V4 stream)
	// or a direct metadata length (legacy encapsulated V4 flatbuffer files).
	if _, err := io.ReadFull(s.r, s.metaLenBuf[:]); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, nil, false, io.EOF
		}
		if errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, nil, false, ErrTruncated
		}
		return nil, nil, false, err
	}
	first := le.Uint32(s.metaLenBuf[:])

	var metaLen uint32
	if first == legacyV4Marker {
		if _, err := io.ReadFull(s.r, s.metaLenBuf[:]); err != nil {
			return nil, nil, false, wrapTruncated(err)
		}
		metaLen = le.Uint32(s.metaLenBuf[:])
		if metaLen == eosMarker {
			s.eos = true
			s.captureTrailing()
			return nil, nil, false, ErrEOS
		}
	} else if first == eosMarker {
		// Some emitters write a bare 0 as EOS without a preceding marker.
		s.eos = true
		s.captureTrailing()
		return nil, nil, false, ErrEOS
	} else {
		// Legacy V4: first word was already the metadata length.
		metaLen = first
	}

	if metaLen == 0 || metaLen > (1<<30) {
		return nil, nil, false, errors.Join(ErrCorrupt, errors.New("invalid metadata length"))
	}

	meta = s.growMeta(int(metaLen))
	if _, err := io.ReadFull(s.r, meta); err != nil {
		return nil, nil, false, wrapTruncated(err)
	}
	if pad := int(metaLen) % bodyAlign; pad != 0 {
		skip := bodyAlign - pad
		if _, err := io.ReadFull(s.r, s.padBuf[:skip]); err != nil {
			return nil, nil, false, wrapTruncated(err)
		}
	}

	bodyLen, perr := peekBodyLength(meta)
	if perr != nil {
		return nil, nil, false, perr
	}
	body = s.growBody(bodyLen)
	if bodyLen > 0 {
		if _, err := io.ReadFull(s.r, body); err != nil {
			return nil, nil, false, wrapTruncated(err)
		}
	}

	// IPC bodies are 8-byte aligned in the stream; the frame's body length
	// already includes writer padding, so no extra skip is needed here.
	return meta, body, true, nil
}

func wrapTruncated(err error) error {
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return ErrTruncated
	}
	return err
}

// captureTrailing stores any bytes that follow an EOS marker.
func (s *StreamReader) captureTrailing() {
	rest, _ := io.ReadAll(s.r)
	if len(rest) > 0 {
		s.trailing = append(s.trailing, rest...)
	}
}

func (s *StreamReader) growMeta(n int) []byte {
	if cap(s.meta) < n {
		s.meta = make([]byte, n)
	}
	s.meta = s.meta[:n]
	return s.meta
}

func (s *StreamReader) growBody(n int) []byte {
	if cap(s.body) < n {
		s.body = make([]byte, n)
	} else {
		s.body = s.body[:n]
	}
	return s.body
}

// peekBodyLength extracts bodyLength from a Message flatbuffer without
// fully validating it, so the body can be read in one allocation.
func peekBodyLength(meta []byte) (int, error) {
	root, err := fbRoot(meta)
	if err != nil {
		return 0, errors.Join(ErrCorrupt, err)
	}
	v := root.i64(msgBodyLength, -1)
	if v < 0 {
		return 0, errors.Join(ErrCorrupt, errors.New("message missing bodyLength"))
	}
	return int(v), nil
}

func (s *StreamReader) account(n int) {
	s.liveBytes += n
	if s.liveBytes > s.maxLive {
		s.maxLive = s.liveBytes
	}
}

// retainBody replaces the previous batch body in the live-memory accounting,
// so only one body is counted at a time.
func (s *StreamReader) retainBody(n int) {
	s.liveBytes += n - s.bodyBytes
	s.bodyBytes = n
	if s.liveBytes > s.maxLive {
		s.maxLive = s.liveBytes
	}
}
