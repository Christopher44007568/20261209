package arrowipc

import "errors"

var (
	// ErrEOS marks the clean end of an Arrow IPC stream (EOS marker seen).
	ErrEOS = errors.New("arrowipc: end of stream")
	// ErrTruncated means the stream ended inside a message frame.
	ErrTruncated = errors.New("arrowipc: truncated message frame")
	// ErrBadMagic is returned for a file/magic-prefixed input that is not a
	// streaming IPC source.
	ErrBadMagic = errors.New("arrowipc: not an Arrow IPC stream")
	// ErrUnsupported reports a feature the reader cannot decode.
	ErrUnsupported = errors.New("arrowipc: unsupported feature")
	// ErrCorrupt marks failed structural validation of a message.
	ErrCorrupt = errors.New("arrowipc: corrupt message")
)
