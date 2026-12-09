package wsasm

import (
	"errors"
	"fmt"
	"io"
	"sync"
)

const defaultReadChunk = 64 << 10

// Conn binds an Assembler to a byte-oriented reader. It is deliberately
// independent of net.Conn so it can be used with TLS, proxies, or test
// transports. Reads must be serialized by one goroutine; writes are locked.
type Conn struct {
	assembler *Assembler
	reader    io.Reader
	writer    io.Writer
	buf       []byte

	writeMu sync.Mutex
}

// NewConn creates a connection reader. Options may include Config,
// MessageHandler, ControlHandler, EventHandler, and an io.Writer.
func NewConn(r io.Reader, options ...any) *Conn {
	cfg := DefaultConfig()
	var mh MessageHandler
	var ch ControlHandler
	var eh EventHandler
	var w io.Writer
	for _, option := range options {
		switch v := option.(type) {
		case Config:
			cfg = v
		case *Config:
			if v != nil {
				cfg = *v
			}
		case int:
			cfg.MaxMessageSize = v
		case MessageHandler:
			mh = v
		case func(Message):
			mh = MessageHandler(v)
		case ControlHandler:
			ch = v
		case func(Control):
			ch = ControlHandler(v)
		case EventHandler:
			eh = v
		case func(Event):
			eh = EventHandler(v)
		case io.Writer:
			w = v
		}
	}
	a := NewAssembler(cfg)
	a.messageHandler = mh
	a.controlHandler = ch
	a.eventHandler = eh
	return &Conn{assembler: a, reader: r, writer: w, buf: make([]byte, defaultReadChunk)}
}

// NewConnWithHandler creates a Conn whose complete messages go to h.
func NewConnWithHandler(r io.Reader, cfg Config, h MessageHandler) *Conn {
	return NewConn(r, cfg, h)
}

// Assembler exposes the underlying incremental assembler.
func (c *Conn) Assembler() *Assembler {
	return c.assembler
}

// Run reads until a Close frame, EOF, or an error. A read ending before a
// Close frame is reported as an abnormal close and never releases a partial
// message.
func (c *Conn) Run() error {
	for {
		n, readErr := c.reader.Read(c.buf)
		if n > 0 {
			if err := c.assembler.Feed(c.buf[:n]); err != nil {
				c.assembler.CloseWithError(err)
				return err
			}
			if c.assembler.Closed() {
				return nil
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				if c.assembler.Closed() {
					return nil
				}
				err := fmt.Errorf("%w: %w", ErrAbnormalClose, io.ErrUnexpectedEOF)
				c.assembler.CloseWithError(err)
				return err
			}
			err := fmt.Errorf("%w: %w", ErrAbnormalClose, readErr)
			c.assembler.CloseWithError(err)
			return err
		}
		if n == 0 {
			continue
		}
		if c.assembler.Closed() {
			return nil
		}
	}
}

// ReadLoop is an alias for Run.
func (c *Conn) ReadLoop() error { return c.Run() }

// Serve is an alias for Run.
func (c *Conn) Serve() error { return c.Run() }

// ReadMessage reads until one complete data message is available. Do not use
// this method together with a MessageHandler, because the handler consumes
// messages instead of queueing them.
func (c *Conn) ReadMessage() (Message, error) {
	for {
		if msg, ok := c.assembler.NextMessage(); ok {
			return msg, nil
		}
		if c.assembler.Closed() {
			return Message{}, ErrClosed
		}
		n, err := c.reader.Read(c.buf)
		if n > 0 {
			if feedErr := c.assembler.Feed(c.buf[:n]); feedErr != nil {
				c.assembler.CloseWithError(feedErr)
				return Message{}, feedErr
			}
		}
		if err != nil {
			if c.assembler.Closed() {
				return Message{}, ErrClosed
			}
			if errors.Is(err, io.EOF) {
				err = fmt.Errorf("%w: %w", ErrAbnormalClose, io.ErrUnexpectedEOF)
			} else {
				err = fmt.Errorf("%w: %w", ErrAbnormalClose, err)
			}
			c.assembler.CloseWithError(err)
			return Message{}, err
		}
	}
}

// NextMessage is an alias for ReadMessage.
func (c *Conn) NextMessage() (Message, error) { return c.ReadMessage() }

// ReadFrom feeds r until EOF or a fatal protocol error.
func (a *Assembler) ReadFrom(r io.Reader) (int64, error) {
	buf := make([]byte, defaultReadChunk)
	var total int64
	for {
		n, err := r.Read(buf)
		if n > 0 {
			total += int64(n)
			if feedErr := a.Feed(buf[:n]); feedErr != nil {
				a.CloseWithError(feedErr)
				return total, feedErr
			}
			if a.Closed() {
				return total, nil
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				if a.Closed() {
					return total, nil
				}
				err = fmt.Errorf("%w: %w", ErrAbnormalClose, io.ErrUnexpectedEOF)
				a.CloseWithError(err)
				return total, err
			}
			err = fmt.Errorf("%w: %w", ErrAbnormalClose, err)
			a.CloseWithError(err)
			return total, err
		}
	}
}

// WriteFrame writes one unmasked server frame.
func (c *Conn) WriteFrame(op OpCode, fin bool, payload []byte) error {
	if c.writer == nil {
		return errors.New("wsasm: connection has no writer")
	}
	frame, err := EncodeFrame(FrameHeader{Fin: fin, Opcode: op}, payload)
	if err != nil {
		return err
	}
	c.writeMu.Lock()
	_, err = c.writer.Write(frame)
	c.writeMu.Unlock()
	return err
}

// WriteMessage writes a complete text or binary message in one frame.
func (c *Conn) WriteMessage(op OpCode, payload []byte) error {
	if op != Text && op != Binary {
		return protocolError("WriteMessage requires text or binary")
	}
	return c.WriteFrame(op, true, payload)
}

// WriteControl writes a ping, pong, or close frame.
func (c *Conn) WriteControl(op OpCode, payload []byte) error {
	switch op {
	case Ping, Pong, CloseMessage:
	default:
		return protocolError("WriteControl requires ping, pong, or close")
	}
	return c.WriteFrame(op, true, payload)
}

// WritePing sends a ping with payload.
func (c *Conn) WritePing(payload []byte) error {
	return c.WriteControl(Ping, payload)
}

// WritePong sends a pong with payload.
func (c *Conn) WritePong(payload []byte) error {
	return c.WriteControl(Pong, payload)
}

// Close sends an empty Close frame and releases local partial state.
func (c *Conn) Close() error {
	err := c.WriteControl(CloseMessage, nil)
	if closeErr := c.assembler.Close(); closeErr != nil {
		return closeErr
	}
	return err
}
