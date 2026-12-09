package wsasm

import (
	"errors"
	"fmt"
	"sync"
	"unicode/utf8"
)

const defaultMaxMessageSize = 8 << 20

var (
	ErrClosed        = errors.New("wsasm: assembler closed")
	ErrMessageTooBig = errors.New("wsasm: message too large")
	ErrFrameTooBig   = errors.New("wsasm: frame payload too large")
	ErrNoMessage     = errors.New("wsasm: no complete message")
	ErrAbnormalClose = errors.New("wsasm: abnormal close")
	ErrInvalidUTF8   = errors.New("wsasm: invalid UTF-8 text message")
	ErrInvalidClose  = errors.New("wsasm: invalid close frame")
)

// Config controls per-connection limits. A zero limit selects the default.
type Config struct {
	MaxMessageSize      int
	MaxFramePayloadSize int
	RequireMask         bool
	ValidateUTF8        bool
}

// DefaultConfig returns limits suitable for a general-purpose server.
func DefaultConfig() Config {
	return Config{MaxMessageSize: defaultMaxMessageSize, ValidateUTF8: true}
}

func (c Config) normalized() Config {
	if c.MaxMessageSize <= 0 {
		c.MaxMessageSize = defaultMaxMessageSize
	}
	return c
}

// Message is one complete text or binary message.
type Message struct {
	Type    OpCode
	Opcode  OpCode
	Data    []byte
	Payload []byte
	Text    bool
}

// Bytes returns the message payload.
func (m Message) Bytes() []byte {
	return m.Data
}

// Control is a ping, pong, or close frame. Control frames may occur between
// fragments without disturbing the message being assembled.
type Control struct {
	Type    OpCode
	Opcode  OpCode
	Data    []byte
	Payload []byte
	Close   *CloseFrame
}

// ControlFrame is an alias kept for callers that prefer the explicit name.
type ControlFrame = Control

// CloseFrame is the decoded close payload.
type CloseFrame struct {
	Code   uint16
	Reason string
}

// MessageHandler receives each complete message exactly once.
type MessageHandler func(Message)

// DataHandler is an alias for MessageHandler.
type DataHandler = MessageHandler

// ControlHandler receives control frames in wire order.
type ControlHandler func(Control)

// EventKind identifies the kind of Event.
type EventKind uint8

const (
	EventMessage EventKind = iota + 1
	EventControl
	EventAbnormalClose
)

// Event is an optional unified callback representation.
type Event struct {
	Kind    EventKind
	Message *Message
	Control *Control
	Err     error
}

// EventHandler receives every message, control frame, and abnormal close.
type EventHandler func(Event)

// Stats is a consistent snapshot of assembler counters.
type Stats struct {
	BytesIn           uint64
	FramesIn          uint64
	Messages          uint64
	ControlFrames     uint64
	Fragments         uint64
	DroppedMessages   uint64
	BufferedBytes     int64
	PeakBufferedBytes int64
	Broken            bool
	Closed            bool
}

type messageState struct {
	data       []byte
	opcode     OpCode
	fragmented bool
	started    bool
}

type frameState struct {
	header    FrameHeader
	remaining uint64
	consumed  uint64
	control   bool
	payload   []byte
}

// Assembler incrementally consumes one WebSocket byte stream. Feed calls for
// one connection must be serialized; the internal lock also makes snapshots
// and Close safe from other goroutines.
type Assembler struct {
	mu sync.Mutex

	cfg            Config
	messageHandler MessageHandler
	controlHandler ControlHandler
	eventHandler   EventHandler

	headerFill int
	header     [maxHeaderSize]byte
	frame      *frameState
	message    messageState

	messages []Message
	controls []Control

	broken       error
	closed       bool
	closeSeen    bool
	abnormalSent bool
	stats        Stats
}

// NewAssembler accepts a Config, a positive message-size limit, or a handler.
// With no arguments it uses DefaultConfig.
func NewAssembler(options ...any) *Assembler {
	cfg := DefaultConfig()
	var mh MessageHandler
	var ch ControlHandler
	var eh EventHandler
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
		case int64:
			cfg.MaxMessageSize = int(v)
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
		}
	}
	cfg = cfg.normalized()
	return &Assembler{cfg: cfg, messageHandler: mh, controlHandler: ch, eventHandler: eh}
}

// New accepts the same options as NewAssembler.
func New(options ...any) *Assembler {
	return NewAssembler(options...)
}

// NewAssemblerWithConfig is an explicit Config constructor.
func NewAssemblerWithConfig(cfg Config) *Assembler {
	return NewAssembler(cfg)
}

// NewAssemblerWithHandler is an explicit Config-plus-callback constructor.
func NewAssemblerWithHandler(cfg Config, h MessageHandler) *Assembler {
	return NewAssembler(cfg, h)
}

// NewWithHandler returns an assembler that invokes h for each message.
func NewWithHandler(cfg Config, h MessageHandler) *Assembler {
	return NewAssembler(cfg, h)
}

// SetMessageHandler replaces the message callback.
func (a *Assembler) SetMessageHandler(h MessageHandler) {
	a.mu.Lock()
	a.messageHandler = h
	a.mu.Unlock()
}

// SetControlHandler replaces the control-frame callback.
func (a *Assembler) SetControlHandler(h ControlHandler) {
	a.mu.Lock()
	a.controlHandler = h
	a.mu.Unlock()
}

// SetEventHandler installs a callback that sees all assembler events.
func (a *Assembler) SetEventHandler(h EventHandler) {
	a.mu.Lock()
	a.eventHandler = h
	a.mu.Unlock()
}

// OnMessage is an alias for SetMessageHandler.
func (a *Assembler) OnMessage(h MessageHandler) { a.SetMessageHandler(h) }

// OnControl is an alias for SetControlHandler.
func (a *Assembler) OnControl(h ControlHandler) { a.SetControlHandler(h) }

func (a *Assembler) emitMessageLocked(m Message) {
	a.stats.Messages++
	if a.messageHandler != nil {
		a.messageHandler(m)
	} else {
		a.messages = append(a.messages, m)
	}
	if a.eventHandler != nil {
		msg := m
		a.eventHandler(Event{Kind: EventMessage, Message: &msg})
	}
}

func (a *Assembler) emitControlLocked(c Control) {
	a.stats.ControlFrames++
	if a.controlHandler != nil {
		a.controlHandler(c)
	} else {
		a.controls = append(a.controls, c)
	}
	if a.eventHandler != nil {
		ctrl := c
		a.eventHandler(Event{Kind: EventControl, Control: &ctrl})
	}
}

func (a *Assembler) emitAbnormalLocked(err error) {
	if a.abnormalSent || a.eventHandler == nil {
		return
	}
	a.abnormalSent = true
	a.eventHandler(Event{Kind: EventAbnormalClose, Err: err})
}

func (a *Assembler) noteBufferLocked() {
	var controlCap int
	if a.frame != nil {
		controlCap = cap(a.frame.payload)
	}
	live := int64(cap(a.message.data) + controlCap)
	if live > a.stats.PeakBufferedBytes {
		a.stats.PeakBufferedBytes = live
	}
}

func (a *Assembler) releaseMessageLocked() {
	a.message = messageState{}
	a.noteBufferLocked()
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func minUint64(a, b uint64) uint64 {
	if a < b {
		return a
	}
	return b
}

func (a *Assembler) failLocked(err error) error {
	if a.broken == nil {
		a.broken = err
	}
	if a.message.started {
		a.stats.DroppedMessages++
	}
	a.releaseMessageLocked()
	a.frame = nil
	a.headerFill = 0
	a.emitAbnormalLocked(err)
	return err
}

func (a *Assembler) sizeError(kind error, size, limit int) error {
	return fmt.Errorf("%w: %d > %d", kind, size, limit)
}

// Feed consumes an arbitrary chunk of the WebSocket byte stream. Chunks may
// split headers or payloads anywhere; complete messages are delivered before
// Feed returns.
func (a *Assembler) Feed(chunk []byte) error {
	a.mu.Lock()
	defer a.mu.Unlock()

	if a.closed {
		return ErrClosed
	}
	if a.broken != nil {
		return a.broken
	}
	a.stats.BytesIn += uint64(len(chunk))
	pos := 0
	for !a.closed {
		if a.frame == nil {
			if a.headerFill < 2 {
				if pos >= len(chunk) {
					break
				}
				n := minInt(2-a.headerFill, len(chunk)-pos)
				copy(a.header[a.headerFill:], chunk[pos:pos+n])
				a.headerFill += n
				pos += n
				if a.headerFill < 2 {
					break
				}
			}
			h, _, missing, err := parseFrameHeader(a.header[:a.headerFill])
			if errors.Is(err, ErrIncomplete) {
				if pos >= len(chunk) {
					break
				}
				n := minInt(missing, len(chunk)-pos)
				copy(a.header[a.headerFill:a.headerFill+n], chunk[pos:pos+n])
				a.headerFill += n
				pos += n
				continue
			}
			a.headerFill = 0
			if err != nil {
				return a.failLocked(err)
			}
			if err := a.beginFrameLocked(h); err != nil {
				return a.failLocked(err)
			}
		}

		if a.frame.remaining == 0 {
			if err := a.finishFrameLocked(); err != nil {
				return a.failLocked(err)
			}
			continue
		}

		if pos >= len(chunk) {
			break
		}
		n := minInt(int(a.frame.remaining), len(chunk)-pos)
		if n > 0 {
			a.copyFramePayloadLocked(chunk[pos : pos+n])
			pos += n
		}
		if a.frame.remaining == 0 {
			if err := a.finishFrameLocked(); err != nil {
				return a.failLocked(err)
			}
		}
	}
	return nil
}

// FeedFrame is an alias for Feed.
func (a *Assembler) FeedFrame(frame []byte) error { return a.Feed(frame) }

// Write is an alias for Feed.
func (a *Assembler) Write(chunk []byte) error { return a.Feed(chunk) }

// Push is an alias for Feed.
func (a *Assembler) Push(chunk []byte) error { return a.Feed(chunk) }

// Append is an alias for Feed.
func (a *Assembler) Append(chunk []byte) error { return a.Feed(chunk) }

// Read is an alias for Feed.
func (a *Assembler) Read(chunk []byte) error { return a.Feed(chunk) }

// Process is an alias for Feed.
func (a *Assembler) Process(chunk []byte) error { return a.Feed(chunk) }

func (a *Assembler) beginFrameLocked(h FrameHeader) error {
	if h.RSV1 || h.RSV2 || h.RSV3 {
		return protocolError("reserved bits are not supported")
	}
	if !ValidOpcode(h.Opcode) {
		return protocolError("unknown opcode 0x%x", h.Opcode)
	}
	if h.IsControl() {
		if !h.Fin {
			return protocolError("fragmented control frame")
		}
		if h.PayloadLen > maxControlPayload {
			return protocolError("control payload %d exceeds 125", h.PayloadLen)
		}
	} else if a.cfg.MaxFramePayloadSize > 0 && h.PayloadLen > uint64(a.cfg.MaxFramePayloadSize) {
		return a.sizeError(ErrFrameTooBig, int(h.PayloadLen), a.cfg.MaxFramePayloadSize)
	}
	if a.cfg.RequireMask && !h.Masked {
		return protocolError("unmasked client frame")
	}

	a.stats.FramesIn++
	f := &frameState{header: h, remaining: h.PayloadLen, control: h.IsControl()}
	if f.control {
		f.payload = make([]byte, int(h.PayloadLen))
		a.frame = f
		a.noteBufferLocked()
		return nil
	}
	if err := a.beginDataFrameLocked(h); err != nil {
		return err
	}
	a.stats.Fragments++
	a.frame = f
	a.noteBufferLocked()
	return nil
}

func (a *Assembler) beginDataFrameLocked(h FrameHeader) error {
	switch h.Opcode {
	case Text, Binary:
		if a.message.started {
			return protocolError("new data frame while a fragmented message is open")
		}
		a.message = messageState{
			opcode:     h.Opcode,
			fragmented: !h.Fin,
			started:    true,
		}
	case Continuation:
		if !a.message.started {
			return protocolError("continuation frame without an open message")
		}
	default:
		return protocolError("invalid data opcode 0x%x", h.Opcode)
	}

	oldLen := len(a.message.data)
	remaining := a.cfg.MaxMessageSize - oldLen
	if h.PayloadLen > uint64(remaining) {
		reported := oldLen + int(minUint64(h.PayloadLen, uint64(a.cfg.MaxMessageSize)))
		return a.sizeError(ErrMessageTooBig, reported, a.cfg.MaxMessageSize)
	}
	need := uint64(oldLen) + h.PayloadLen
	if err := a.growMessageLocked(int(need)); err != nil {
		return err
	}
	a.message.data = a.message.data[:int(need)]
	return nil
}

func (a *Assembler) growMessageLocked(need int) error {
	if need <= cap(a.message.data) {
		return nil
	}
	if need > a.cfg.MaxMessageSize {
		return a.sizeError(ErrMessageTooBig, need, a.cfg.MaxMessageSize)
	}
	oldCap := cap(a.message.data)
	newCap := oldCap << 1
	if newCap < need {
		newCap = need
	}
	if newCap > a.cfg.MaxMessageSize {
		newCap = a.cfg.MaxMessageSize
	}
	if oldCap > 0 {
		live := int64(oldCap+newCap) + int64(cap(a.framePayloadLocked()))
		if live > a.stats.PeakBufferedBytes {
			a.stats.PeakBufferedBytes = live
		}
	}
	buf := make([]byte, len(a.message.data), newCap)
	copy(buf, a.message.data)
	a.message.data = buf
	a.noteBufferLocked()
	return nil
}

func (a *Assembler) framePayloadLocked() []byte {
	if a.frame == nil {
		return nil
	}
	return a.frame.payload
}

func (a *Assembler) copyFramePayloadLocked(src []byte) {
	f := a.frame
	n := len(src)
	offset := int(f.consumed)
	if f.control {
		dst := f.payload[offset : offset+n]
		if f.header.Masked {
			maskCopy(dst, src, f.header.Mask, offset)
		} else {
			copy(dst, src)
		}
	} else {
		start := len(a.message.data) - int(f.remaining)
		dst := a.message.data[start : start+n]
		if f.header.Masked {
			maskCopy(dst, src, f.header.Mask, offset)
		} else {
			copy(dst, src)
		}
	}
	f.consumed += uint64(n)
	f.remaining -= uint64(n)
}

func (a *Assembler) finishFrameLocked() error {
	f := a.frame
	a.frame = nil
	if f.control {
		return a.finishControlLocked(f)
	}
	if !f.header.Fin {
		a.noteBufferLocked()
		return nil
	}
	return a.finishMessageLocked()
}

func (a *Assembler) finishMessageLocked() error {
	if !a.message.started {
		return protocolError("completed frame has no message")
	}
	payload := a.message.data
	opcode := a.message.opcode
	if opcode == Text && a.cfg.ValidateUTF8 && !utf8.Valid(payload) {
		a.stats.DroppedMessages++
		a.releaseMessageLocked()
		return fmt.Errorf("%w: %w: invalid text payload", ErrProtocol, ErrInvalidUTF8)
	}
	msg := Message{Type: opcode, Opcode: opcode, Data: payload, Payload: payload, Text: opcode == Text}
	a.releaseMessageLocked()
	a.emitMessageLocked(msg)
	return nil
}

func (a *Assembler) finishControlLocked(f *frameState) error {
	payload := f.payload
	c := Control{Type: f.header.Opcode, Opcode: f.header.Opcode, Data: payload, Payload: payload}
	if f.header.Opcode == CloseMessage {
		closeFrame, err := parseCloseFrame(payload)
		if err != nil {
			return err
		}
		c.Close = closeFrame
		a.emitControlLocked(c)
		if a.message.started {
			a.stats.DroppedMessages++
			a.releaseMessageLocked()
		}
		a.closed = true
		a.closeSeen = true
		a.noteBufferLocked()
		return nil
	}
	a.emitControlLocked(c)
	a.noteBufferLocked()
	return nil
}

func parseCloseFrame(payload []byte) (*CloseFrame, error) {
	if len(payload) == 0 {
		return &CloseFrame{Code: 1005}, nil
	}
	if len(payload) == 1 {
		return nil, fmt.Errorf("%w: %w: one-byte close payload", ErrProtocol, ErrInvalidClose)
	}
	code := uint16(payload[0])<<8 | uint16(payload[1])
	if !validCloseCode(code) {
		return nil, fmt.Errorf("%w: %w: status code %d", ErrProtocol, ErrInvalidClose, code)
	}
	reason := payload[2:]
	if !utf8.Valid(reason) {
		return nil, fmt.Errorf("%w: %w: reason is not UTF-8", ErrProtocol, ErrInvalidClose)
	}
	return &CloseFrame{Code: code, Reason: string(reason)}, nil
}

func validCloseCode(code uint16) bool {
	switch code {
	case 1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014:
		return true
	}
	return code >= 3000 && code <= 4999
}

// NextMessage removes and returns the oldest complete message.
func (a *Assembler) NextMessage() (Message, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.messages) == 0 {
		return Message{}, false
	}
	msg := a.messages[0]
	clear(a.messages[:1])
	a.messages = a.messages[1:]
	return msg, true
}

// Next is an alias for NextMessage.
func (a *Assembler) Next() (Message, bool) { return a.NextMessage() }

// PopMessage is an alias for NextMessage.
func (a *Assembler) PopMessage() (Message, bool) { return a.NextMessage() }

// TakeMessage is an alias for NextMessage.
func (a *Assembler) TakeMessage() (Message, bool) { return a.NextMessage() }

// Messages drains all currently queued complete messages.
func (a *Assembler) Messages() []Message {
	a.mu.Lock()
	defer a.mu.Unlock()
	out := a.messages
	a.messages = nil
	return out
}

// NextControl removes and returns the oldest queued control frame.
func (a *Assembler) NextControl() (Control, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.controls) == 0 {
		return Control{}, false
	}
	control := a.controls[0]
	clear(a.controls[:1])
	a.controls = a.controls[1:]
	return control, true
}

// Controls drains all currently queued control frames.
func (a *Assembler) Controls() []Control {
	a.mu.Lock()
	defer a.mu.Unlock()
	out := a.controls
	a.controls = nil
	return out
}

// Stats returns a consistent snapshot.
func (a *Assembler) Stats() Stats {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.stats
	s.BufferedBytes = int64(cap(a.message.data) + cap(a.framePayloadLocked()))
	if s.BufferedBytes > s.PeakBufferedBytes {
		s.PeakBufferedBytes = s.BufferedBytes
	}
	s.Broken = a.broken != nil
	s.Closed = a.closed
	return s
}

// PendingBytes reports the capacity currently reserved for partial payloads.
func (a *Assembler) PendingBytes() int {
	s := a.Stats()
	return int(s.BufferedBytes)
}

// BufferedBytes reports the currently reserved partial-message capacity.
func (a *Assembler) BufferedBytes() int64 {
	return a.Stats().BufferedBytes
}

// PeakBufferedBytes reports the lifetime peak reserved capacity.
func (a *Assembler) PeakBufferedBytes() int64 {
	return a.Stats().PeakBufferedBytes
}

// Error returns the fatal protocol or transport error, if any.
func (a *Assembler) Error() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.broken
}

// Broken reports whether the stream lost synchronisation.
func (a *Assembler) Broken() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.broken != nil
}

// Closed reports whether a close frame was received or Close was called.
func (a *Assembler) Closed() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.closed
}

// Close releases partial state without delivering an incomplete message. It
// does not turn an otherwise synchronized stream into a protocol failure.
func (a *Assembler) Close() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.closed {
		return nil
	}
	a.terminateLocked(ErrAbnormalClose, false)
	return nil
}

// CloseWithError records a transport failure and releases partial state.
func (a *Assembler) CloseWithError(err error) error {
	if err == nil {
		err = ErrAbnormalClose
	}
	return a.Abort(err)
}

// Abort terminates the connection abnormally. Any partial message is dropped.
func (a *Assembler) Abort(err error) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.closed {
		return nil
	}
	a.terminateLocked(err, true)
	return nil
}

func (a *Assembler) terminateLocked(err error, markBroken bool) {
	if a.message.started {
		a.stats.DroppedMessages++
	}
	a.releaseMessageLocked()
	a.frame = nil
	a.headerFill = 0
	if markBroken {
		a.broken = err
	}
	a.closed = true
	if !a.closeSeen {
		a.emitAbnormalLocked(err)
	}
}

// Reset returns the assembler to a reusable pre-stream state.
func (a *Assembler) Reset() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.message = messageState{}
	a.frame = nil
	a.headerFill = 0
	a.messages = nil
	a.controls = nil
	a.broken = nil
	a.closed = false
	a.closeSeen = false
	a.abnormalSent = false
	a.stats = Stats{}
}
