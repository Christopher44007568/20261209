package wsasm

import (
	"bytes"
	"errors"
	"io"
	"testing"
)

func TestConnReadsFragmentsAndClose(t *testing.T) {
	payload := bytes.Repeat([]byte("connection-"), 31)
	stream := appendFrames(nil,
		mustFrame(t, Binary, false, payload[:50], true),
		mustFrame(t, Ping, true, []byte{1}, true),
		mustFrame(t, Continuation, true, payload[50:], true),
		mustFrame(t, CloseMessage, true, []byte{0x03, 0xe8}, true),
	)
	var messages []Message
	conn := NewConn(bytes.NewReader(stream), DefaultConfig(), MessageHandler(func(msg Message) {
		messages = append(messages, msg)
	}))
	if err := conn.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(messages) != 1 || !bytes.Equal(messages[0].Data, payload) {
		t.Fatalf("messages = %+v", messages)
	}
	controls := conn.Assembler().Controls()
	if len(controls) != 2 || controls[1].Close == nil || controls[1].Close.Code != 1000 {
		t.Fatalf("controls = %+v", controls)
	}
}

func TestConnEOFBeforeCloseIsAbnormal(t *testing.T) {
	stream := mustFrame(t, Binary, false, []byte("partial"), true)
	var events []Event
	conn := NewConn(bytes.NewReader(stream), DefaultConfig(), EventHandler(func(event Event) {
		events = append(events, event)
	}))
	err := conn.Run()
	if !errors.Is(err, ErrAbnormalClose) {
		t.Fatalf("Run = %v, want ErrAbnormalClose", err)
	}
	if got := len(conn.Assembler().Messages()); got != 0 {
		t.Fatalf("delivered %d partial messages", got)
	}
	foundAbnormal := false
	for _, event := range events {
		if event.Kind == EventAbnormalClose {
			foundAbnormal = true
		}
	}
	if !foundAbnormal {
		t.Fatalf("events = %+v, missing abnormal close", events)
	}
}

func TestConnReadMessageAndWrite(t *testing.T) {
	stream := mustFrame(t, Text, true, []byte("hello"), true)
	var out bytes.Buffer
	conn := NewConn(bytes.NewReader(stream), DefaultConfig(), io.Writer(&out))
	msg, err := conn.ReadMessage()
	if err != nil {
		t.Fatalf("ReadMessage: %v", err)
	}
	if string(msg.Data) != "hello" {
		t.Fatalf("message = %q", msg.Data)
	}
	if err := conn.WriteMessage(Text, []byte("world")); err != nil {
		t.Fatalf("WriteMessage: %v", err)
	}
	h, n, err := DecodeFrameHeader(out.Bytes())
	if err != nil || h.Opcode != Text || h.Masked || h.PayloadLen != 5 {
		t.Fatalf("written header = %+v, n = %d, err = %v", h, n, err)
	}
	if got := out.Bytes()[n:]; string(got) != "world" {
		t.Fatalf("written payload = %q", got)
	}
}
