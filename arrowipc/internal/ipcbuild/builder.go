package ipcbuild

// Minimal FlatBuffers builder implementing the canonical backwards-growing
// layout. Returned offsets are absolute positions inside Bytes().

import "encoding/binary"

var put = binary.LittleEndian

type fieldSlot struct {
	slot int
	pos  int
}

type Builder struct {
	buf      []byte
	head     int
	slots    []fieldSlot // flat backing storage for the slot stack
	slotBase []int       // per-object starting indices into slots
	vtables  []int
}

func NewBuilder(initial int) *Builder {
	if initial < 64 {
		initial = 64
	}
	return &Builder{buf: make([]byte, initial), head: initial}
}

func (b *Builder) Bytes() []byte { return b.buf[b.head:] }

// makeRoom guarantees at least n free bytes before head.
func (b *Builder) makeRoom(n int) {
	if b.head >= n {
		return
	}
	oldLen := len(b.buf)
	newLen := oldLen * 2
	if newLen < oldLen+n {
		newLen = oldLen + n
	}
	nb := make([]byte, newLen)
	delta := newLen - oldLen
	copy(nb[delta:], b.buf)
	b.head += delta
	for i := range b.slots {
		b.slots[i].pos += delta
	}
	for i := range b.vtables {
		b.vtables[i] += delta
	}
	b.buf = nb
}

// pad writes n zero padding bytes.
func (b *Builder) pad(n int) {
	b.makeRoom(n)
	b.head -= n
}

// prep ensures alignment plus room for additional bytes at the cursor.
func (b *Builder) prep(align, additional int) {
	alignSize := (^((len(b.buf) - b.head) + additional) + 1) & (align - 1)
	b.makeRoom(alignSize + additional)
	b.head -= alignSize
}

func (b *Builder) StartObject(numFields int) {
	b.slotBase = append(b.slotBase, len(b.slots))
}

func (b *Builder) AddInt8(slot int, v, def int8) {
	if v == def {
		return
	}
	b.prep(1, 1)
	b.head--
	b.buf[b.head] = byte(v)
	b.slots = append(b.slots, fieldSlot{slot, b.head})
}

func (b *Builder) AddUint8(slot int, v, def uint8) { b.AddInt8(slot, int8(v), int8(def)) }

func (b *Builder) AddInt16(slot int, v, def int16) {
	if v == def {
		return
	}
	b.prep(2, 2)
	b.head -= 2
	put.PutUint16(b.buf[b.head:], uint16(v))
	b.slots = append(b.slots, fieldSlot{slot, b.head})
}

func (b *Builder) AddInt32(slot int, v, def int32) {
	if v == def {
		return
	}
	b.prep(4, 4)
	b.head -= 4
	put.PutUint32(b.buf[b.head:], uint32(v))
	b.slots = append(b.slots, fieldSlot{slot, b.head})
}

func (b *Builder) AddInt64(slot int, v, def int64) {
	if v == def {
		return
	}
	b.prep(8, 8)
	b.head -= 8
	put.PutUint64(b.buf[b.head:], uint64(v))
	b.slots = append(b.slots, fieldSlot{slot, b.head})
}

// ForceInt64 always emits the field, even when the value equals zero.
func (b *Builder) ForceInt64(slot int, v int64) {
	b.prep(8, 8)
	b.head -= 8
	put.PutUint64(b.buf[b.head:], uint64(v))
	b.slots = append(b.slots, fieldSlot{slot, b.head})
}

// AddOffset stores a reference (forward distance) to a prior object.
func (b *Builder) AddOffset(slot, target, def int) {
	if target == def {
		return
	}
	b.prep(4, 4)
	b.head -= 4
	put.PutUint32(b.buf[b.head:], uint32(target-b.head))
	b.slots = append(b.slots, fieldSlot{slot, b.head})
}

// EndObject emits the vtable and table soffset and returns the table offset.
func (b *Builder) EndObject() int {
	if len(b.slotBase) == 0 {
		panic("flatbuffers: no open object")
	}

	base := b.slotBase[len(b.slotBase)-1]
	mySlots := b.slots[base:]
	maxSlot := 0
	for _, fs := range mySlots {
		if fs.slot > maxSlot {
			maxSlot = fs.slot
		}
	}
	vsize := 4 + (maxSlot+1)*2

	// Align for the soffset word, then consume it. The captured table
	// position must point at writable memory, not one-past-the-end.
	b.prep(4, 4)
	b.head -= 4
	objectOffset := b.head

	// The vtable follows; ensure room without re-aligning (that could add
	// padding after the already-captured object position).
	b.makeRoom(vsize)
	b.head -= vsize
	vtableOffset := b.head

	for i := 0; i < vsize; i += 2 {
		put.PutUint16(b.buf[vtableOffset+i:], 0)
	}
	put.PutUint16(b.buf[vtableOffset:], uint16(vsize))
	put.PutUint16(b.buf[vtableOffset+2:], uint16(objectOffset-vtableOffset))
	for _, fs := range mySlots {
		// Fields sit above the soffset; store the positive forward distance.
		put.PutUint16(b.buf[vtableOffset+4+fs.slot*2:], uint16(fs.pos-objectOffset))
	}
	put.PutUint32(b.buf[objectOffset:], uint32(objectOffset-vtableOffset))

	b.vtables = append(b.vtables, vtableOffset)
	b.slots = b.slots[:base]
	b.slotBase = b.slotBase[:len(b.slotBase)-1]
	return objectOffset
}

func (b *Builder) CreateString(s string) int {
	b.prep(4, len(s)+1)
	b.head--
	b.buf[b.head] = 0
	b.head -= len(s)
	copy(b.buf[b.head:], s)
	b.prep(4, 4)
	b.head -= 4
	put.PutUint32(b.buf[b.head:], uint32(len(s)))
	return b.head
}

// StartVector reserves the length prefix of a fixed-element vector.
func (b *Builder) CreateOffsetVector(offsets []int) int {
	n := len(offsets)
	// Data region first (4-aligned), then the length prefix beneath it.
	b.prep(4, n*4+4)
	b.makeRoom(n * 4)
	b.head -= n * 4
	base := b.head
	for i, target := range offsets {
		slot := base + i*4
		put.PutUint32(b.buf[slot:], uint32(target-slot))
	}
	b.head -= 4
	put.PutUint32(b.buf[b.head:], uint32(n))
	return b.head
}

func (b *Builder) CreateStruct16Vector(raw []byte) int {
	n := len(raw) / 16
	b.prep(8, n*16+4)
	b.makeRoom(n * 16)
	b.head -= n * 16
	copy(b.buf[b.head:], raw[:n*16])
	b.head -= 4
	put.PutUint32(b.buf[b.head:], uint32(n))
	return b.head
}

func (b *Builder) CreateInt64Vector(vals []int64) int {
	n := len(vals)
	b.prep(8, n*8+4)
	b.makeRoom(n * 8)
	b.head -= 8 * n
	for i := len(vals) - 1; i >= 0; i-- {
		put.PutUint64(b.buf[b.head+i*8:], uint64(vals[i]))
	}
	b.head -= 4
	put.PutUint32(b.buf[b.head:], uint32(n))
	return b.head
}

func (b *Builder) Finish(rootOffset int) []byte {
	b.prep(4, 4)
	b.head -= 4
	put.PutUint32(b.buf[b.head:], uint32(rootOffset-b.head))
	return b.Bytes()
}

func (b *Builder) Head() int   { return b.head }
func (b *Builder) BufLen() int { return len(b.buf) }
