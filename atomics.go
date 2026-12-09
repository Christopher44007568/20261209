package pipeline

import "sync/atomic"

func loadAtomic(p *uint32) uint32 { return atomic.LoadUint32(p) }

func casAtomic(p *uint32, old, new uint32) bool {
	return atomic.CompareAndSwapUint32(p, old, new)
}

func (c *atomicCounter) add(delta int64) int64 { return atomic.AddInt64(&c.n, delta) }
func (c *atomicCounter) get() int64            { return atomic.LoadInt64(&c.n) }
