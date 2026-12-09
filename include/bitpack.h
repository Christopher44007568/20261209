#ifndef BITPACK_H
#define BITPACK_H

#include <cstddef>
#include <cstdint>

// Bit-level batch packing/unpacking of fixed-width unsigned integers.
//
// Values are packed LSB-first into a contiguous bitstream: value i occupies
// bits [i*width, (i+1)*width) of the stream, bit 0 of each value landing on
// the lower stream bit. Within each output byte, bit 0 is the LSB.
//
// All functions are allocation-free: they use O(1) stack space (well under
// 16 KB) and never touch the heap.

namespace bitpack {

// Number of bytes needed to store `count` values of `width` bits each.
inline std::size_t packed_bytes(std::size_t count, unsigned width) {
    return (count * static_cast<std::size_t>(width) + 7u) / 8u;
}

// Packs `count` values (each fitting in `width` bits, 0 <= width <= 64)
// from `in` into `out`. `out` must have room for packed_bytes(count, width).
// Bits beyond count*width in the final byte are zeroed.
void pack(const std::uint64_t* in, std::size_t count, unsigned width,
          std::uint8_t* out);

// Inverse of pack(): extracts `count` values of `width` bits from `in`
// into `out`. Bytes beyond the packed stream are never read.
void unpack(const std::uint8_t* in, std::size_t count, unsigned width,
            std::uint64_t* out);

// Streaming writer for incremental packing. No heap use.
class BitWriter {
public:
    // `sink` receives flushed byte chunks; `sink_ctx` is passed through.
    using Sink = void (*)(const std::uint8_t* data, std::size_t len,
                          void* ctx);

    BitWriter(Sink sink, void* sink_ctx) : sink_(sink), sink_ctx_(sink_ctx) {}

    // Appends the low `width` bits of `value` (width <= 64).
    void push(std::uint64_t value, unsigned width);

    // Appends `count` values of `width` bits each.
    void push_batch(const std::uint64_t* values, std::size_t count,
                    unsigned width);

    // Flushes any partial trailing byte (zero-padded) and returns the total
    // number of bytes emitted.
    std::size_t finish();

private:
    std::uint64_t acc_ = 0;     // pending bits, LSB-first
    unsigned nbits_ = 0;        // number of valid bits in acc_
    std::size_t total_ = 0;     // total bits pushed
    Sink sink_;
    void* sink_ctx_;
};

// Streaming reader for incremental unpacking from a caller-supplied source.
class BitReader {
public:
    // `source` must fill buf[0..len) and return bytes actually read
    // (0 = EOF).
    using Source = std::size_t (*)(std::uint8_t* buf, std::size_t len,
                                   void* ctx);

    BitReader(Source source, void* source_ctx)
        : source_(source), source_ctx_(source_ctx) {}

    // Reads the next `width` bits (width <= 64). Returns false on EOF
    // before all requested bits are available.
    bool pull(unsigned width, std::uint64_t* value);

    // Reads `count` values of `width` bits each. Returns number read.
    std::size_t pull_batch(unsigned width, std::uint64_t* out,
                           std::size_t count);

private:
    static constexpr std::size_t kBufSize = 4096;  // member buffer, not stack
    std::uint8_t buf_[kBufSize];
    std::size_t head_ = 0;      // next unread byte
    std::size_t tail_ = 0;      // end of valid data
    unsigned bit_off_ = 0;      // bit offset within buf_[head_]
    Source source_;
    void* source_ctx_;
};

}  // namespace bitpack

#endif  // BITPACK_H
