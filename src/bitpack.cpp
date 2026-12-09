#include "bitpack.h"

#include <cstring>
#include <utility>

namespace bitpack {

namespace {

constexpr std::uint64_t low_mask(unsigned width) {
    return width >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1);
}

constexpr unsigned gcd64(unsigned w) {
    unsigned a = 64, b = w;
    while (b) {
        const unsigned t = a % b;
        a = b;
        b = t;
    }
    return a;
}

#if defined(__GNUC__)
#define BITPACK_UNROLL _Pragma("GCC unroll 64")
#else
#define BITPACK_UNROLL
#endif

// Packs a whole group of VPG values (VPG*W bits, a whole number of 64-bit
// words). With W a compile-time constant the inner loop fully unrolls and
// all bit counts fold, leaving straight-line shift/or/store code.
template <unsigned W>
void pack_kernel(const std::uint64_t* in, std::size_t count,
                 std::uint8_t* out) {
    constexpr std::uint64_t mask = low_mask(W);
    constexpr unsigned VPG = 64 / gcd64(W);  // values per group
    constexpr unsigned BPG = VPG * W / 8;    // bytes per group

    std::size_t i = 0;
    std::uint8_t* p = out;
    for (; i + VPG <= count; i += VPG, p += BPG) {
        std::uint64_t acc = 0;
        unsigned nbits = 0;
        std::uint8_t* q = p;
        BITPACK_UNROLL
        for (unsigned k = 0; k < VPG; ++k) {
            const std::uint64_t v = in[i + k] & mask;
            acc |= v << nbits;
            nbits += W;
            if (nbits >= 64) {
                std::memcpy(q, &acc, 8);
                q += 8;
                nbits -= 64;
                acc = nbits ? (v >> (W - nbits)) : 0;
            }
        }
    }
    // Tail: fewer than VPG values left.
    std::uint64_t acc = 0;
    unsigned nbits = 0;
    for (; i < count; ++i) {
        const std::uint64_t v = in[i] & mask;
        acc |= v << nbits;
        nbits += W;
        if (nbits >= 64) {
            std::memcpy(p, &acc, 8);
            p += 8;
            nbits -= 64;
            acc = nbits ? (v >> (W - nbits)) : 0;
        }
    }
    if (nbits) {
        const unsigned rem = (nbits + 7) / 8;
        for (unsigned k = 0; k < rem; ++k) {
            *p++ = static_cast<std::uint8_t>(acc & 0xff);
            acc >>= 8;
        }
    }
}

template <unsigned W>
void unpack_kernel(const std::uint8_t* in, std::size_t count,
                   std::uint64_t* out) {
    constexpr std::uint64_t mask = low_mask(W);
    constexpr unsigned VPG = 64 / gcd64(W);
    constexpr unsigned BPG = VPG * W / 8;

    std::size_t i = 0;
    const std::uint8_t* p = in;
    for (; i + VPG <= count; i += VPG, p += BPG) {
        unsigned __int128 acc = 0;
        unsigned nbits = 0;
        const std::uint8_t* q = p;
        BITPACK_UNROLL
        for (unsigned k = 0; k < VPG; ++k) {
            if (nbits < W) {  // folds at compile time; never overruns group
                std::uint64_t chunk;
                std::memcpy(&chunk, q, 8);
                q += 8;
                acc |= static_cast<unsigned __int128>(chunk) << nbits;
                nbits += 64;
            }
            out[i + k] = static_cast<std::uint64_t>(acc) & mask;
            nbits -= W;
            acc = nbits ? (acc >> W) : 0;
        }
    }
    // Tail: byte-granular, never reads past packed_bytes().
    unsigned __int128 acc = 0;
    unsigned nbits = 0;
    for (; i < count; ++i) {
        while (nbits < W) {
            acc |= static_cast<unsigned __int128>(*p++) << nbits;
            nbits += 8;
        }
        out[i] = static_cast<std::uint64_t>(acc) & mask;
        nbits -= W;
        acc = nbits ? (acc >> W) : 0;
    }
}

template <typename F, std::size_t... Ws>
void dispatch(unsigned width, F&& fn, std::index_sequence<Ws...>) {
    (void)((width == Ws + 1 ? (fn.template run<Ws + 1>(), true) : false) ||
           ...);
}

struct PackCall {
    const std::uint64_t* in;
    std::size_t count;
    std::uint8_t* out;
    template <unsigned W>
    void run() const {
        pack_kernel<W>(in, count, out);
    }
};

struct UnpackCall {
    const std::uint8_t* in;
    std::size_t count;
    std::uint64_t* out;
    template <unsigned W>
    void run() const {
        unpack_kernel<W>(in, count, out);
    }
};

}  // namespace

void pack(const std::uint64_t* in, std::size_t count, unsigned width,
          std::uint8_t* out) {
    if (width == 0 || count == 0) return;
    dispatch(width, PackCall{in, count, out},
             std::make_index_sequence<64>{});
}

void unpack(const std::uint8_t* in, std::size_t count, unsigned width,
            std::uint64_t* out) {
    if (width == 0) {
        for (std::size_t i = 0; i < count; ++i) out[i] = 0;
        return;
    }
    dispatch(width, UnpackCall{in, count, out},
             std::make_index_sequence<64>{});
}

void BitWriter::push(std::uint64_t value, unsigned width) {
    if (width == 0) return;
    value &= low_mask(width);
    acc_ |= value << nbits_;
    nbits_ += width;
    total_ += width;
    if (nbits_ >= 64) {
        std::uint8_t bytes[8];
        std::memcpy(bytes, &acc_, 8);
        sink_(bytes, 8, sink_ctx_);
        nbits_ -= 64;
        acc_ = nbits_ ? (value >> (width - nbits_)) : 0;
    }
}

void BitWriter::push_batch(const std::uint64_t* values, std::size_t count,
                           unsigned width) {
    for (std::size_t i = 0; i < count; ++i) push(values[i], width);
}

std::size_t BitWriter::finish() {
    if (nbits_) {
        std::uint8_t bytes[8];
        const unsigned rem = (nbits_ + 7) / 8;
        for (unsigned k = 0; k < rem; ++k) {
            bytes[k] = static_cast<std::uint8_t>(acc_ & 0xff);
            acc_ >>= 8;
        }
        sink_(bytes, rem, sink_ctx_);
        nbits_ = 0;
    }
    return (total_ + 7) / 8;
}

bool BitReader::pull(unsigned width, std::uint64_t* value) {
    std::uint64_t result = 0;
    unsigned got = 0;
    while (got < width) {
        if (head_ >= tail_) {
            head_ = tail_ = 0;
            bit_off_ = 0;
            tail_ = source_(buf_, kBufSize, source_ctx_);
            if (tail_ == 0) return false;
        }
        const unsigned avail = 8 - bit_off_;
        const unsigned want = width - got;
        const unsigned take = want < avail ? want : avail;
        const std::uint64_t bits =
            (static_cast<std::uint64_t>(buf_[head_]) >> bit_off_) &
            low_mask(take);
        result |= bits << got;
        got += take;
        bit_off_ += take;
        if (bit_off_ == 8) {
            bit_off_ = 0;
            ++head_;
        }
    }
    *value = result;
    return true;
}

std::size_t BitReader::pull_batch(unsigned width, std::uint64_t* out,
                                  std::size_t count) {
    std::size_t done = 0;
    for (; done < count; ++done) {
        if (!pull(width, &out[done])) break;
    }
    return done;
}

}  // namespace bitpack
