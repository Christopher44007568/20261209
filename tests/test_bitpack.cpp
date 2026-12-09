#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "bitpack.h"

namespace {

std::mt19937_64 rng(20261209);

std::uint64_t mask_for(unsigned width) {
    return width >= 64 ? ~std::uint64_t{0}
                       : ((std::uint64_t{1} << width) - 1);
}

int failures = 0;

#define CHECK(cond)                                              \
    do {                                                         \
        if (!(cond)) {                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, \
                        #cond);                                  \
            ++failures;                                          \
        }                                                        \
    } while (0)

void test_roundtrip(unsigned width, std::size_t count) {
    const std::uint64_t mask = mask_for(width);
    std::vector<std::uint64_t> src(count);
    for (auto& v : src) v = rng() & mask;

    std::vector<std::uint8_t> packed(bitpack::packed_bytes(count, width) + 1,
                                     0xAB);  // canary byte at the end
    bitpack::pack(src.data(), count, width, packed.data());
    CHECK(packed.back() == 0xAB);  // pack must not overrun

    std::vector<std::uint64_t> dst(count, 0xDEADBEEF);
    bitpack::unpack(packed.data(), count, width, dst.data());
    for (std::size_t i = 0; i < count; ++i) {
        if (dst[i] != src[i]) {
            CHECK(dst[i] == src[i]);
            std::printf("  width=%u count=%zu idx=%zu\n", width, count, i);
            return;
        }
    }
}

void test_tail_bits_zeroed() {
    // Bits past count*width in the last byte must be zero.
    std::uint64_t vals[3] = {1, 2, 3};
    std::uint8_t buf[8] = {0};
    bitpack::pack(vals, 3, 3, buf);  // 9 bits -> 2 bytes, 7 spare bits
    CHECK(buf[0] == 0b11010001);
    CHECK(buf[1] == 0);
}

struct VecSink {
    std::vector<std::uint8_t>* out;
};

void vec_sink(const std::uint8_t* data, std::size_t len, void* ctx) {
    auto* s = static_cast<VecSink*>(ctx);
    s->out->insert(s->out->end(), data, data + len);
}

struct VecSource {
    const std::uint8_t* data;
    std::size_t len;
    std::size_t pos;
    std::size_t max_chunk;  // exercise partial reads
};

std::size_t vec_source(std::uint8_t* buf, std::size_t len, void* ctx) {
    auto* s = static_cast<VecSource*>(ctx);
    std::size_t n = s->len - s->pos;
    if (n > len) n = len;
    if (n > s->max_chunk) n = s->max_chunk;
    for (std::size_t i = 0; i < n; ++i) buf[i] = s->data[s->pos + i];
    s->pos += n;
    return n;
}

void test_streaming(unsigned width, std::size_t count, std::size_t chunk) {
    const std::uint64_t mask = mask_for(width);
    std::vector<std::uint64_t> src(count);
    for (auto& v : src) v = rng() & mask;

    std::vector<std::uint8_t> packed;
    VecSink sink{&packed};
    bitpack::BitWriter writer(vec_sink, &sink);
    writer.push_batch(src.data(), count, width);
    const std::size_t emitted = writer.finish();
    CHECK(emitted == bitpack::packed_bytes(count, width));
    CHECK(packed.size() == emitted);

    VecSource source{packed.data(), packed.size(), 0, chunk};
    bitpack::BitReader reader(vec_source, &source);
    std::vector<std::uint64_t> dst(count);
    const std::size_t got = reader.pull_batch(width, dst.data(), count);
    CHECK(got == count);
    for (std::size_t i = 0; i < count; ++i) CHECK(dst[i] == src[i]);
}

void test_width64_and_zero() {
    std::vector<std::uint64_t> src(17);
    for (auto& v : src) v = rng();
    std::vector<std::uint8_t> packed(bitpack::packed_bytes(17, 64));
    bitpack::pack(src.data(), 17, 64, packed.data());
    std::vector<std::uint64_t> dst(17);
    bitpack::unpack(packed.data(), 17, 64, dst.data());
    for (int i = 0; i < 17; ++i) CHECK(dst[i] == src[i]);

    std::vector<std::uint64_t> zeros(5, 123);
    bitpack::unpack(nullptr, 5, 0, zeros.data());
    for (auto v : zeros) CHECK(v == 0);
}

}  // namespace

int main() {
    test_tail_bits_zeroed();
    test_width64_and_zero();

    const std::size_t counts[] = {1, 2, 3, 5, 7, 8, 9, 15, 16, 17,
                                  31, 33, 63, 64, 65, 100, 127, 1000};
    for (unsigned width = 1; width <= 64; ++width) {
        for (std::size_t count : counts) test_roundtrip(width, count);
    }
    for (unsigned width : {1u, 3u, 7u, 9u, 12u, 21u, 32u, 33u, 48u, 63u, 64u}) {
        for (std::size_t chunk : {1ul, 3ul, 7ul, 4096ul}) {
            test_streaming(width, 500, chunk);
        }
    }

    if (failures == 0) {
        std::printf("All tests passed.\n");
        return 0;
    }
    std::printf("%d check(s) failed.\n", failures);
    return 1;
}
