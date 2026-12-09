#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "bitpack.h"

namespace {

template <typename F>
double time_best(F&& fn, int reps) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        if (sec < best) best = sec;
    }
    return best;
}

}  // namespace

int main() {
    const std::size_t count = 8 * 1024 * 1024;  // 8M values
    std::mt19937_64 rng(42);
    std::vector<std::uint64_t> src(count);
    std::vector<std::uint64_t> dst(count);

    // Throughput is reported in MB of source data per second
    // (count * sizeof(uint64_t)); packed-stream size is shown for reference.
    std::printf("%-6s %10s %12s %12s\n", "width", "packed MB", "pack MB/s",
                "unpack MB/s");
    bool all_ok = true;
    for (unsigned width : {1u, 3u, 7u, 8u, 12u, 16u, 21u, 32u, 33u, 48u, 64u}) {
        const std::uint64_t mask =
            width >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1);
        for (auto& v : src) v = rng() & mask;
        std::vector<std::uint8_t> packed(bitpack::packed_bytes(count, width));
        const double mb =
            static_cast<double>(count * sizeof(std::uint64_t)) / (1024 * 1024);
        const double packed_mb =
            static_cast<double>(packed.size()) / (1024 * 1024);

        const double tp = time_best(
            [&] { bitpack::pack(src.data(), count, width, packed.data()); }, 5);
        const double tu = time_best(
            [&] { bitpack::unpack(packed.data(), count, width, dst.data()); },
            5);
        if (dst != src) {
            std::printf("width %u: ROUND-TRIP MISMATCH\n", width);
            all_ok = false;
        }
        std::printf("%-6u %10.1f %12.0f %12.0f\n", width, packed_mb, mb / tp,
                    mb / tu);
    }
    return all_ok ? 0 : 1;
}
