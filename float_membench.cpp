#include "float_sort.h"

#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using floatcol::float_to_key;
using floatcol::sort_float_column;

static std::size_t peak_rss_mb() {
    std::FILE* status = std::fopen("/proc/self/status", "r");
    std::size_t peak_kb = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), status) != nullptr) {
        if (std::sscanf(line, "VmHWM: %zu kB", &peak_kb) == 1) {
            break;
        }
    }
    std::fclose(status);
    return peak_kb / 1024;
}

int main(int argc, char** argv) {
    const std::size_t count =
        argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 100'000'000;
    const unsigned threads =
        argc > 2 ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10))
                 : 0;

    std::vector<float> values(count);
    std::mt19937 rng(20261209u);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] =
            std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
    }
    std::printf("after allocation: peak_rss=%zu MB\n", peak_rss_mb());

    const auto start = std::chrono::steady_clock::now();
    sort_float_column(values.data(), count, threads);
    const auto end = std::chrono::steady_clock::now();

    bool sorted = true;
    for (std::size_t i = 1; i < count; ++i) {
        if (float_to_key(values[i - 1]) > float_to_key(values[i])) {
            sorted = false;
            break;
        }
    }
    std::printf("sort time=%.3f s sorted=%s peak_rss=%zu MB\n",
                std::chrono::duration<double>(end - start).count(),
                sorted ? "yes" : "NO", peak_rss_mb());
    return sorted ? 0 : 2;
}
