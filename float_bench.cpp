#include "float_sort.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using floatcol::float_to_key;
using floatcol::sort_float_column;

namespace {

std::size_t peak_rss_mb() {
    std::FILE* status = std::fopen("/proc/self/status", "r");
    if (status == nullptr) {
        return 0;
    }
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

void fill_column(std::vector<float>& values, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u,
        0x7fc00000u, 0xffc00000u, 0x7fffffffu, 0xffffffffu,
        0x00000001u, 0x80000001u};
    for (float& value : values) {
        std::uint32_t bits;
        if ((rng() % 101) == 0) {
            bits = specials[rng() %
                            (sizeof(specials) / sizeof(specials[0]))];
        } else {
            bits = static_cast<std::uint32_t>(rng());
        }
        value = std::bit_cast<float>(bits);
    }
}

bool is_sorted_keys(const std::vector<float>& values) {
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (float_to_key(values[i - 1]) > float_to_key(values[i])) {
            return false;
        }
    }
    return true;
}

bool same_bytes(const std::vector<float>& a,
                const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (float_to_key(a[i]) != float_to_key(b[i])) {
            std::fprintf(stderr, "mismatch at index %zu\n", i);
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::size_t count =
        argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 100'000'000;
    const unsigned threads =
        argc > 2 ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10))
                 : 0;

    std::printf("column size: %zu floats (%.1f MB raw per buffer)\n", count,
                static_cast<double>(count) * sizeof(float) /
                    (1024.0 * 1024.0));

    // Two long-lived buffers only: immutable source and reusable workspace.
    std::vector<float> source(count);
    std::vector<float> workspace(count);
    fill_column(source, 20261209u);

    auto time_sort = [&](const std::string& label) {
        const auto start = std::chrono::steady_clock::now();
        sort_float_column(workspace.data(), count, threads);
        const auto end = std::chrono::steady_clock::now();
        const double seconds =
            std::chrono::duration<double>(end - start).count();
        const bool sorted = is_sorted_keys(workspace);
        std::printf("%-18s %6.3f s  sorted=%s  peak_rss=%zu MB\n",
                    label.c_str(), seconds,
                    sorted ? "yes" : "NO", peak_rss_mb());
        if (!sorted) {
            std::exit(2);
        }
        return seconds;
    };

    // Canonical sequence produced single-threaded.
    workspace = source;
    sort_float_column(workspace.data(), count, 1);
    const std::vector<float> canonical = workspace;

    double best = 1e9;
    for (int round = 0; round < 3; ++round) {
        workspace = source;
        best = std::min(best,
                        time_sort("parallel round " + std::to_string(round)));
        if (!same_bytes(workspace, canonical)) {
            std::fprintf(stderr, "parallel output differs from canonical\n");
            return 3;
        }
    }

    // Reversed and shuffled input orders must produce the identical sequence.
    workspace = source;
    std::reverse(workspace.begin(), workspace.end());
    time_sort("reversed input");
    if (!same_bytes(workspace, canonical)) {
        std::fprintf(stderr, "reversed output differs\n");
        return 4;
    }

    workspace = source;
    std::mt19937 rng(7);
    std::shuffle(workspace.begin(), workspace.end(), rng);
    time_sort("shuffled input");
    if (!same_bytes(workspace, canonical)) {
        std::fprintf(stderr, "shuffled output differs\n");
        return 5;
    }

    std::printf("BEST parallel time: %.3f s (target < 5.0 s)\n", best);
    std::printf("Note: this harness keeps source+workspace+canonical copies; "
                "see float_membench for single-buffer sort-only peak RSS.\n");
    return 0;
}
