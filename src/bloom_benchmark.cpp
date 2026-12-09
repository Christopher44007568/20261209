#include "blocked_bloom_filter.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

using membership::BlockedBloomFilter;

namespace {

struct Options {
    std::size_t elements = 95'944'704;
    std::size_t queries = 20'000'000;
    std::size_t batch_size = 8192;
    std::size_t prefetch_distance = 32;
    std::uint64_t seed = 20261209;
};

std::size_t parse_size(const char* text, std::size_t fallback) {
    if (text == nullptr) {
        return fallback;
    }
    const unsigned long long value = std::strtoull(text, nullptr, 10);
    return static_cast<std::size_t>(value);
}

double elapsed_seconds(
    std::chrono::steady_clock::time_point start,
    std::chrono::steady_clock::time_point end
) {
    return std::chrono::duration<double>(end - start).count();
}

} // namespace

std::uint64_t next_key(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t value = state;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

int main(int argc, char** argv) {
    Options options;
    if (argc > 1) {
        options.elements = parse_size(argv[1], options.elements);
    }
    if (argc > 2) {
        options.queries = parse_size(argv[2], options.queries);
    }
    if (argc > 3) {
        options.prefetch_distance =
            std::min<std::size_t>(64, parse_size(argv[3], options.prefetch_distance));
    }
    if (argc > 4) {
        options.batch_size = parse_size(argv[4], options.batch_size);
    }

    if (options.elements > BlockedBloomFilter::max_supported_elements()) {
        std::cerr << "element count exceeds the configured memory capacity\n";
        return 1;
    }
    if (options.batch_size == 0) {
        std::cerr << "batch size must be positive\n";
        return 1;
    }
    options.prefetch_distance =
        std::min(options.prefetch_distance, options.batch_size);

    std::vector<std::uint64_t> batch(options.batch_size);
    std::vector<std::uint8_t> results(options.batch_size);

    BlockedBloomFilter filter(options.elements, options.seed);
    auto build_start = std::chrono::steady_clock::now();
    std::uint64_t state = options.seed;
    for (std::size_t remaining = options.elements; remaining > 0;) {
        const std::size_t current = std::min(remaining, options.batch_size);
        for (std::size_t i = 0; i < current; ++i) {
            batch[i] = next_key(state);
        }
        for (std::size_t i = 0; i < current; ++i) {
            filter.add(batch[i]);
        }
        remaining -= current;
    }
    auto build_end = std::chrono::steady_clock::now();

    std::size_t present = 0;
    auto query_start = std::chrono::steady_clock::now();
    for (std::size_t remaining = options.queries; remaining > 0;) {
        const std::size_t current = std::min(remaining, options.batch_size);
        for (std::size_t i = 0; i < current; ++i) {
            batch[i] = next_key(state);
        }
        present += filter.count_present_prefetch(
            batch.data(),
            current,
            results.data(),
            options.prefetch_distance
        );
        remaining -= current;
    }
    auto query_end = std::chrono::steady_clock::now();

    const auto stats = filter.stats();
    const double build_seconds = elapsed_seconds(build_start, build_end);
    const double query_seconds = elapsed_seconds(query_start, query_end);
    const double qps = static_cast<double>(options.queries) / query_seconds;

    std::cout << "elements: " << options.elements << '\n';
    std::cout << "filter bytes: " << stats.bytes << '\n';
    std::cout << "build seconds: " << build_seconds << '\n';
    std::cout << "queries: " << options.queries << '\n';
    std::cout << "present: " << present << '\n';
    std::cout << "query seconds: " << query_seconds << '\n';
    std::cout << "qps: " << static_cast<std::uint64_t>(qps) << '\n';

    return 0;
}
