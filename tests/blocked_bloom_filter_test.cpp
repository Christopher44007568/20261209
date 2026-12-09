#include "blocked_bloom_filter.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using membership::BlockedBloomFilter;

namespace {

void test_zero_false_negatives() {
    constexpr std::size_t count = 100'000;
    BlockedBloomFilter filter(count, 12345);

    for (std::uint64_t key = 1; key <= count; ++key) {
        filter.add(key);
    }

    std::vector<std::uint8_t> results(count);
    std::vector<std::uint64_t> keys(count);
    for (std::uint64_t key = 1; key <= count; ++key) {
        keys[key - 1] = key;
    }

    [[maybe_unused]] const std::size_t present =
        filter.count_present_prefetch(keys.data(), keys.size(), results.data());

    assert(present == count);
    for ([[maybe_unused]] std::uint8_t result : results) {
        assert(result == 1);
    }

    for (std::uint64_t key = 1; key <= count; ++key) {
        assert(filter.contains(key));
    }
}

void test_memory_limit_and_stats() {
    const std::size_t supported = BlockedBloomFilter::max_supported_elements();
    BlockedBloomFilter filter(supported, 99);
    [[maybe_unused]] const auto stats = filter.stats();

    assert(stats.bytes <= membership::kMaxBytes);
    assert(stats.supported_elements >= supported);
    assert(stats.load_factor <= membership::kLoadFactor);
    assert(
        stats.theoretical_false_positive_rate <= 0.01
    );

    [[maybe_unused]] bool threw = false;
    try {
        BlockedBloomFilter oversized(supported + 1);
    } catch (const std::length_error&) {
        threw = true;
    }
    assert(threw);
}

void test_observed_false_positive_rate() {
    constexpr std::size_t inserted = 500'000;
    constexpr std::size_t queries = 500'000;
    BlockedBloomFilter filter(inserted, 6789);
    std::mt19937_64 random(42);

    for (std::size_t i = 0; i < inserted; ++i) {
        filter.add(random());
    }

    std::size_t false_positives = 0;
    for (std::size_t i = 0; i < queries; ++i) {
        false_positives += static_cast<std::size_t>(filter.contains(random()));
    }

    const double rate = static_cast<double>(false_positives) / queries;
    assert(rate < 0.01);
    std::cout << "observed FPR: " << rate << '\n';
}

void test_full_capacity_false_positive_rate() {
    constexpr std::size_t inserted = 1'000'000;
    constexpr std::size_t queries = 1'000'000;
    BlockedBloomFilter filter(inserted, 0xabcdef);
    std::mt19937_64 build_random(1001);
    std::mt19937_64 query_random(2002);

    for (std::size_t i = 0; i < inserted; ++i) {
        filter.add(build_random());
    }

    std::vector<std::uint64_t> keys(queries);
    std::vector<std::uint8_t> results(queries);
    for (std::uint64_t& key : keys) {
        key = query_random();
    }

    const std::size_t positive = filter.count_present_prefetch(
        keys.data(),
        keys.size(),
        results.data(),
        32
    );
    const double rate = static_cast<double>(positive) / queries;
    assert(rate < 0.01);
    std::cout << "full-load observed FPR: " << rate << '\n';
}

void test_string_keys() {
    BlockedBloomFilter filter(100);
    filter.add(std::string_view("alpha"));
    filter.add(std::string_view("beta"));

    assert(filter.contains(std::string_view("alpha")));
    assert(filter.contains(std::string_view("beta")));
    assert(!filter.contains(std::string_view("gamma")));
}

void test_empty_filter() {
    BlockedBloomFilter filter;
    assert(filter.blocks() == 0);
    assert(filter.stats().bytes == 0);
    assert(filter.count_present(nullptr, 0) == 0);
}

void test_prefetch_boundaries() {
    constexpr std::size_t count = 200;
    BlockedBloomFilter filter(count);
    std::vector<std::uint64_t> keys(count);

    for (std::size_t i = 0; i < count; ++i) {
        keys[i] = 10'000 + i;
        filter.add(keys[i]);
    }

    for (std::size_t distance : {0U, 1U, 2U, 31U, 32U, 64U, 128U}) {
        for (std::size_t size = 1; size <= count; size += 37) {
            std::vector<std::uint8_t> plain(size);
            std::vector<std::uint8_t> prefetched(size);
            [[maybe_unused]] const std::size_t plain_count =
                filter.count_present(keys.data(), size, plain.data());
            [[maybe_unused]] const std::size_t prefetch_count = filter.count_present_prefetch(
                keys.data(),
                size,
                prefetched.data(),
                distance
            );

            assert(plain_count == size);
            assert(prefetch_count == size);
            assert(plain == prefetched);
        }
    }
}

} // namespace

int main() {
    test_zero_false_negatives();
    test_memory_limit_and_stats();
    test_observed_false_positive_rate();
    test_full_capacity_false_positive_rate();
    test_string_keys();
    test_empty_filter();
    test_prefetch_boundaries();
    std::cout << "all tests passed\n";
}
