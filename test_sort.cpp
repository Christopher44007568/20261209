#include "float_sort.h"

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using floatcol::float_to_key;
using floatcol::key_to_float;
using floatcol::sort_float_column;

static std::uint32_t bits_of(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

static void test_key_bijection() {
    std::mt19937 rng(20261209);
    for (int i = 0; i < 2'000'000; ++i) {
        const std::uint32_t bits = rng();
        const float value = std::bit_cast<float>(bits);
        assert(bits_of(key_to_float(float_to_key(value))) == bits);
    }
    // Exhaustively check the special boundary bit patterns.
    const std::uint32_t boundaries[] = {
        0x00000000u, 0x00000001u, 0x007fffffu, 0x00800000u, 0x7f7fffffu,
        0x7f800000u, 0x7fc00000u, 0x7fffffffu, 0x80000000u, 0x80000001u,
        0x807fffffu, 0x80800000u, 0xff7fffffu, 0xff800000u, 0xffc00000u,
        0xffffffffu};
    for (std::uint32_t bits : boundaries) {
        const float value = std::bit_cast<float>(bits);
        assert(bits_of(key_to_float(float_to_key(value))) == bits);
    }
    std::puts("key bijection: OK");
}

static void test_special_order() {
    std::vector<float> values = {
        std::numeric_limits<float>::quiet_NaN(),       // positive NaN
        std::bit_cast<float>(0xffffffffu),             // negative NaN
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -0.0f, 0.0f, 1.0f, -1.0f,
        std::numeric_limits<float>::denorm_min(),
        -std::numeric_limits<float>::denorm_min(),
        std::bit_cast<float>(0x7fffffffu),             // positive NaN payload
        std::bit_cast<float>(0x80000001u)};            // negative NaN payload
    sort_float_column(values, 1);

    const std::uint32_t first = bits_of(values.front());
    const std::uint32_t last = bits_of(values.back());
    assert((first & 0x80000000u) != 0);  // negative NaN first
    assert((last & 0x7f800000u) == 0x7f800000u &&
           (last & 0x007fffffu) != 0);   // positive NaN last

    // Negative zero must immediately precede positive zero.
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (bits_of(values[i - 1]) == 0x80000000u) {
            assert(bits_of(values[i]) == 0x00000000u);
        }
    }
    std::puts("special value order: OK");
}

static std::vector<std::uint32_t> reference_sorted_bits(
    std::vector<float> values) {
    std::vector<std::uint32_t> keys(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        keys[i] = float_to_key(values[i]);
    }
    std::sort(keys.begin(), keys.end());
    for (auto& key : keys) {
        key = bits_of(key_to_float(key));
    }
    return keys;
}

static std::vector<std::uint32_t> actual_sorted_bits(
    std::vector<float> values, unsigned threads) {
    sort_float_column(values, threads);
    std::vector<std::uint32_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        bits[i] = bits_of(values[i]);
    }
    return bits;
}

static std::vector<float> adversarial_vector(std::size_t n,
                                             std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> values(n);
    const std::uint32_t patterns[] = {
        0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u,
        0x7fc00000u, 0xffc00000u, 0x7fffffffu, 0xffffffffu,
        0x00000001u, 0x80000001u, 0x3f800000u, 0xbf800000u};
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t bits;
        if ((i % 7) == 0) {
            bits = patterns[rng() % (sizeof(patterns) / sizeof(patterns[0]))];
        } else {
            bits = rng();
        }
        values[i] = std::bit_cast<float>(bits);
    }
    return values;
}

static void test_against_reference() {
    const std::size_t sizes[] = {0, 1, 2, 3, 7, 15, 100, 127, 128, 129,
                                  1000, 5000, 50'000};
    for (std::size_t n : sizes) {
        std::vector<float> values = adversarial_vector(n, 99173u + n);
        const auto expected = reference_sorted_bits(values);
        for (unsigned threads : {1u, 4u, 20u}) {
            const auto actual = actual_sorted_bits(values, threads);
            assert(actual == expected);
        }
    }
    std::puts("reference comparison across sizes/threads: OK");
}

static void test_permutation_invariance() {
    constexpr std::size_t n = 200'000;
    std::vector<float> base = adversarial_vector(n, 424242u);
    const auto canonical = actual_sorted_bits(base, 1);

    std::mt19937 rng(7);
    for (int round = 0; round < 6; ++round) {
        std::vector<float> shuffled = base;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        std::reverse(shuffled.begin(), shuffled.end());
        if (round % 2) {
            std::shuffle(shuffled.begin(), shuffled.end(), rng);
        }
        assert(actual_sorted_bits(shuffled, 20) == canonical);
        assert(actual_sorted_bits(shuffled, 1) == canonical);
    }

    // Duplicate-heavy input stresses equal-key handling.
    std::vector<float> repeated;
    repeated.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        repeated.push_back(std::bit_cast<float>(
            static_cast<std::uint32_t>(i % 31)));
    }
    const auto repeated_canonical = actual_sorted_bits(repeated, 1);
    std::shuffle(repeated.begin(), repeated.end(), rng);
    assert(actual_sorted_bits(repeated, 20) == repeated_canonical);
    std::puts("permutation invariance / multiset determinism: OK");
}

static void test_sorted_and_reverse() {
    constexpr std::size_t n = 100'000;
    std::vector<float> values = adversarial_vector(n, 555u);
    const auto expected = reference_sorted_bits(values);

    sort_float_column(values, 20);
    assert(actual_sorted_bits(values, 20) == expected);  // already sorted

    std::reverse(values.begin(), values.end());
    assert(actual_sorted_bits(values, 20) == expected);  // reverse sorted
    std::puts("sorted/reverse-sorted inputs: OK");
}

static void test_parallel_determinism() {
    constexpr std::size_t n = 2'000'000;
    std::vector<float> values = adversarial_vector(n, 31337u);
    const auto canonical = actual_sorted_bits(values, 1);
    for (unsigned threads = 2; threads <= 20; ++threads) {
        assert(actual_sorted_bits(values, threads) == canonical);
    }
    // A fully random (non-adversarial) column as well.
    std::mt19937 rng(909090u);
    for (float& value : values) {
        value = std::bit_cast<float>(
            static_cast<std::uint32_t>(rng()));
    }
    const auto random_canonical = actual_sorted_bits(values, 1);
    for (unsigned threads : {2u, 7u, 20u}) {
        assert(actual_sorted_bits(values, threads) == random_canonical);
    }
    std::puts("parallel determinism across thread counts: OK");
}

int main() {
    test_key_bijection();
    test_special_order();
    test_against_reference();
    test_permutation_invariance();
    test_sorted_and_reverse();
    test_parallel_determinism();
    std::puts("all tests passed");
    return 0;
}
