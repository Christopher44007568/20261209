#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace membership {

inline constexpr std::size_t kBlockBits = 512;
inline constexpr std::size_t kProbes = 7;
inline constexpr double kLoadFactor = 48.0;
inline constexpr std::size_t kMaxBytes = 122ULL * 1024ULL * 1024ULL;
inline constexpr double kTheoreticalFalsePositiveRate = 0.00722;

struct alignas(64) CacheLineBlock {
    std::uint64_t words[8]{};
};

struct FilterStats {
    std::size_t blocks = 0;
    std::size_t bytes = 0;
    std::size_t expected_elements = 0;
    std::size_t supported_elements = 0;
    double load_factor = 0.0;
    double theoretical_false_positive_rate = kTheoreticalFalsePositiveRate;
};

class BlockedBloomFilter {
public:
    BlockedBloomFilter() = default;

    explicit BlockedBloomFilter(
        std::size_t expected_elements,
        std::uint64_t seed = 0
    )
        : seed_(seed) {
        if (expected_elements == 0) {
            throw std::invalid_argument("expected_elements must be positive");
        }

        const std::size_t blocks = required_blocks(expected_elements);
        if (blocks > max_blocks()) {
            throw std::length_error("filter would exceed the configured memory limit");
        }

        blocks_.resize(blocks);
        expected_elements_ = expected_elements;
    }

    static std::size_t required_blocks(std::size_t expected_elements) {
        return (expected_elements + static_cast<std::size_t>(kLoadFactor) - 1)
            / static_cast<std::size_t>(kLoadFactor);
    }

    static std::size_t max_blocks() {
        return kMaxBytes / sizeof(CacheLineBlock);
    }

    static std::size_t max_supported_elements() {
        return max_blocks() * static_cast<std::size_t>(kLoadFactor);
    }

    void add(std::uint64_t key) {
        const HashPair hashes = hash_pair(key);
        add_hashes(hashes);
    }

    void add(std::string_view key) {
        const HashPair hashes = hash_pair(key);
        add_hashes(hashes);
    }

    bool contains(std::uint64_t key) const {
        const HashPair hashes = hash_pair(key);
        return contains_hashes(hashes);
    }

    bool contains(std::string_view key) const {
        const HashPair hashes = hash_pair(key);
        return contains_hashes(hashes);
    }

    std::size_t count_present(
        const std::uint64_t* keys,
        std::size_t count,
        std::uint8_t* results = nullptr
    ) const {
        std::size_t present = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const bool found = contains(keys[i]);
            if (results != nullptr) {
                results[i] = static_cast<std::uint8_t>(found);
            }
            present += static_cast<std::size_t>(found);
        }
        return present;
    }

    std::size_t count_present_prefetch(
        const std::uint64_t* keys,
        std::size_t count,
        std::uint8_t* results = nullptr,
        std::size_t prefetch_distance = 32
    ) const {
        if (keys == nullptr || count == 0) {
            return 0;
        }
        if (prefetch_distance == 0) {
            return count_present(keys, count, results);
        }

        std::array<HashPair, 64> queued{};
        if (prefetch_distance > queued.size()) {
            prefetch_distance = queued.size();
        }
        std::size_t queued_count = 0;
        std::size_t head = 0;
        std::size_t tail = 0;
        std::size_t present = 0;

        for (std::size_t i = 0; i < count; ++i) {
            const HashPair hashes = hash_pair(keys[i]);
            prefetch_block(hashes.block);

            if (queued_count == prefetch_distance) {
                const bool found = contains_hashes(queued[head]);
                if (results != nullptr) {
                    results[i - queued_count] = static_cast<std::uint8_t>(found);
                }
                present += static_cast<std::size_t>(found);
                head = (head + 1) % queued.size();
                --queued_count;
            }
            queued[tail] = hashes;
            tail = (tail + 1) % queued.size();
            ++queued_count;
        }

        for (std::size_t slot = 0; slot < queued_count; ++slot) {
            const std::size_t index = count - queued_count + slot;
            const bool found = contains_hashes(queued[head]);
            head = (head + 1) % queued.size();
            if (results != nullptr) {
                results[index] = static_cast<std::uint8_t>(found);
            }
            present += static_cast<std::size_t>(found);
        }

        return present;
    }

    FilterStats stats() const {
        FilterStats result;
        result.blocks = blocks_.size();
        result.bytes = blocks_.size() * sizeof(CacheLineBlock);
        result.expected_elements = expected_elements_;
        result.supported_elements = blocks_.size()
            * static_cast<std::size_t>(kLoadFactor);
        result.load_factor = blocks_.empty()
            ? 0.0
            : static_cast<double>(expected_elements_) / blocks_.size();
        result.theoretical_false_positive_rate = kTheoreticalFalsePositiveRate;
        return result;
    }

    const CacheLineBlock* data() const noexcept {
        return blocks_.data();
    }

    std::size_t blocks() const noexcept {
        return blocks_.size();
    }

private:
    struct HashPair {
        std::uint64_t block = 0;
        std::uint64_t h1 = 0;
        std::uint64_t h2 = 0;
    };

    std::uint64_t seed_ = 0;
    std::size_t expected_elements_ = 0;
    std::vector<CacheLineBlock> blocks_;

    static std::uint64_t splitmix64(std::uint64_t value) {
        value += 0x9e3779b97f4a7c15ULL;
        value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31U);
    }

    HashPair hash_pair(std::uint64_t key) const {
        const std::uint64_t mixed = splitmix64(key ^ seed_);
        return {
            mixed % blocks_.size(),
            splitmix64(mixed),
            splitmix64(mixed + 0x9e3779b97f4a7c15ULL)
        };
    }

    HashPair hash_pair(std::string_view key) const {
        std::uint64_t fnv = 0xcbf29ce484222325ULL ^ seed_;
        for (unsigned char byte : key) {
            fnv ^= byte;
            fnv *= 0x100000001b3ULL;
        }
        const std::uint64_t mixed = splitmix64(fnv);
        return {
            mixed % blocks_.size(),
            splitmix64(mixed),
            splitmix64(mixed + 0x9e3779b97f4a7c15ULL)
        };
    }

    void add_hashes(const HashPair& hashes) {
        CacheLineBlock& block = blocks_[hashes.block];
        for (std::uint64_t probe = 0; probe < kProbes; ++probe) {
            const std::uint32_t position = probe_position(hashes, probe);
            block.words[position >> 6U] |=
                std::uint64_t{1} << (position & 63U);
        }
    }

    bool contains_hashes(const HashPair& hashes) const {
        const CacheLineBlock& block = blocks_[hashes.block];
        for (std::uint64_t probe = 0; probe < kProbes; ++probe) {
            const std::uint32_t position = probe_position(hashes, probe);
            if ((block.words[position >> 6U]
                & (std::uint64_t{1} << (position & 63U))) == 0) {
                return false;
            }
        }
        return true;
    }

    static std::uint32_t probe_position(
        const HashPair& hashes,
        std::uint64_t probe
    ) {
        const std::uint64_t mixed =
            hashes.h1 + probe * hashes.h2
            + (probe * probe + probe) / 2U;
        return static_cast<std::uint32_t>(mixed % kBlockBits);
    }

    void prefetch_block(std::size_t block) const {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_prefetch(
            static_cast<const char*>(
                static_cast<const void*>(&blocks_[block])
            ),
            _MM_HINT_T0
        );
#elif defined(__GNUC__)
        __builtin_prefetch(&blocks_[block], 0, 0);
#endif
    }
};

} // namespace membership
