#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace floatcol {

// IEEE-754 binary32 bit pattern -> strictly ordered, collision-free uint32
// key. This is a bijection over all 2^32 bit patterns (including NaNs, +/-0
// and infinities), so sorting the keys and mapping back yields a deterministic
// total order of the original multiset for every possible input order.
//
// Order: negative NaNs, -inf, negative normals, negative subnormals, -0.0,
// +0.0, positive subnormals, positive normals, +inf, positive NaNs. Distinct
// NaN payloads keep distinct, fixed positions; -0.0 precedes +0.0.
inline std::uint32_t float_to_key(float value) noexcept {
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    constexpr std::uint32_t kSignMask = std::uint32_t{1} << 31;
    if ((bits & kSignMask) != 0) {
        return ~bits;
    }
    return bits | kSignMask;
}

inline float key_to_float(std::uint32_t key) noexcept {
    constexpr std::uint32_t kSignMask = std::uint32_t{1} << 31;
    const std::uint32_t bits =
        (key & kSignMask) != 0 ? (key ^ kSignMask) : ~key;
    return std::bit_cast<float>(bits);
}

inline std::uint32_t radix_digit(std::uint32_t key, unsigned shift,
                                 unsigned width) noexcept {
    return (key >> shift) & ((std::uint32_t{1} << width) - 1u);
}

constexpr unsigned kRadixBits = 11u;
constexpr std::size_t kRadixBuckets = std::size_t{1} << kRadixBits;
constexpr std::size_t kSmallSegment = 128;

// In-place American-flag partition over keys[0, n). counts[b] on entry holds
// bucket b's size; it is consumed into moving cursors.
template <class DigitFn>
void radix_partition(std::uint32_t* keys,
                     std::size_t* counts, std::size_t bucket_count,
                     DigitFn digit) {
    std::vector<std::size_t> cursor(bucket_count);
    std::vector<std::size_t> finish(bucket_count);
    std::size_t offset = 0;
    for (std::size_t b = 0; b < bucket_count; ++b) {
        cursor[b] = offset;
        offset += counts[b];
        finish[b] = offset;
    }
    std::size_t bucket = 0;
    while (bucket < bucket_count) {
        std::size_t pos = cursor[bucket];
        if (pos >= finish[bucket]) {
            ++bucket;
            continue;
        }
        const std::size_t target = digit(keys[pos]);
        if (target == bucket) {
            cursor[bucket] = pos + 1;
        } else {
            // Swap into the target bucket's next free slot. The target
            // cursor advances past the placed element; the current cursor
            // stays put so the swapped-in value is re-examined.
            std::swap(keys[pos], keys[cursor[target]]);
            cursor[target] += 1;
        }
    }
}

struct RadixTask {
    std::uint32_t* base;
    std::size_t size;
    unsigned shift;
};

// Lock-free parallel MSD radix engine. The first 11-bit partition produces
// kRadixBuckets independent top-level buckets; workers claim whole buckets
// through an atomic cursor and finish each bucket entirely on thread-local
// storage, so there is no mutex, condition variable or shared task queue on
// the hot path. Buckets never overlap, hence the result is deterministic.
class RadixEngine {
public:
    RadixEngine(std::uint32_t* data, std::size_t size, unsigned threads)
        : data_(data), size_(size),
          thread_count_(std::max(1u, threads)) {}

    void run() {
        if (size_ < 2) {
            return;
        }

        // Top-level MSD pass over bits [31..21], executed once.
        std::vector<std::size_t> counts(kRadixBuckets, 0);
        for (std::size_t i = 0; i < size_; ++i) {
            ++counts[radix_digit(data_[i], 21u, kRadixBits)];
        }
        const std::vector<std::size_t> bucket_sizes = counts;
        radix_partition(data_, counts.data(), kRadixBuckets,
                        [](std::uint32_t key) {
                            return radix_digit(key, 21u, kRadixBits);
                        });

        std::size_t offset = 0;
        for (std::size_t b = 0; b < kRadixBuckets; ++b) {
            if (bucket_sizes[b] > 1) {
                buckets_.push_back({data_ + offset, bucket_sizes[b], 20u});
            }
            offset += bucket_sizes[b];
        }
        next_bucket_.store(0, std::memory_order_relaxed);

        if (thread_count_ <= 1 || buckets_.empty()) {
            Worker worker(*this);
            worker.drain();
            return;
        }

        std::vector<std::thread> threads;
        threads.reserve(thread_count_ - 1);
        for (unsigned t = 1; t < thread_count_; ++t) {
            threads.emplace_back([this] { Worker(*this).drain(); });
        }
        Worker(*this).drain();
        for (auto& thread : threads) {
            thread.join();
        }
    }

private:
    struct Worker {
        explicit Worker(RadixEngine& engine) : engine_(engine) {
            histogram_.resize(kRadixBuckets);
        }

        void drain() {
            RadixTask task;
            while (claim(task)) {
                local_.clear();
                local_.push_back(task);
                while (!local_.empty()) {
                    RadixTask current = local_.back();
                    local_.pop_back();
                    process_segment(current);
                }
            }
        }

        bool claim(RadixTask& task) {
            const std::size_t index =
                engine_.next_bucket_.fetch_add(1,
                                                std::memory_order_relaxed);
            if (index >= engine_.buckets_.size()) {
                return false;
            }
            task = engine_.buckets_[index];
            return true;
        }

        void process_segment(const RadixTask& task_segment) {
            std::uint32_t* base = task_segment.base;
            std::size_t n = task_segment.size;
            const unsigned shift = task_segment.shift;
            if (n <= 1) {
                return;
            }
            if (n <= kSmallSegment) {
                std::sort(base, base + n);
                return;
            }

            // Owns the low (shift+1) bits [shift..0]; take the top
            // kRadixBits of those (fewer on the final pass).
            const unsigned width = std::min(kRadixBits, shift + 1u);
            const std::size_t bucket_count = std::size_t{1} << width;
            const unsigned digit_shift = shift + 1u - width;
            std::fill(histogram_.begin(),
                      histogram_.begin() + bucket_count, 0);
            for (std::size_t i = 0; i < n; ++i) {
                ++histogram_[radix_digit(base[i], digit_shift, width)];
            }
            const std::vector<std::size_t> sizes(
                histogram_.begin(), histogram_.begin() + bucket_count);
            radix_partition(base, histogram_.data(), bucket_count,
                            [digit_shift, width](std::uint32_t key) {
                                return radix_digit(key, digit_shift, width);
                            });

            const bool terminal = digit_shift == 0u;
            std::size_t prefix = 0;
            if (terminal) {
                for (std::size_t b = 0; b < bucket_count; ++b) {
                    if (sizes[b] > 1) {
                        std::sort(base + prefix,
                                  base + prefix + sizes[b]);
                    }
                    prefix += sizes[b];
                }
                return;
            }
            const unsigned next_shift = digit_shift - 1u;
            for (std::size_t b = 0; b < bucket_count; ++b) {
                if (sizes[b] > 1) {
                    local_.push_back(
                        {base + prefix, sizes[b], next_shift});
                }
                prefix += sizes[b];
            }
        }

        RadixEngine& engine_;
        std::vector<std::size_t> histogram_;
        std::vector<RadixTask> local_;
    };

    std::uint32_t* data_;
    std::size_t size_;
    unsigned thread_count_;
    std::vector<RadixTask> buckets_;
    std::atomic<std::size_t> next_bucket_{0};
};


// Sort a column of IEEE-754 binary32 values in place. The result depends only
// on the input multiset, not its order. thread_count == 0 uses all hardware
// threads; pass 1 for a deterministic single-threaded run.
inline void sort_float_column(float* values, std::size_t count,
                              unsigned thread_count = 0) {
    if (count < 2) {
        return;
    }
    if (thread_count == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        thread_count = hw == 0 ? 1u : hw;
    }

    auto* keys = reinterpret_cast<std::uint32_t*>(values);
    for (std::size_t i = 0; i < count; ++i) {
        keys[i] = float_to_key(values[i]);
    }

    RadixEngine(keys, count, thread_count).run();

    for (std::size_t i = 0; i < count; ++i) {
        values[i] = key_to_float(keys[i]);
    }
}

inline void sort_float_column(std::vector<float>& values,
                              unsigned thread_count = 0) {
    sort_float_column(values.data(), values.size(), thread_count);
}

}  // namespace floatcol
