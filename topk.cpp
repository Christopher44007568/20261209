#include "topk.hpp"

#include <algorithm>

namespace topk {

namespace {

// Scratch buffers reused across batch queries to avoid per-query allocation.
struct Scratch {
    std::vector<Candidate> buf;
    std::vector<std::uint32_t> out;
};

void topk_into(const Candidate* candidates, std::size_t n, std::size_t k,
               Scratch& scratch) {
    scratch.out.clear();
    if (k == 0 || n == 0) return;
    if (k > n) k = n;

    // Keep the best candidates seen so far in an unordered buffer of at most
    // 2k. Each candidate costs one comparison against the current k-th-best
    // cutoff; when the buffer fills, one nth_element compaction (O(k)) keeps
    // the top k and tightens the cutoff. Total O(n) regardless of input
    // order -- no adversarial worst case like an order-sensitive heap.
    std::vector<Candidate>& buf = scratch.buf;
    buf.clear();
    buf.reserve(2 * k);

    Candidate cutoff{};  // worst member of the current top-k; valid once full
    for (std::size_t i = 0; i < n; ++i) {
        const Candidate& cand = candidates[i];
        if (buf.size() >= k && !ranks_before(cand, cutoff)) continue;
        buf.push_back(cand);
        if (buf.size() < 2 * k) continue;
        const auto nth = buf.begin() + static_cast<std::ptrdiff_t>(k - 1);
        std::nth_element(buf.begin(), nth, buf.end(), ranks_before);
        buf.resize(k);
        cutoff = buf[k - 1];
    }

    // Extract exact rank order from the surviving buffer.
    const std::size_t kept = buf.size();
    const std::size_t take = kept < k ? kept : k;
    if (kept > k) {
        const auto nth = buf.begin() + static_cast<std::ptrdiff_t>(k - 1);
        std::nth_element(buf.begin(), nth, buf.end(), ranks_before);
        buf.resize(k);
    }
    std::sort(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(take),
              ranks_before);
    scratch.out.resize(take);
    for (std::size_t j = 0; j < take; ++j) scratch.out[j] = buf[j].index;
}

}  // namespace

std::vector<std::uint32_t> topk(const Candidate* candidates, std::size_t n,
                                std::size_t k) {
    Scratch scratch;
    topk_into(candidates, n, k, scratch);
    return scratch.out;
}

void topk_batch(const std::vector<std::vector<Candidate>>& lists,
                std::size_t k,
                std::vector<std::vector<std::uint32_t>>& results) {
    results.resize(lists.size());
    Scratch scratch;
    for (std::size_t q = 0; q < lists.size(); ++q) {
        topk_into(lists[q].data(), lists[q].size(), k, scratch);
        results[q] = scratch.out;
    }
}

}  // namespace topk
