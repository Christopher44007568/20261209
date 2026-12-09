#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace topk {

// One scored candidate. `index` is the candidate's position in its input
// batch and is the tie-breaker: for equal scores the smaller index ranks
// first (stable ranking, matching std::stable_sort on descending score).
struct Candidate {
    double score;
    std::uint32_t index;
};

// Total order used for ranking: higher score first; ties broken by smaller
// index. NaN scores are treated as lower than any real score so the order
// stays total even on hostile input.
inline bool ranks_before(const Candidate& a, const Candidate& b) {
    const bool a_nan = a.score != a.score;
    const bool b_nan = b.score != b.score;
    if (a_nan != b_nan) return b_nan;          // real score beats NaN
    if (a.score != b.score) return a.score > b.score;
    return a.index < b.index;
}

// Exact stable top-k for a single candidate list.
// Returns up to k indices of `candidates` in rank order
// (score descending, index ascending on ties). O(n log k).
std::vector<std::uint32_t> topk(const Candidate* candidates, std::size_t n,
                                std::size_t k);

inline std::vector<std::uint32_t> topk(const std::vector<Candidate>& candidates,
                                       std::size_t k) {
    return topk(candidates.data(), candidates.size(), k);
}

// Batch driver: runs one top-k query per list, reusing scratch memory.
// results[i] receives the ranked indices for lists[i].
void topk_batch(const std::vector<std::vector<Candidate>>& lists,
                std::size_t k,
                std::vector<std::vector<std::uint32_t>>& results);

}  // namespace topk
