#include "topk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int failures = 0;

#define CHECK(cond)                                              \
    do {                                                         \
        if (!(cond)) {                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, \
                        #cond);                                  \
            ++failures;                                          \
        }                                                        \
    } while (0)

// Reference: stable sort by descending score keeps input order within ties.
std::vector<std::uint32_t> reference(const std::vector<topk::Candidate>& cands,
                                     std::size_t k) {
    std::vector<topk::Candidate> sorted = cands;
    std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        const bool a_nan = a.score != a.score;
        const bool b_nan = b.score != b.score;
        if (a_nan != b_nan) return b_nan;
        return a.score > b.score;
    });
    if (k > sorted.size()) k = sorted.size();
    std::vector<std::uint32_t> out(k);
    for (std::size_t i = 0; i < k; ++i) out[i] = sorted[i].index;
    return out;
}

std::vector<topk::Candidate> make_list(std::mt19937_64& rng, std::size_t n,
                                       int distinct_scores) {
    std::vector<topk::Candidate> cands(n);
    std::uniform_int_distribution<int> pick(0, distinct_scores - 1);
    for (std::size_t i = 0; i < n; ++i)
        cands[i] = {pick(rng) * 0.5, static_cast<std::uint32_t>(i)};
    return cands;
}

void expect_eq(const std::vector<topk::Candidate>& cands, std::size_t k) {
    const auto got = topk::topk(cands, k);
    const auto want = reference(cands, k);
    CHECK(got == want);
}

}  // namespace

int main() {
    std::mt19937_64 rng(20261209);

    // Edge cases.
    expect_eq({}, 0);
    expect_eq({}, 5);
    expect_eq({{1.0, 0}}, 1);
    expect_eq({{1.0, 0}}, 10);  // k > n
    expect_eq({{2.0, 0}, {2.0, 1}, {2.0, 2}}, 2);  // all tied

    // NaN sinks below everything, including -inf.
    const double nan = std::nan("");
    const double inf = std::numeric_limits<double>::infinity();
    expect_eq({{nan, 0}, {-inf, 1}, {1.0, 2}, {nan, 3}}, 4);

    // Heavy ties: few distinct scores over many candidates.
    for (int distinct : {1, 2, 3, 7, 64}) {
        for (std::size_t k : {1ul, 3ul, 100ul, 1000ul}) {
            expect_eq(make_list(rng, 100000, distinct), k);
        }
    }

    // Randomized fuzz across sizes and k values.
    for (int iter = 0; iter < 300; ++iter) {
        const std::size_t n = 1 + rng() % 5000;
        const std::size_t k = rng() % (n + 2);
        expect_eq(make_list(rng, n, 1 + static_cast<int>(rng() % 50)), k);
    }

    // Batch path must match the single-query path exactly.
    std::vector<std::vector<topk::Candidate>> lists;
    for (int q = 0; q < 32; ++q)
        lists.push_back(make_list(rng, 1000 + rng() % 9000, 1 + static_cast<int>(rng() % 20)));
    std::vector<std::vector<std::uint32_t>> batch;
    topk::topk_batch(lists, 50, batch);
    for (std::size_t q = 0; q < lists.size(); ++q)
        CHECK(batch[q] == reference(lists[q], 50));

    if (failures == 0) std::printf("all tests passed\n");
    return failures == 0 ? 0 : 1;
}
