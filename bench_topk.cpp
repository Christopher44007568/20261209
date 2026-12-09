#include "topk.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    constexpr std::size_t kQueries = 100;
    constexpr std::size_t kCandidates = 100000;
    constexpr std::size_t kK = 100;
    constexpr double kBudgetMs = 80.0;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> score(-1e6, 1e6);

    std::vector<std::vector<topk::Candidate>> lists(kQueries);
    for (auto& list : lists) {
        list.resize(kCandidates);
        for (std::size_t i = 0; i < kCandidates; ++i)
            list[i] = {score(rng), static_cast<std::uint32_t>(i)};
    }

    // Warm-up, then timed run.
    std::vector<std::vector<std::uint32_t>> results;
    topk::topk_batch(lists, kK, results);

    const auto start = std::chrono::steady_clock::now();
    topk::topk_batch(lists, kK, results);
    const auto stop = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(stop - start).count();

    std::printf("%zu queries x %zu candidates, k=%zu: %.2f ms (budget %.0f ms) -> %s\n",
                kQueries, kCandidates, kK, ms, kBudgetMs,
                ms < kBudgetMs ? "PASS" : "FAIL");
    return ms < kBudgetMs ? 0 : 1;
}
