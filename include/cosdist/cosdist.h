#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cosdist {

enum class Status : int {
  Ok = 0,
  InvalidArgument = 1,
  NumericalError = 2,
};

const char* StatusName(Status s) noexcept;

struct Options {
  unsigned num_threads = 0;  // 0 -> hardware concurrency, 1 -> sequential
  bool check_finite = true;  // verify every input value is finite
};

struct Result {
  Status status = Status::Ok;
  size_t bad_row = SIZE_MAX;   // first offending row when status != Ok
  double elapsed_ms = 0.0;     // timed kernel work (normalization + distances)
};

// Compute the number of worker threads implied by the options.
unsigned ResolveThreads(const Options& opts);

// Normalize every row of `data` (row-major, n rows x dim columns) in place so
// that each row becomes a unit vector. Rows that are non-finite, empty or have
// zero norm yield Status::NumericalError with `bad_row` set; rows at and after
// `bad_row` are left unnormalized.
Result Normalize(float* data, size_t n, size_t dim, const Options& opts = {});

// Cosine distances d_i = 1 - dot(query, row_i) for a pre-normalized corpus.
// `query` must be a finite unit vector; the corpus must be the output of
// Normalize. Finite checks run when opts.check_finite is true.
Result BatchDistances(const float* data, size_t n, size_t dim,
                      const float* query, float* distances,
                      const Options& opts = {});

// One-shot convenience: normalize `data` in place and normalize a private
// scratch copy of `query`, then compute distances. On numerical failure the
// returned status is non-Ok and distances are partially written; callers must
// discard the run (it is not benchmarked).
Result Compute(float* data, size_t n, size_t dim, const float* query,
               float* distances, const Options& opts = {});

struct Scored {
  uint32_t index;
  float distance;
};

// Select the `k` smallest distances (ties broken by ascending index) and write
// them sorted ascending into `out` (resized to min(k, n)).
Status TopK(const float* distances, size_t n, size_t k,
            std::vector<Scored>& out);

}  // namespace cosdist
