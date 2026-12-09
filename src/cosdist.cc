#include "cosdist/cosdist.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>

#include "kernels.h"

namespace cosdist {

using Clock = std::chrono::steady_clock;

const char* StatusName(Status s) noexcept {
  switch (s) {
    case Status::Ok: return "Ok";
    case Status::InvalidArgument: return "InvalidArgument";
    case Status::NumericalError: return "NumericalError";
  }
  return "Unknown";
}

unsigned ResolveThreads(const Options& opts) {
  if (opts.num_threads > 0) return opts.num_threads;
  unsigned hw = std::thread::hardware_concurrency();
  return hw == 0 ? 1u : hw;
}

namespace {

struct Range {
  size_t begin;
  size_t end;
};

std::vector<Range> Partition(size_t n, unsigned threads) {
  std::vector<Range> ranges;
  threads = std::max(1u, threads);
  size_t chunk = (n + threads - 1) / threads;
  if (chunk == 0) chunk = n;
  for (size_t base = 0; base < n; base += chunk) {
    ranges.push_back({base, std::min(n, base + chunk)});
  }
  if (ranges.empty()) ranges.push_back({0, 0});
  return ranges;
}

template <class Fn>
void Parallel(const std::vector<Range>& ranges, unsigned threads, Fn&& fn) {
  if (ranges.size() == 1 || threads <= 1) {
    fn(ranges.front().begin, ranges.front().end, 0u);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(ranges.size() - 1);
  for (size_t t = 1; t < ranges.size(); ++t) {
    pool.emplace_back([&, t] { fn(ranges[t].begin, ranges[t].end, t); });
  }
  fn(ranges[0].begin, ranges[0].end, 0u);
  for (auto& th : pool) th.join();
}

}  // namespace

Result Normalize(float* data, size_t n, size_t dim, const Options& opts) {
  Result res;
  if (data == nullptr || dim == 0) {
    res.status = Status::InvalidArgument;
    return res;
  }
  if (n == 0) return res;

  unsigned threads = ResolveThreads(opts);
  auto ranges = Partition(n, threads);
  std::atomic<size_t> first_bad{SIZE_MAX};

  auto t0 = Clock::now();
  Parallel(ranges, threads, [&](size_t lo, size_t hi, unsigned /*tid*/) {
    for (size_t r = lo; r < hi; ++r) {
      float* row = data + r * dim;
      if (opts.check_finite && kernels::HasNonFinite(row, dim)) {
        size_t expected = SIZE_MAX;
        first_bad.compare_exchange_strong(expected, r);
        return;
      }
      float norm2 = kernels::NormSquared(row, dim);
      if (!std::isfinite(norm2) || norm2 <= 0.f) {
        size_t expected = SIZE_MAX;
        first_bad.compare_exchange_strong(expected, r);
        return;
      }
      float inv = 1.f / std::sqrt(norm2);
      for (size_t j = 0; j < dim; ++j) row[j] *= inv;
    }
  });
  auto t1 = Clock::now();

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  size_t bad = first_bad.load();
  if (bad != SIZE_MAX) {
    res.status = Status::NumericalError;
    res.bad_row = bad;
  }
  return res;
}

Result BatchDistances(const float* data, size_t n, size_t dim,
                      const float* query, float* distances,
                      const Options& opts) {
  Result res;
  if (data == nullptr || query == nullptr || distances == nullptr ||
      dim == 0) {
    res.status = Status::InvalidArgument;
    return res;
  }
  if (n == 0) return res;

  if (opts.check_finite && kernels::HasNonFinite(query, dim)) {
    res.status = Status::NumericalError;
    res.bad_row = SIZE_MAX;
    return res;
  }

  unsigned threads = ResolveThreads(opts);
  auto ranges = Partition(n, threads);

  auto t0 = Clock::now();
  Parallel(ranges, threads, [&](size_t lo, size_t hi, unsigned /*tid*/) {
    for (size_t r = lo; r < hi; ++r) {
      float dot = kernels::Dot(data + r * dim, query, dim);
      float d = 1.f - dot;
      // Cosine distance lives in [0, 2]; only widen for float round-off.
      if (d < 0.f && d > -1e-6f) d = 0.f;
      if (d > 2.f && d < 2.f + 1e-6f) d = 2.f;
      distances[r] = d;
    }
  });
  auto t1 = Clock::now();

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

Result Compute(float* data, size_t n, size_t dim, const float* query,
               float* distances, const Options& opts) {
  Result res;
  if (query == nullptr) {
    res.status = Status::InvalidArgument;
    return res;
  }

  auto t0 = Clock::now();
  Result norm_res = Normalize(data, n, dim, opts);
  if (norm_res.status != Status::Ok) {
    res.status = norm_res.status;
    res.bad_row = norm_res.bad_row;
    res.elapsed_ms = norm_res.elapsed_ms;
    return res;
  }

  std::vector<float> query_unit(query, query + dim);
  Result query_res = Normalize(query_unit.data(), 1, dim, opts);
  if (query_res.status != Status::Ok) {
    res.status = Status::NumericalError;
    res.bad_row = SIZE_MAX;
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  }

  Options skip_finite = opts;
  skip_finite.check_finite = false;  // query_unit is already verified finite
  Result dist_res =
      BatchDistances(data, n, dim, query_unit.data(), distances, skip_finite);
  auto t1 = Clock::now();
  if (dist_res.status != Status::Ok) {
    res.status = dist_res.status;
    res.bad_row = dist_res.bad_row;
  }
  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  return res;
}

Status TopK(const float* distances, size_t n, size_t k,
            std::vector<Scored>& out) {
  if (distances == nullptr || k == 0 || n == 0)
    return Status::InvalidArgument;
  k = std::min(k, n);
  std::vector<Scored> all(n);
  for (size_t i = 0; i < n; ++i) {
    all[i] = {static_cast<uint32_t>(i), distances[i]};
  }
  auto cmp = [](const Scored& x, const Scored& y) {
    if (x.distance != y.distance) return x.distance < y.distance;
    return x.index < y.index;
  };
  std::nth_element(all.begin(), all.begin() + static_cast<ptrdiff_t>(k - 1),
                   all.end(), cmp);
  std::sort(all.begin(), all.begin() + static_cast<ptrdiff_t>(k), cmp);
  all.resize(k);
  out = std::move(all);
  return Status::Ok;
}

}  // namespace cosdist
