#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "cosdist/cosdist.h"
#include "kernels.h"

namespace {

uint64_t rng_state[2];

uint64_t SplitMix64(uint64_t& z) {
  z += 0x9e3779b97f4a7c15ULL;
  uint64_t x = z;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Standard-normal sample via Box-Muller; mean 0, unit variance.
float NextNormal() {
  auto next_u = [&] {
  uint64_t s0 = rng_state[0];
  uint64_t s1 = rng_state[1];
  uint64_t result = s0 + s1;
  s1 ^= s0;
  rng_state[0] = ((s0 << 24) | (s0 >> 40)) ^ s1 ^ (s1 << 16);
  rng_state[1] = (s1 << 37) | (s1 >> 27);
  return (result >> 11) * 0x1.0p-53;
  };
  float u1 = static_cast<float>(next_u());
  float u2 = static_cast<float>(next_u());
  if (u1 < 1e-30f) u1 = 1e-30f;
  return std::sqrt(-2.f * std::log(u1)) *
         std::cos(6.283185307179586f * u2);
}

size_t PeakRssMb() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  // Linux reports kilobytes.
  return static_cast<size_t>(ru.ru_maxrss) / 1024;
}

struct Args {
  size_t n = 1'000'000;
  size_t dim = 96;
  size_t k = 100;
  unsigned threads = 0;
  int iters = 3;
  uint64_t seed = 20261209;
  bool verify = true;
  bool anomaly = false;
};

void PrintUsage() {
  std::puts(
      "usage: cosdist_bench [n] [dim] [k] [threads] [iters] [seed]\n"
      "  env ANOMALY=1 injects a NaN row (performance not measured)\n"
      "  env NOVERIFY=1 skips reference ranking check\n");
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    char* end = nullptr;
    unsigned long long v = std::strtoull(argv[i], &end, 10);
    if (end == argv[i]) { PrintUsage(); return 2; }
    switch (i) {
      case 1: args.n = v; break;
      case 2: args.dim = v; break;
      case 3: args.k = v; break;
      case 4: args.threads = static_cast<unsigned>(v); break;
      case 5: args.iters = static_cast<int>(v); break;
      case 6: args.seed = v; break;
      default: PrintUsage(); return 2;
    }
  }
  if (const char* env = std::getenv("ANOMALY")) args.anomaly = env[0] == '1';
  if (const char* env = std::getenv("NOVERIFY")) args.verify = env[0] != '1';

  auto feats = cosdist::kernels::DetectCpu();
  std::printf("cpu: avx2=%d fma=%d | n=%zu dim=%zu k=%zu threads=%u\n",
              feats.avx2, feats.fma, args.n, args.dim, args.k,
              cosdist::ResolveThreads({args.threads}));

  // ---- deterministic raw (unnormalized) data ------------------------------
  uint64_t sm = args.seed;
  rng_state[0] = SplitMix64(sm);
  rng_state[1] = SplitMix64(sm);

  std::vector<float> data(args.n * args.dim);
  for (float& v : data) v = NextNormal();
  std::vector<float> query(args.dim);
  for (float& v : query) v = NextNormal();

  if (args.anomaly) {
    size_t bad = args.n / 2;
    data[bad * args.dim + (args.dim / 2)] =
        std::numeric_limits<float>::quiet_NaN();
    std::printf("injected NaN at row %zu\n", bad);
  }

  std::vector<float> distances(args.n);
  cosdist::Options opts;
  opts.num_threads = args.threads;

  // ---- anomaly path: failure must be reported, never benchmarked ----------
  if (args.anomaly) {
    cosdist::Result res =
        cosdist::Compute(data.data(), args.n, args.dim, query.data(),
                         distances.data(), opts);
    std::printf("status=%s bad_row=%zu (run discarded, no perf recorded)\n",
                cosdist::StatusName(res.status), res.bad_row);
    if (res.status != cosdist::Status::NumericalError) {
      std::fputs("FAIL: anomaly was not detected\n", stderr);
      return 1;
    }
    std::printf("peak_rss=%zuMB\n", PeakRssMb());
    return 0;
  }

  // ---- timed runs ----------------------------------------------------------
  double best_ms = 1e300;
  double median_ms = 0.0;
  double e2e_median_ms = 0.0;
  std::vector<double> times;
  std::vector<double> e2e_times;
  cosdist::Result last;
  for (int it = 0; it < args.iters; ++it) {
    // Restore raw data each iteration because Compute normalizes in place.
    auto wall0 = std::chrono::steady_clock::now();
    uint64_t sm2 = args.seed;
    rng_state[0] = SplitMix64(sm2);
    rng_state[1] = SplitMix64(sm2);
    for (float& v : data) v = NextNormal();

    cosdist::Result res =
        cosdist::Compute(data.data(), args.n, args.dim, query.data(),
                         distances.data(), opts);
    if (res.status != cosdist::Status::Ok) {
      std::fprintf(stderr, "FAIL: unexpected status %s at row %zu\n",
                   cosdist::StatusName(res.status), res.bad_row);
      return 1;
    }
    last = res;
    times.push_back(res.elapsed_ms);
    e2e_times.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0)
            .count());
    best_ms = std::min(best_ms, res.elapsed_ms);
  }
  std::sort(times.begin(), times.end());
  median_ms = times[times.size() / 2];
  std::sort(e2e_times.begin(), e2e_times.end());
  e2e_median_ms = e2e_times[e2e_times.size() / 2];

  size_t rss = PeakRssMb();
  std::printf("kernel time (normalize+distances): median=%.2fms best=%.2fms\n",
              median_ms, best_ms);
  std::printf("end-to-end (incl. data restore): median=%.2fms\n",
              e2e_median_ms);
  std::printf("last run detail=%.2fms peak_rss=%zuMB\n", last.elapsed_ms, rss);

  // ---- reference ranking in double precision -------------------------------
  bool ranking_ok = true;
  if (args.verify) {
    // `data` is now the normalized corpus; recompute authoritative distances.
    std::vector<double> ref(args.n);
    double qnorm2 = 0.0;
    for (size_t j = 0; j < args.dim; ++j) qnorm2 += double(query[j]) * query[j];
    double qinv = 1.0 / std::sqrt(qnorm2);
    for (size_t r = 0; r < args.n; ++r) {
      const float* row = data.data() + r * args.dim;
      double dot = 0.0;
      for (size_t j = 0; j < args.dim; ++j) {
        dot += double(row[j]) * (double(query[j]) * qinv);
      }
      double d = 1.0 - dot;
      ref[r] = std::min(2.0, std::max(0.0, d));
    }

    std::vector<uint32_t> ref_order(args.n);
    std::iota(ref_order.begin(), ref_order.end(), 0u);
    size_t kk = std::min(args.k, args.n);
    std::partial_sort(ref_order.begin(),
                      ref_order.begin() + static_cast<ptrdiff_t>(kk),
                      ref_order.end(),
                      [&](uint32_t a, uint32_t b) {
                        if (ref[a] != ref[b]) return ref[a] < ref[b];
                        return a < b;
                      });

    std::vector<cosdist::Scored> top;
    if (cosdist::TopK(distances.data(), args.n, kk, top) !=
        cosdist::Status::Ok) {
      std::fputs("FAIL: TopK error\n", stderr);
      return 1;
    }

    const double kRankTol = 2e-5;
    size_t mismatches = 0;
    for (size_t i = 0; i < kk; ++i) {
      uint32_t got = top[i].index;
      uint32_t want = ref_order[i];
      if (got == want) continue;
      if (std::abs(ref[got] - ref[want]) <= kRankTol) continue;  // near tie
      ++mismatches;
      if (mismatches <= 5) {
        std::fprintf(stderr,
                     "rank %zu mismatch: got idx=%u d=%.8f ref idx=%u d=%.8f\n",
                     i, got, ref[got], want, ref[want]);
      }
    }
    ranking_ok = mismatches == 0;
    std::printf("ranking check: top-%zu %s (%zu mismatches)\n", kk,
                ranking_ok ? "PASS" : "FAIL", mismatches);
  }

  bool time_ok = median_ms < 120.0;
  bool rss_ok = rss <= 512;
  std::printf("thresholds: time<%dms %s | rss<=%dMB %s\n", 120,
              time_ok ? "PASS" : "FAIL", 512, rss_ok ? "PASS" : "FAIL");
  return (ranking_ok && time_ok && rss_ok) ? 0 : 1;
}
