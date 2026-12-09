#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

#include "cosdist/cosdist.h"

namespace {

int g_failures = 0;

void Check(bool cond, const char* name) {
  if (cond) {
    std::printf("[PASS] %s\n", name);
  } else {
    std::printf("[FAIL] %s\n", name);
    ++g_failures;
  }
}

bool Nearly(float a, float b, float tol = 1e-5f) {
  return std::abs(a - b) <= tol * (1.f + std::abs(b));
}

void TestOrthogonalAndParallel() {
  // Two orthogonal unit vectors -> distance 1; identical -> distance 0.
  const size_t dim = 4;
  std::vector<float> data = {
      1.f, 0.f, 0.f, 0.f,   // e0
      0.f, 1.f, 0.f, 0.f,   // e1
      2.f, 0.f, 0.f, 0.f,   // same direction as e0, unnormalized
      1.f, 1.f, 0.f, 0.f,   // 45 degrees from e0
  };
  std::vector<float> query = {3.f, 0.f, 0.f, 0.f};
  std::vector<float> dist(data.size() / dim);

  cosdist::Options seq;
  seq.num_threads = 1;
  auto res = cosdist::Compute(data.data(), dist.size(), dim, query.data(),
                              dist.data(), seq);
  Check(res.status == cosdist::Status::Ok, "basic: status ok");
  Check(Nearly(dist[0], 0.f), "basic: identical direction d=0");
  Check(Nearly(dist[1], 1.f), "basic: orthogonal d=1");
  Check(Nearly(dist[2], 0.f), "basic: scaled identical d=0");
  Check(Nearly(dist[3], 1.f - std::sqrt(0.5f)), "basic: 45deg d=1-1/sqrt2");
}

void TestAgainstDoubleReference() {
  const size_t n = 512, dim = 33;
  std::vector<float> data(n * dim);
  uint32_t s = 12345;
  auto rnd = [&] {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return static_cast<float>(s) / 4294967296.f - 0.5f;
  };
  for (float& v : data) v = rnd();
  std::vector<float> query(dim);
  for (float& v : query) v = rnd();

  std::vector<float> ref_dist(n);
  double qnorm2 = 0.0;
  for (size_t j = 0; j < dim; ++j) qnorm2 += double(query[j]) * query[j];
  for (size_t r = 0; r < n; ++r) {
    double rnorm2 = 0.0, dot = 0.0;
    for (size_t j = 0; j < dim; ++j) {
      float v = data[r * dim + j];
      rnorm2 += double(v) * v;
      dot += double(v) * double(query[j]);
    }
    ref_dist[r] = static_cast<float>(1.0 - dot / std::sqrt(rnorm2 * qnorm2));
  }

  std::vector<float> dist(n);
  auto res = cosdist::Compute(data.data(), n, dim, query.data(), dist.data());
  Check(res.status == cosdist::Status::Ok, "reference: status ok");
  int bad = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!Nearly(dist[i], ref_dist[i], 2e-5f)) ++bad;
  }
  Check(bad == 0, "reference: all distances match double precision");

  std::vector<cosdist::Scored> top;
  auto tstat = cosdist::TopK(dist.data(), n, 10, top);
  Check(tstat == cosdist::Status::Ok && top.size() == 10, "topk: returns 10");
  bool sorted = true;
  for (size_t i = 1; i < top.size(); ++i) {
    if (top[i - 1].distance > top[i].distance) sorted = false;
  }
  Check(sorted, "topk: ascending order");

  std::vector<uint32_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    if (ref_dist[a] != ref_dist[b]) return ref_dist[a] < ref_dist[b];
    return a < b;
  });
  int rank_bad = 0;
  for (size_t i = 0; i < 10; ++i) {
    if (top[i].index != order[i] &&
        std::abs(float(ref_dist[top[i].index]) - ref_dist[order[i]]) > 2e-5f)
      ++rank_bad;
  }
  Check(rank_bad == 0, "topk: ranking matches reference");
}

void TestOppositeVectors() {
  const size_t dim = 3;
  std::vector<float> data = {-2.f, 3.f, -1.f};
  std::vector<float> query = {4.f, -6.f, 2.f};  // exact opposite direction
  std::vector<float> dist(1);
  auto res = cosdist::Compute(data.data(), 1, dim, query.data(), dist.data());
  Check(res.status == cosdist::Status::Ok, "opposite: status ok");
  Check(Nearly(dist[0], 2.f), "opposite: anti-parallel d=2");
}

void TestThreadConsistency() {
  const size_t n = 2000, dim = 48;
  std::vector<float> base(n * dim);
  uint32_t s = 777;
  auto rnd = [&] {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return static_cast<float>(s) / 4294967296.f - 0.5f;
  };
  for (float& v : base) v = rnd();
  std::vector<float> query(dim);
  for (float& v : query) v = rnd();

  std::vector<float> d1(n), d2(n);
  std::vector<float> c1 = base, c2 = base;
  cosdist::Options o1, o2;
  o1.num_threads = 1;
  o2.num_threads = 4;
  auto r1 = cosdist::Compute(c1.data(), n, dim, query.data(), d1.data(), o1);
  auto r2 = cosdist::Compute(c2.data(), n, dim, query.data(), d2.data(), o2);
  Check(r1.status == cosdist::Status::Ok && r2.status == cosdist::Status::Ok,
        "threads: both runs ok");
  int diffs = 0;
  for (size_t i = 0; i < n; ++i) {
    if (d1[i] != d2[i]) ++diffs;
  }
  Check(diffs == 0, "threads: sequential and parallel results identical");
}

void TestAnomalies() {
  const size_t n = 64, dim = 16;
  auto make = [&] {
    std::vector<float> v(n * dim, 0.1f);
    return v;
  };
  std::vector<float> query(dim, 0.2f);
  std::vector<float> dist(n);

  auto nan_data = make();
  nan_data[10 * dim + 3] = std::numeric_limits<float>::quiet_NaN();
  auto r_nan = cosdist::Compute(nan_data.data(), n, dim, query.data(),
                                dist.data());
  Check(r_nan.status == cosdist::Status::NumericalError &&
            r_nan.bad_row == 10,
        "anomaly: NaN row detected with row index");

  auto inf_data = make();
  inf_data[20 * dim] = std::numeric_limits<float>::infinity();
  auto r_inf = cosdist::Compute(inf_data.data(), n, dim, query.data(),
                                dist.data());
  Check(r_inf.status == cosdist::Status::NumericalError &&
            r_inf.bad_row == 20,
        "anomaly: Inf row detected with row index");

  auto zero_data = make();
  for (size_t j = 0; j < dim; ++j) zero_data[30 * dim + j] = 0.f;
  auto r_zero = cosdist::Compute(zero_data.data(), n, dim, query.data(),
                                 dist.data());
  Check(r_zero.status == cosdist::Status::NumericalError &&
            r_zero.bad_row == 30,
        "anomaly: zero-norm row detected with row index");

  std::vector<float> q_bad(dim, 1.f);
  q_bad[0] = std::numeric_limits<float>::quiet_NaN();
  auto good = make();
  auto r_q = cosdist::Compute(good.data(), n, dim, q_bad.data(), dist.data());
  Check(r_q.status == cosdist::Status::NumericalError,
        "anomaly: non-finite query detected");
}

void TestInvalidAndEdge() {
  std::vector<float> data(8, 1.f);
  std::vector<float> q(4, 1.f);
  std::vector<float> d(2);
  Check(cosdist::Compute(nullptr, 2, 4, q.data(), d.data()).status ==
            cosdist::Status::InvalidArgument,
        "edge: null data rejected");
  Check(cosdist::Compute(data.data(), 2, 4, nullptr, d.data()).status ==
            cosdist::Status::InvalidArgument,
        "edge: null query rejected");
  Check(cosdist::Compute(data.data(), 2, 0, q.data(), d.data()).status ==
            cosdist::Status::InvalidArgument,
        "edge: zero dim rejected");
  Check(cosdist::Compute(data.data(), 0, 4, q.data(), d.data()).status ==
            cosdist::Status::Ok,
        "edge: zero rows is a valid no-op");
  std::vector<cosdist::Scored> top;
  Check(cosdist::TopK(d.data(), 2, 0, top) ==
            cosdist::Status::InvalidArgument,
        "edge: topk k=0 rejected");
}

}  // namespace

int main() {
  TestOrthogonalAndParallel();
  TestOppositeVectors();
  TestAgainstDoubleReference();
  TestThreadConsistency();
  TestAnomalies();
  TestInvalidAndEdge();
  std::printf("\n%s (%d failures)\n", g_failures == 0 ? "ALL TESTS PASSED"
                                                      : "TESTS FAILED",
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
