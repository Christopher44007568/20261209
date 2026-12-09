#include "kernels.h"

#include <cmath>
#include <cfloat>

#if defined(__x86_64__) || defined(_M_X64)
#define COSDIST_X64 1
#include <immintrin.h>
#endif

namespace cosdist::kernels {
namespace {

float DotScalar(const float* a, const float* b, size_t n) noexcept {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

float NormSquaredScalar(const float* a, size_t n) noexcept {
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * a[i];
    s1 += a[i + 1] * a[i + 1];
    s2 += a[i + 2] * a[i + 2];
    s3 += a[i + 3] * a[i + 3];
  }
  for (; i < n; ++i) s0 += a[i] * a[i];
  return (s0 + s1) + (s2 + s3);
}

bool HasNonFiniteScalar(const float* a, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return true;
  }
  return false;
}

#ifdef COSDIST_X64
#define COSDIST_TARGET_AVX2 __attribute__((target("avx2,fma")))
COSDIST_TARGET_AVX2
float DotAvx2(const float* a, const float* b, size_t n) noexcept {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps();
  __m256 s3 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                         _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16),
                         _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24),
                         _mm256_loadu_ps(b + i + 24), s3);
  }
  __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  for (; i + 8 <= n; i += 8) {
    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, acc);
  float sum = 0.f;
  for (float v : tmp) sum += v;
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

COSDIST_TARGET_AVX2
float NormSquaredAvx2(const float* a, size_t n) noexcept {
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 x0 = _mm256_loadu_ps(a + i);
    __m256 x1 = _mm256_loadu_ps(a + i + 8);
    s0 = _mm256_fmadd_ps(x0, x0, s0);
    s1 = _mm256_fmadd_ps(x1, x1, s1);
  }
  __m256 acc = _mm256_add_ps(s0, s1);
  for (; i + 8 <= n; i += 8) {
    __m256 x = _mm256_loadu_ps(a + i);
    acc = _mm256_fmadd_ps(x, x, acc);
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, acc);
  float sum = 0.f;
  for (float v : tmp) sum += v;
  for (; i < n; ++i) sum += a[i] * a[i];
  return sum;
}

COSDIST_TARGET_AVX2
bool HasNonFiniteAvx2(const float* a, size_t n) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(
      _mm256_set1_epi32(0x7fffffff));
  const __m256 flt_max = _mm256_set1_ps(FLT_MAX);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 x = _mm256_loadu_ps(a + i);
    __m256 self_eq = _mm256_cmp_ps(x, x, _CMP_EQ_OQ);       // false on NaN
    __m256 abs_x = _mm256_and_ps(abs_mask, x);
    __m256 bounded = _mm256_cmp_ps(abs_x, flt_max, _CMP_LE_OQ);
    __m256 finite = _mm256_and_ps(self_eq, bounded);
    if (_mm256_movemask_ps(finite) != 0xff) return true;
  }
  for (; i < n; ++i) {
    if (!std::isfinite(a[i])) return true;
  }
  return false;
}
#endif  // COSDIST_X64

using DotFn = float (*)(const float*, const float*, size_t) noexcept;
using NormFn = float (*)(const float*, size_t) noexcept;
using FiniteFn = bool (*)(const float*, size_t) noexcept;

struct Dispatch {
  DotFn dot;
  NormFn norm;
  FiniteFn finite;
};

Dispatch Resolve() noexcept {
#ifdef COSDIST_X64
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    return {&DotAvx2, &NormSquaredAvx2, &HasNonFiniteAvx2};
  }
#endif
  return {&DotScalar, &NormSquaredScalar, &HasNonFiniteScalar};
}

const Dispatch& Get() noexcept {
  static const Dispatch d = Resolve();
  return d;
}

}  // namespace

CpuFeatures DetectCpu() noexcept {
#ifdef COSDIST_X64
  return {__builtin_cpu_supports("avx2") != 0,
          __builtin_cpu_supports("fma") != 0};
#else
  return {false, false};
#endif
}

float Dot(const float* a, const float* b, size_t n) noexcept {
  return Get().dot(a, b, n);
}

float NormSquared(const float* a, size_t n) noexcept {
  return Get().norm(a, n);
}

bool HasNonFinite(const float* a, size_t n) noexcept {
  return Get().finite(a, n);
}

}  // namespace cosdist::kernels
