#pragma once

#include <cstddef>

namespace cosdist::kernels {

struct CpuFeatures {
  bool avx2;
  bool fma;
};

CpuFeatures DetectCpu() noexcept;

// Dot product of two equally sized float vectors.
float Dot(const float* a, const float* b, size_t n) noexcept;

// Sum of squared elements. Infinity/NaN propagates into the result so callers
// can detect non-finite input through std::isfinite on the sum.
float NormSquared(const float* a, size_t n) noexcept;

// True if any element of [a, a+n) is NaN or +/- infinity.
bool HasNonFinite(const float* a, size_t n) noexcept;

}  // namespace cosdist::kernels
