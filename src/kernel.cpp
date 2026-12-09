#include "linear_post.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#include <immintrin.h>
#endif

namespace linearpost {
namespace {

template <class T>
inline T lp_exp(T value) {
    return std::exp(value);
}

template <>
inline float lp_exp<float>(float value) {
    return ::expf(value);
}

template <class T>
inline T lp_erf(T value) {
    return std::erf(value);
}

template <>
inline float lp_erf<float>(float value) {
    return ::erff(value);
}

template <class T>
inline T lp_tanh(T value) {
    return std::tanh(value);
}

template <>
inline float lp_tanh<float>(float value) {
    return ::tanhf(value);
}

// Per-element activation. All formulas are evaluated in the caller's dtype
// (float for DTYPE_F32, double for DTYPE_F64) with separate IEEE roundings
// (the build uses -ffp-contract=off). Extreme inputs stay well-defined:
// sigmoid uses the branch-stable form, GELU saturates its erf factor and the
// 0.5*z prefix is evaluated before the factor of two, so finite extremes
// never spuriously overflow.
template <int Activation, class T>
inline T activate(T z, T alpha) {
    if constexpr (Activation == ACT_IDENTITY) {
        return z;
    } else if constexpr (Activation == ACT_RELU) {
        // Match NumPy's maximum: NaN is propagated, not replaced by zero.
        if (std::isnan(z)) {
            return z;
        }
        return z >= T(0) ? z : T(0);
    } else if constexpr (Activation == ACT_LEAKY_RELU) {
        return z >= T(0) ? z : alpha * z;
    } else if constexpr (Activation == ACT_SIGMOID) {
        if (z >= T(0)) {
            return T(1) / (T(1) + lp_exp(-z));
        }
        const T e = lp_exp(z);
        return e / (T(1) + e);
    } else if constexpr (Activation == ACT_TANH) {
        return lp_tanh(z);
    } else if constexpr (Activation == ACT_GELU) {
        // Infinite inputs must stay well-defined: GELU(+inf) = +inf and the
        // negative tail tends to zero. Without this guard,
        // (0.5*z) * (1 + erf(z/sqrt2)) evaluates to -inf * 0 = NaN at -inf.
        if (std::isinf(z)) {
            return z > T(0) ? z : T(0);
        }
        constexpr T kInvSqrt2 = T(0.70710678118654752440084436210484903928483593768847L);
        return (T(0.5) * z) * (T(1) + lp_erf(z * kInvSqrt2));
    }
    return z;
}

template <int Activation, class T>
void run_scalar_rows(const T* x, const T* bias, T* y, int64_t n, int64_t k,
                     int64_t ldx, int64_t ldy, T alpha) {
#ifdef _OPENMP
    // Rows are independent: each thread owns disjoint output rows and reads
    // the shared read-only bias. Small calls stay serial to avoid team
    // wake-up overhead; the threshold is in elements.
#pragma omp parallel for schedule(static) if (n >= 4 && n * k >= 4'000'000)
#endif
    for (int64_t row = 0; row < n; ++row) {
        const T* xr = x + static_cast<size_t>(row) * static_cast<size_t>(ldx);
        T* yr = y + static_cast<size_t>(row) * static_cast<size_t>(ldy);
        for (int64_t j = 0; j < k; ++j) {
            const T z = xr[j] + bias[j];
            yr[j] = activate<Activation>(z, alpha);
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
// AVX2 + FMA-free fused path for the three simple activations. The function
// is compiled with explicit target attributes so the baseline library stays
// runnable on non-AVX2 machines; callers dispatch via __builtin_cpu_supports.
__attribute__((target("avx2")))
void run_f32_avx2_rows(const float* x, const float* bias, float* y,
                       int64_t n, int64_t k, int64_t ldx, int64_t ldy,
                       float alpha, int activation) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 alpha_vec = _mm256_set1_ps(alpha);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 4 && n * k >= 4'000'000)
#endif
    for (int64_t row = 0; row < n; ++row) {
        const float* xr = x + static_cast<size_t>(row) * static_cast<size_t>(ldx);
        float* yr = y + static_cast<size_t>(row) * static_cast<size_t>(ldy);

        int64_t j = 0;
        // Only complete 8-lane blocks are vectorized. The remainder is handled
        // by the scalar loop below, so no load/store ever touches lanes >= k.
        for (; j + 8 <= k; j += 8) {
            const __m256 xv = _mm256_loadu_ps(xr + j);
            const __m256 bv = _mm256_loadu_ps(bias + j);
            const __m256 z = _mm256_add_ps(xv, bv);
            __m256 out;
            if (activation == ACT_IDENTITY) {
                out = z;
            } else if (activation == ACT_RELU) {
                const __m256 ge = _mm256_cmp_ps(z, zero, _CMP_GE_OQ);
                out = _mm256_blendv_ps(zero, z, ge);
                // Propagate NaN lanes exactly like the scalar/NumPy semantics.
                const __m256 nan_mask = _mm256_cmp_ps(z, z, _CMP_NEQ_UQ);
                out = _mm256_blendv_ps(out, z, nan_mask);
            } else {  // ACT_LEAKY_RELU
                const __m256 ge = _mm256_cmp_ps(z, zero, _CMP_GE_OQ);
                const __m256 neg = _mm256_mul_ps(z, alpha_vec);
                out = _mm256_blendv_ps(neg, z, ge);
            }
            _mm256_storeu_ps(yr + j, out);
        }

        for (; j < k; ++j) {
            const float z = xr[j] + bias[j];
            if (activation == ACT_RELU) {
                yr[j] = activate<ACT_RELU>(z, alpha);
            } else if (activation == ACT_LEAKY_RELU) {
                yr[j] = activate<ACT_LEAKY_RELU>(z, alpha);
            } else {
                yr[j] = z;
            }
        }
    }
}
#endif  // __GNUC__ || __clang__

}  // namespace

uint64_t scratch_bytes() {
    return 0;
}

const char* status_message(int code) {
    switch (code) {
        case LP_OK: return "ok";
        case LP_ERR_NULL: return "linearpost: null pointer passed to apply";
        case LP_ERR_SHAPE: return "linearpost: invalid or negative dimensions";
        case LP_ERR_DTYPE: return "linearpost: unsupported dtype (expected 0=f32 or 1=f64)";
        case LP_ERR_ACTIVATION: return "linearpost: unknown activation id";
        case LP_ERR_STRIDE: return "linearpost: row stride is smaller than width";
        default: return "linearpost: unknown status code";
    }
}

const char* version() {
    return "1.0.0";
}

int apply(const void* x_ptr, int64_t n, int64_t k, const void* bias_ptr,
          void* y_ptr, int dtype, int activation, double alpha,
          int64_t ldx, int64_t ldy) {
    if (n < 0 || k < 0 || ldx < 0 || ldy < 0) {
        return LP_ERR_SHAPE;
    }
    // Empty tensors are legal: nothing to read or write, deterministic no-op.
    if (n == 0 || k == 0) {
        return LP_OK;
    }
    if (x_ptr == nullptr || bias_ptr == nullptr || y_ptr == nullptr) {
        return LP_ERR_NULL;
    }
    if (dtype != DTYPE_F32 && dtype != DTYPE_F64) {
        return LP_ERR_DTYPE;
    }
    if (activation < 0 || activation >= ACT_COUNT) {
        return LP_ERR_ACTIVATION;
    }
    if (ldx < k || ldy < k) {
        return LP_ERR_STRIDE;
    }
    const uint64_t max_stride = static_cast<uint64_t>(
        ldx > ldy ? ldx : ldy);
    if (static_cast<uint64_t>(n) > UINT64_MAX / max_stride) {
        return LP_ERR_SHAPE;
    }

    if (dtype == DTYPE_F32) {
        const float alpha_f = static_cast<float>(alpha);
#if defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        const bool has_avx2 = __builtin_cpu_supports("avx2");
        if (has_avx2 && (activation == ACT_IDENTITY ||
                         activation == ACT_RELU ||
                         activation == ACT_LEAKY_RELU)) {
            run_f32_avx2_rows(static_cast<const float*>(x_ptr),
                              static_cast<const float*>(bias_ptr),
                              static_cast<float*>(y_ptr),
                              n, k, ldx, ldy, alpha_f, activation);
            return LP_OK;
        }
#endif
        const float a = alpha_f;
        const float* x = static_cast<const float*>(x_ptr);
        const float* bias = static_cast<const float*>(bias_ptr);
        float* y = static_cast<float*>(y_ptr);
        switch (activation) {
            case ACT_IDENTITY:
                run_scalar_rows<ACT_IDENTITY>(x, bias, y, n, k, ldx, ldy, a);
                break;
            case ACT_RELU:
                run_scalar_rows<ACT_RELU>(x, bias, y, n, k, ldx, ldy, a);
                break;
            case ACT_LEAKY_RELU:
                run_scalar_rows<ACT_LEAKY_RELU>(x, bias, y, n, k, ldx, ldy, a);
                break;
            case ACT_SIGMOID:
                run_scalar_rows<ACT_SIGMOID>(x, bias, y, n, k, ldx, ldy, a);
                break;
            case ACT_TANH:
                run_scalar_rows<ACT_TANH>(x, bias, y, n, k, ldx, ldy, a);
                break;
            case ACT_GELU:
                run_scalar_rows<ACT_GELU>(x, bias, y, n, k, ldx, ldy, a);
                break;
            default:
                return LP_ERR_ACTIVATION;
        }
        return LP_OK;
    }

    const double a = alpha;
    const double* x = static_cast<const double*>(x_ptr);
    const double* bias = static_cast<const double*>(bias_ptr);
    double* y = static_cast<double*>(y_ptr);
    switch (activation) {
        case ACT_IDENTITY:
            run_scalar_rows<ACT_IDENTITY>(x, bias, y, n, k, ldx, ldy, a);
            break;
        case ACT_RELU:
            run_scalar_rows<ACT_RELU>(x, bias, y, n, k, ldx, ldy, a);
            break;
        case ACT_LEAKY_RELU:
            run_scalar_rows<ACT_LEAKY_RELU>(x, bias, y, n, k, ldx, ldy, a);
            break;
        case ACT_SIGMOID:
            run_scalar_rows<ACT_SIGMOID>(x, bias, y, n, k, ldx, ldy, a);
            break;
        case ACT_TANH:
            run_scalar_rows<ACT_TANH>(x, bias, y, n, k, ldx, ldy, a);
            break;
        case ACT_GELU:
            run_scalar_rows<ACT_GELU>(x, bias, y, n, k, ldx, ldy, a);
            break;
        default:
            return LP_ERR_ACTIVATION;
    }
    return LP_OK;
}

}  // namespace linearpost

extern "C" {

int linearpost_apply(const void* x, int64_t n, int64_t k,
                     const void* bias, void* y,
                     int dtype, int activation, double alpha,
                     int64_t ldx, int64_t ldy) {
    return linearpost::apply(x, n, k, bias, y, dtype, activation, alpha,
                             ldx, ldy);
}

uint64_t linearpost_scratch_bytes() {
    return linearpost::scratch_bytes();
}

const char* linearpost_status_message(int code) {
    return linearpost::status_message(code);
}

const char* linearpost_version() {
    return linearpost::version();
}

}  // extern "C"
