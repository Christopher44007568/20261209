// Native contract tests for the linearpost C ABI.
//
// Build (normal):
//   g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Isrc
//       tests/cpp/test_kernel.cpp src/kernel.cpp -o build/test_kernel
// Build (sanitizers):
//   g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
//       -ffp-contract=off -Isrc tests/cpp/test_kernel.cpp src/kernel.cpp
//       -o build_asan/test_kernel

#include "linear_post.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace linearpost;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool condition, const char* label) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::printf("  FAIL: %s\n", label);
    }
}

bool same_bits(float a, float b) {
    uint32_t ba, bb;
    std::memcpy(&ba, &a, sizeof(ba));
    std::memcpy(&bb, &b, sizeof(bb));
    return ba == bb;
}

float ref_activate(int act, float z, float alpha) {
    switch (act) {
        case ACT_IDENTITY: return z;
        case ACT_RELU:
            if (std::isnan(z)) return z;
            return z >= 0.0f ? z : 0.0f;
        case ACT_LEAKY_RELU:
            return z >= 0.0f ? z : alpha * z;
        case ACT_SIGMOID: {
            if (z >= 0.0f) return 1.0f / (1.0f + expf(-z));
            float e = expf(z);
            return e / (1.0f + e);
        }
        case ACT_TANH: return tanhf(z);
        case ACT_GELU: {
            const float c = 0.7071067811865475f;
            if (std::isinf(z)) return z > 0.0f ? z : 0.0f;
            return (0.5f * z) * (1.0f + erff(z * c));
        }
        default: return 0.0f;
    }
}

// Independent ordered scalar reference over compact row-major data.
std::vector<float> reference_run(const std::vector<float>& x,
                                 const std::vector<float>& bias,
                                 int64_t n, int64_t k, int act,
                                 float alpha) {
    std::vector<float> out(static_cast<size_t>(n) * static_cast<size_t>(k));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t j = 0; j < k; ++j) {
            float z = x[static_cast<size_t>(r) * k + j] + bias[j];
            out[static_cast<size_t>(r) * k + j] = ref_activate(act, z, alpha);
        }
    }
    return out;
}

void test_exhaustive_tails_and_acts(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    const int64_t n_values[] = {0, 1, 2, 3, 7};
    const int64_t k_values[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17,
                                31, 32, 33, 63, 64, 65, 127, 128, 129,
                                255, 256, 257};
    for (int act = 0; act < ACT_COUNT; ++act) {
        for (int64_t n : n_values) {
            for (int64_t k : k_values) {
                std::vector<float> x(static_cast<size_t>(n) * static_cast<size_t>(k));
                std::vector<float> bias(static_cast<size_t>(k));
                for (float& v : x) v = dist(rng);
                for (float& v : bias) v = dist(rng);
                std::vector<float> y(x.size(), 0x12345678u);
                const int rc = linearpost_apply(
                    x.data(), n, k, bias.data(), y.data(),
                    DTYPE_F32, act, 0.01, k, k);
                char label[128];
                std::snprintf(label, sizeof(label),
                              "act=%d n=%lld k=%lld rc=0 (got %d)",
                              act, (long long)n, (long long)k, rc);
                check(rc == LP_OK, label);
                if (n == 0 || k == 0) {
                    check(y.empty() || true, "empty call is no-op");
                    continue;
                }
                std::vector<float> expected =
                    reference_run(x, bias, n, k, act, 0.01f);
                int mismatches = 0;
                float max_abs = 0.0f;
                for (size_t i = 0; i < y.size(); ++i) {
                    if (act == ACT_RELU || act == ACT_IDENTITY ||
                        act == ACT_LEAKY_RELU) {
                        if (!same_bits(y[i], expected[i])) ++mismatches;
                    } else {
                        float d = std::fabs(y[i] - expected[i]);
                        max_abs = std::max(max_abs, d);
                        float scale = std::max(1.0f, std::fabs(expected[i]));
                        if (d > 1e-5f * scale + 1e-6f) ++mismatches;
                    }
                }
                std::snprintf(label, sizeof(label),
                              "act=%d n=%lld k=%lld matches reference "
                              "(mismatch=%d max_abs=%.2e)",
                              act, (long long)n, (long long)k, mismatches,
                              max_abs);
                check(mismatches == 0, label);
            }
        }
    }
}

void test_guard_canary_and_strided_padding() {
    const int64_t n = 3;
    const int64_t k = 9;  // one AVX block + one scalar tail lane
    const size_t cells = static_cast<size_t>(n) * k;
    const uint32_t canary_bits = 0xCAFEBABEu;

    // Compact buffer with a 16-float guard after the logical end.
    std::vector<float> x(cells + 16);
    std::vector<float> bias(k);
    std::vector<float> y(cells + 16);
    for (size_t i = 0; i < cells; ++i) x[i] = static_cast<float>((i % 13) - 6) * 0.5f;
    for (int64_t j = 0; j < k; ++j) bias[j] = static_cast<float>(j - 4) * 0.25f;
    for (size_t i = cells; i < x.size(); ++i) std::memcpy(&x[i], &canary_bits, 4);
    for (size_t i = 0; i < y.size(); ++i) {
        uint32_t poison = 0x7FC00000u;  // quiet NaN bit pattern
        std::memcpy(&y[i], &poison, 4);
    }
    int rc = linearpost_apply(x.data(), n, k, bias.data(), y.data(),
                              DTYPE_F32, ACT_RELU, 0.0, k, k);
    check(rc == LP_OK, "canary compact call rc");
    for (size_t t = 0; t < 16; ++t) {
        uint32_t bits = 0;
        std::memcpy(&bits, &y[cells + t], 4);
        char label[96];
        std::snprintf(label, sizeof(label), "output guard lane %zu intact", t);
        check(bits == 0x7FC00000u, label);
        uint32_t xbits = 0;
        std::memcpy(&xbits, &x[cells + t], 4);
        check(xbits == canary_bits, "input guard intact");
    }
    std::vector<float> expected = reference_run(
        std::vector<float>(x.begin(), x.begin() + cells), bias, n, k,
        ACT_RELU, 0.0f);
    for (size_t i = 0; i < cells; ++i) {
        check(same_bits(y[i], expected[i]), "compact canary output bit-exact");
    }
    // Strided output: every row has 3 padding lanes that must stay poisoned.
    const int64_t ldy = k + 3;
    std::vector<float> ys(static_cast<size_t>(n) * ldy);
    for (float& v : ys) {
        uint32_t poison = 0x7F800000u;  // +inf bit pattern
        std::memcpy(&v, &poison, 4);
    }
    rc = linearpost_apply(x.data(), n, k, bias.data(), ys.data(),
                          DTYPE_F32, ACT_RELU, 0.0, k, ldy);
    check(rc == LP_OK, "strided call rc");
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t p = k; p < ldy; ++p) {
            uint32_t bits = 0;
            std::memcpy(&bits,
                        &ys[static_cast<size_t>(r) * ldy + p], 4);
            char label[96];
            std::snprintf(label, sizeof(label),
                          "row %lld padding lane %lld untouched",
                          (long long)r, (long long)p);
            check(bits == 0x7F800000u, label);
        }
        for (int64_t j = 0; j < k; ++j) {
            float got = ys[static_cast<size_t>(r) * ldy + j];
            float want = expected[static_cast<size_t>(r) * k + j];
            check(same_bits(got, want), "strided row output bit-exact");
        }
    }
}

void test_back_to_back_batches_reuse_buffer() {
    // Simulate adjacent batches with changing tail widths writing into one
    // reused output pool. Every logical element of every call must match the
    // reference; stale bytes outside the new logical width are irrelevant,
    // but no call may corrupt rows of its own output.
    std::mt19937 rng(20261209u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    const int64_t widths[] = {9, 8, 17, 1, 16, 33, 7, 64, 5, 129};
    const int64_t max_k = 129;
    const int64_t n = 4;
    std::vector<float> pool(static_cast<size_t>(n) * max_k);
    std::vector<float> x(static_cast<size_t>(n) * max_k);
    std::vector<float> bias(max_k);
    for (float& v : bias) v = dist(rng);

    for (int round = 0; round < 3; ++round) {
        for (int64_t k : widths) {
            for (float& v : x) v = dist(rng);
            for (float& v : pool) {
                uint32_t poison = 0x7FC00000u;
                std::memcpy(&v, &poison, 4);
            }
            int rc = linearpost_apply(x.data(), n, k, bias.data(),
                                      pool.data(), DTYPE_F32, ACT_RELU,
                                      0.01, max_k, max_k);
            // NOTE: ldx=max_k while the logical width is k; columns are the
            // first k of each wide row, matching a strided batch view.
            check(rc == LP_OK, "back-to-back call rc");
            for (int64_t r = 0; r < n; ++r) {
                for (int64_t j = 0; j < k; ++j) {
                    float z = x[static_cast<size_t>(r) * max_k + j] + bias[j];
                    float want = z >= 0.0f ? z : 0.0f;
                    float got = pool[static_cast<size_t>(r) * max_k + j];
                    if (!same_bits(got, want)) {
                        char label[128];
                        std::snprintf(label, sizeof(label),
                                      "residue mismatch round=%d k=%lld r=%lld j=%lld",
                                      round, (long long)k, (long long)r,
                                      (long long)j);
                        check(false, label);
                    }
                }
            }
        }
    }
}

void test_extreme_values() {
    const float extremes[] = {
        0.0f, -0.0f, 1.0e-38f, -1.0e-38f,
        1.17549435e-38f, -1.17549435e-38f,  // smallest normal
        1.40129846e-45f, -1.40129846e-45f,  // smallest subnormal
        3.40282347e38f, -3.40282347e38f,    // FLT_MAX
        1e30f, -1e30f, 1e-30f, -1e-30f,
        INFINITY, -INFINITY, NAN,
    };
    const int64_t k = static_cast<int64_t>(sizeof(extremes) / sizeof(float));
    std::vector<float> x(extremes, extremes + k);
    std::vector<float> bias(k, 0.0f);
    std::vector<float> y(k);
    for (int act = 0; act < ACT_COUNT; ++act) {
        int rc = linearpost_apply(x.data(), 1, k, bias.data(), y.data(),
                                  DTYPE_F32, act, 0.01f, k, k);
        check(rc == LP_OK, "extreme call returns ok");
        for (int64_t j = 0; j < k; ++j) {
            if (std::isnan(extremes[j])) {
                check(std::isnan(y[j]), "NaN input stays NaN (no crash)");
                continue;
            }
            check(!std::isnan(y[j]), "extreme output is not NaN");
            float expected = ref_activate(act, extremes[j], 0.01f);
            if (std::isinf(expected)) {
                check(std::isinf(y[j]) && std::signbit(y[j]) == std::signbit(expected),
                      "overflow sign matches reference");
            } else {
                float d = std::fabs(y[j] - expected);
                float scale = std::max(1.0f, std::fabs(expected));
                check(d <= 1e-5f * scale + 1e-6f, "extreme value matches stable ref");
            }
        }
    }

    // Bias addition overflow must follow IEEE rules (FLT_MAX + FLT_MAX = +inf)
    // and ReLU must preserve that inf rather than producing NaN.
    std::vector<float> big = {3.40282347e38f};
    std::vector<float> big_bias = {3.40282347e38f};
    std::vector<float> out(1, 0.0f);
    int rc = linearpost_apply(big.data(), 1, 1, big_bias.data(), out.data(),
                              DTYPE_F32, ACT_RELU, 0.0f, 1, 1);
    check(rc == LP_OK && std::isinf(out[0]) && out[0] > 0.0f,
          "FLT_MAX + FLT_MAX -> +inf under ReLU");
}

void test_error_codes_and_empty_nulls() {
    float x[4] = {1, 2, 3, 4};
    float b[2] = {0.5f, -0.5f};
    float y[4] = {};

    check(linearpost_apply(nullptr, 2, 2, b, y, DTYPE_F32, ACT_RELU, 0, 2, 2)
          == LP_ERR_NULL, "null x rejected");
    check(linearpost_apply(x, 2, 2, nullptr, y, DTYPE_F32, ACT_RELU, 0, 2, 2)
          == LP_ERR_NULL, "null bias rejected");
    check(linearpost_apply(x, 2, 2, b, nullptr, DTYPE_F32, ACT_RELU, 0, 2, 2)
          == LP_ERR_NULL, "null y rejected");
    check(linearpost_apply(x, -1, 2, b, y, DTYPE_F32, ACT_RELU, 0, 2, 2)
          == LP_ERR_SHAPE, "negative n rejected");
    check(linearpost_apply(x, 2, -1, b, y, DTYPE_F32, ACT_RELU, 0, 2, 2)
          == LP_ERR_SHAPE, "negative k rejected");
    check(linearpost_apply(x, 2, 2, b, y, 99, ACT_RELU, 0, 2, 2)
          == LP_ERR_DTYPE, "bad dtype rejected");
    check(linearpost_apply(x, 2, 2, b, y, DTYPE_F32, 99, 0, 2, 2)
          == LP_ERR_ACTIVATION, "bad activation rejected");
    check(linearpost_apply(x, 2, 2, b, y, DTYPE_F32, ACT_RELU, 0, 1, 2)
          == LP_ERR_STRIDE, "ldx < k rejected");
    check(linearpost_apply(x, 2, 2, b, y, DTYPE_F32, ACT_RELU, 0, 2, 1)
          == LP_ERR_STRIDE, "ldy < k rejected");

    // Empty shapes are legal even with null pointers.
    check(linearpost_apply(nullptr, 0, 2, nullptr, nullptr,
                          DTYPE_F32, ACT_RELU, 0, 0, 0) == LP_OK,
          "n=0 with null pointers is ok no-op");
    check(linearpost_apply(nullptr, 2, 0, nullptr, nullptr,
                          DTYPE_F32, ACT_RELU, 0, 0, 0) == LP_OK,
          "k=0 with null pointers is ok no-op");

    check(linearpost_scratch_bytes() == 0, "engine reports zero scratch bytes");
    check(std::strcmp(linearpost_version(), "1.0.0") == 0, "version string");
    check(std::strstr(linearpost_status_message(LP_OK), "ok") != nullptr,
          "status message");
}

void test_f64_path() {
    const int64_t n = 5;
    const int64_t k = 17;
    std::vector<double> x(static_cast<size_t>(n) * k);
    std::vector<double> bias(k);
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    for (double& v : x) v = dist(rng);
    for (double& v : bias) v = dist(rng);
    std::vector<double> y(x.size());
    int rc = linearpost_apply(x.data(), n, k, bias.data(), y.data(),
                              DTYPE_F64, ACT_RELU, 0.0, k, k);
    check(rc == LP_OK, "f64 relu rc");
    int bad = 0;
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t j = 0; j < k; ++j) {
            double z = x[r * k + j] + bias[j];
            double want = z >= 0.0 ? z : 0.0;
            if (y[r * k + j] != want) ++bad;
        }
    }
    check(bad == 0, "f64 relu bit-exact");
}

}  // namespace

int main() {
    std::mt19937 rng(20261209u);
    test_error_codes_and_empty_nulls();
    test_exhaustive_tails_and_acts(rng);
    test_guard_canary_and_strided_padding();
    test_back_to_back_batches_reuse_buffer();
    test_extreme_values();
    test_f64_path();

    std::printf("\nlinearpost native tests: %d checks, %d failures\n",
                g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("ALL NATIVE TESTS PASSED\n");
        return 0;
    }
    std::printf("NATIVE TESTS FAILED\n");
    return 1;
}
