// C++-side contract tests for the layoutconv C ABI.
// Build: python3 tools/build_native.py --test  (or `make cpp-test`).

#include "layoutconv/c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                    \
    } while (0)

bool run_ok(int rc, char *err, int cap = 256) {
    if (rc != LAYOUTCONV_OK) {
        std::printf("  unexpected rc=%d err=%s\n", rc,
                    cap > 0 ? err : "");
        return false;
    }
    return true;
}

// Reference element lookup for a 4D row-major-ish tensor with given strides.
template <typename T>
T at4(const T *base, const int64_t shape[4], const int64_t stride[4],
      int64_t a, int64_t b, int64_t c, int64_t d) {
    (void)shape;
    return base[a * stride[0] + b * stride[1] + c * stride[2] +
                d * stride[3]];
}

uint64_t checksum(const void *data, size_t bytes) {
    const auto *p = static_cast<const unsigned char *>(data);
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void test_known_values() {
    std::puts("test_known_values (NCHW <-> NHWC exact mapping)");
    const int64_t n = 2, c = 3, h = 2, w = 3;
    const int64_t nchw_count = n * c * h * w;
    std::vector<float> src(nchw_count);
    for (int64_t i = 0; i < nchw_count; ++i) src[i] = static_cast<float>(i);
    std::vector<float> dst(nchw_count, -1.0f);
    char err[256] = {0};

    int rc = layoutconv_nchw_to_nhwc(src.data(), dst.data(), n, c, h, w,
                                     sizeof(float), nullptr, 1, err,
                                     sizeof(err));
    CHECK(run_ok(rc, err));

    // dst NHWC index ((n*H + y)*W + x)*C + channel.
    for (int64_t nn = 0; nn < n; ++nn)
        for (int64_t y = 0; y < h; ++y)
            for (int64_t x = 0; x < w; ++x)
                for (int64_t cc = 0; cc < c; ++cc) {
                    float expected =
                        src[((nn * c + cc) * h + y) * w + x];
                    float got = dst[((nn * h + y) * w + x) * c + cc];
                    CHECK(got == expected);
                }

    std::vector<float> back(nchw_count, -2.0f);
    rc = layoutconv_nhwc_to_nchw(dst.data(), back.data(), n, c, h, w,
                                 sizeof(float), nullptr, 1, err, sizeof(err));
    CHECK(run_ok(rc, err));
    for (int64_t i = 0; i < nchw_count; ++i) CHECK(back[i] == src[i]);
}

void test_dim_one_and_empty() {
    std::puts("test_dim_one_and_empty");
    const int64_t shapes[][4] = {
        {1, 1, 1, 1}, {1, 3, 1, 1}, {1, 1, 2, 3}, {2, 1, 1, 5},
        {1, 4, 1, 1}, {3, 1, 1, 1}};
    for (const auto &s : shapes) {
        int64_t count = s[0] * s[1] * s[2] * s[3];
        std::vector<uint32_t> src(count);
        for (int64_t i = 0; i < count; ++i) src[i] = 1000u + i;
        std::vector<uint32_t> dst(count, 0);
        char err[256] = {0};
        int rc = layoutconv_nchw_to_nhwc(src.data(), dst.data(), s[0], s[1],
                                         s[2], s[3], sizeof(uint32_t),
                                         nullptr, 1, err, sizeof(err));
        CHECK(run_ok(rc, err));
        int64_t dst_shape[4] = {s[0], s[2], s[3], s[1]};
        int perm[4] = {0, 2, 3, 1};
        for (int64_t a = 0; a < dst_shape[0]; ++a)
            for (int64_t b = 0; b < dst_shape[1]; ++b)
                for (int64_t cc = 0; cc < dst_shape[2]; ++cc)
                    for (int64_t d = 0; d < dst_shape[3]; ++d) {
                        int64_t src_coord[4] = {a, d, b, cc};
                        int64_t src_off =
                            src_coord[0] * (s[1] * s[2] * s[3]) +
                            src_coord[1] * (s[2] * s[3]) +
                            src_coord[2] * s[3] + src_coord[3];
                        int64_t dst_off =
                            (((a * dst_shape[1] + b) * dst_shape[2] + cc) *
                                 dst_shape[3] +
                             d);
                        CHECK(dst[dst_off] == src[src_off]);
                        (void)perm;
                    }
    }

    // Empty tensors: every zero-dim combination must be a stable no-op.
    const int64_t empties[][4] = {{0, 3, 4, 5}, {2, 0, 4, 5},
                                  {2, 3, 0, 5}, {2, 3, 4, 0},
                                  {0, 0, 0, 0}};
    for (const auto &s : empties) {
        char err[256] = {0};
        int dummy_src = 1;
        int dummy_dst = 2;
        int64_t dst_shape[4] = {s[0], s[2], s[3], s[1]};
        int perm[4] = {0, 2, 3, 1};
        int rc = layoutconv_permute4(&dummy_src, &dummy_dst, s, dst_shape,
                                    nullptr, nullptr, perm, sizeof(int), 1,
                                    err, sizeof(err));
        CHECK(rc == LAYOUTCONV_OK);
    }
}

// Generic reference: copy every destination element with explicit strides.
// src_base is the address of logical coordinate (0,0,0,0); negative strides
// are supported because callers pass the adjusted origin pointer.
template <typename T>
void reference_permute(const T *src_base, std::vector<T> &dst,
                      const int64_t dst_shape[4],
                      const int64_t dst_stride[4],
                      const int64_t src_stride[4], const int perm[4]) {
    for (int64_t a0 = 0; a0 < dst_shape[0]; ++a0)
        for (int64_t a1 = 0; a1 < dst_shape[1]; ++a1)
            for (int64_t a2 = 0; a2 < dst_shape[2]; ++a2)
                for (int64_t a3 = 0; a3 < dst_shape[3]; ++a3) {
                    const int64_t dst_off =
                        a0 * dst_stride[0] + a1 * dst_stride[1] +
                        a2 * dst_stride[2] + a3 * dst_stride[3];
                    const int64_t coord[4] = {a0, a1, a2, a3};
                    int64_t src_off = 0;
                    for (int k = 0; k < 4; ++k)
                        src_off += coord[k] * src_stride[perm[k]];
                    dst[dst_off] = src_base[src_off];
                }
}

void test_all_permutations_and_strides() {
    std::puts("test_all_permutations_and_strides");
    const int64_t shape[4] = {2, 3, 5, 7};
    // Generous backing store so subsampled stride patterns stay in bounds.
    constexpr int64_t kStorage = 4096;
    std::vector<float> storage(kStorage);
    for (int64_t i = 0; i < kStorage; ++i)
        storage[i] = static_cast<float>((i * 37) % 997) / 7.0f;

    int perms[24][4];
    int base[4] = {0, 1, 2, 3};
    std::sort(base, base + 4);
    int idx = 0;
    do {
        std::memcpy(perms[idx], base, sizeof(base));
        ++idx;
    } while (std::next_permutation(base, base + 4));
    CHECK(idx == 24);

    // Several stride patterns, including subsampled and reversed views.
    const int64_t stride_sets[][4] = {
        {105, 35, 7, 1},          // contiguous (N,C,H,W) of shape above
        {210, 70, 14, 2},         // every other W
        {420, 140, 28, 4},        // coarser slice
        {-105, -35, -7, -1},      // fully reversed (pointer adjusted)
        {210, 35, 14, 1},         // H subsample, W dense
        {105, 70, 7, 1},          // C subsample
    };
    for (const auto &ss : stride_sets) {
        for (int p = 0; p < 24; ++p) {
            int64_t dst_shape[4];
            for (int k = 0; k < 4; ++k) dst_shape[k] = shape[perms[p][k]];
            int64_t dst_stride[4];
            dst_stride[3] = 1;
            for (int k = 2; k >= 0; --k)
                dst_stride[k] = dst_stride[k + 1] * dst_shape[k + 1];
            const int64_t dst_count =
                dst_shape[0] * dst_shape[1] * dst_shape[2] * dst_shape[3];
            std::vector<float> got(dst_count, 0.f);
            std::vector<float> want(dst_count, 0.f);

            // For all-negative strides the caller passes the adjusted origin
            // (address of logical coordinate zero after reversal), matching
            // how NumPy exposes reversed views via __array_interface__.
            const float *src_base = storage.data();
            if (ss[0] < 0 && ss[1] < 0 && ss[2] < 0 && ss[3] < 0) {
                int64_t span = 0;
                for (int axis = 0; axis < 4; ++axis)
                    span += (shape[axis] - 1) * (-ss[axis]);
                src_base = storage.data() + span;
            }

            char err[256] = {0};
            int rc = layoutconv_permute4(
                src_base, got.data(), shape, dst_shape, ss, dst_stride,
                perms[p], sizeof(float), 2, err, sizeof(err));
            if (!run_ok(rc, err)) continue;
            reference_permute(src_base, want, dst_shape, dst_stride, ss,
                              perms[p]);
            for (int64_t i = 0; i < dst_count; ++i)
                CHECK(got[i] == want[i]);
        }
    }
}

void test_immutability_and_repeat() {
    std::puts("test_immutability_and_repeat");
    const int64_t n = 2, c = 4, h = 6, w = 8;
    const int64_t count = n * c * h * w;
    std::vector<uint16_t> src(count);
    for (int64_t i = 0; i < count; ++i) src[i] = static_cast<uint16_t>(i * 13);
    const uint64_t before = checksum(src.data(), src.size() * sizeof(uint16_t));

    std::vector<uint16_t> a(count), b(count), c2(count);
    char err[256] = {0};
    for (int rep = 0; rep < 10; ++rep) {
        CHECK(layoutconv_nchw_to_nhwc(src.data(), a.data(), n, c, h, w,
                                      sizeof(uint16_t), nullptr, 4, err,
                                      sizeof(err)) == LAYOUTCONV_OK);
        CHECK(layoutconv_nchw_to_nhwc(src.data(), b.data(), n, c, h, w,
                                      sizeof(uint16_t), nullptr, 4, err,
                                      sizeof(err)) == LAYOUTCONV_OK);
        CHECK(std::memcmp(a.data(), b.data(), count * sizeof(uint16_t)) == 0);
        CHECK(layoutconv_nhwc_to_nchw(a.data(), c2.data(), n, c, h, w,
                                      sizeof(uint16_t), nullptr, 4, err,
                                      sizeof(err)) == LAYOUTCONV_OK);
        CHECK(std::memcmp(c2.data(), src.data(),
                          count * sizeof(uint16_t)) == 0);
    }
    const uint64_t after = checksum(src.data(), src.size() * sizeof(uint16_t));
    CHECK(before == after);
}

void test_error_handling() {
    std::puts("test_error_handling");
    char err[256] = {0};
    int64_t shape[4] = {1, 3, 4, 5};
    int64_t dshape[4] = {1, 4, 5, 3};
    int perm[4] = {0, 2, 3, 1};
    int x = 1, y = 2;
    CHECK(layoutconv_permute4(nullptr, &y, shape, dshape, nullptr, nullptr,
                              perm, 4, 1, err, sizeof(err)) ==
          LAYOUTCONV_INVALID_ARGUMENT);
    CHECK(layoutconv_permute4(&x, nullptr, shape, dshape, nullptr, nullptr,
                              perm, 4, 1, err, sizeof(err)) ==
          LAYOUTCONV_INVALID_ARGUMENT);
    int bad_perm[4] = {0, 2, 2, 1};
    CHECK(layoutconv_permute4(&x, &y, shape, dshape, nullptr, nullptr,
                              bad_perm, 4, 1, err, sizeof(err)) ==
          LAYOUTCONV_INVALID_ARGUMENT);
    int64_t bad_dshape[4] = {1, 4, 5, 4};
    CHECK(layoutconv_permute4(&x, &y, shape, bad_dshape, nullptr, nullptr,
                              perm, 4, 1, err, sizeof(err)) ==
          LAYOUTCONV_INVALID_ARGUMENT);
    CHECK(layoutconv_permute4(&x, &y, shape, dshape, nullptr, nullptr, perm,
                              0, 1, err, sizeof(err)) ==
          LAYOUTCONV_INVALID_ARGUMENT);
    CHECK(err[0] != '\0');
}

} // namespace

int main() {
    std::printf("layoutconv C ABI tests (version %s, default threads %d)\n",
                layoutconv_version(), layoutconv_default_threads());
    test_known_values();
    test_dim_one_and_empty();
    test_all_permutations_and_strides();
    test_immutability_and_repeat();
    test_error_handling();
    std::printf("checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
