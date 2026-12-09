/*
 * layoutconv - C ABI for 4D tensor layout conversion (NCHW <-> NHWC).
 *
 * The library is implemented in C++17 but exposes a plain extern "C" ABI so
 * that Python (ctypes), C and other runtimes can call it without any build
 * dependency on pybind11 or NumPy.
 *
 * All strides are expressed in *elements* (not bytes). A NULL stride array
 * means the tensor is C-contiguous in the axis order of its shape array.
 *
 * The conversion is out-of-place: the source buffer is only ever read.
 */
#ifndef LAYOUTCONV_C_API_H
#define LAYOUTCONV_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LAYOUTCONV_VERSION_MAJOR 1
#define LAYOUTCONV_VERSION_MINOR 0
#define LAYOUTCONV_VERSION_PATCH 0

/* Semantic layout tags used by the convenience wrappers. */
typedef enum layoutconv_layout {
    LAYOUTCONV_NCHW = 0, /* axes: (N, C, H, W) */
    LAYOUTCONV_NHWC = 1  /* axes: (N, H, W, C) */
} layoutconv_layout_t;

typedef enum layoutconv_status {
    LAYOUTCONV_OK = 0,
    LAYOUTCONV_INVALID_ARGUMENT = 1,
    LAYOUTCONV_UNSUPPORTED_ITEMSIZE = 2,
    LAYOUTCONV_INTERNAL_ERROR = 3
} layoutconv_status_t;

/*
 * Generic 4-axis permutation copy.
 *
 * src_shape[k] / dst_shape[k] are the dimensions of axis k in the source
 * and destination physical axis order respectively.
 *
 * perm[k] selects which source axis feeds destination axis k, i.e. the
 * element at destination coordinate d is copied from the source coordinate
 * whose axis perm[k] equals d[k]. The two canonical conversions are:
 *
 *   NCHW -> NHWC : src_shape = (N,C,H,W), dst_shape = (N,H,W,C),
 *                  perm = {0, 2, 3, 1}
 *   NHWC -> NCHW : src_shape = (N,H,W,C), dst_shape = (N,C,H,W),
 *                  perm = {0, 3, 1, 2}
 *
 * Returns LAYOUTCONV_OK (0) on success. On failure a NUL-terminated message
 * is written to err/err_cap when both are non-NULL and err_cap > 0.
 *
 * num_threads == 0 lets the runtime choose; a positive value is a hint.
 * Tensors with zero total elements are a no-op success (empty tensors and
 * dimensions of length one are handled by the same coordinate logic).
 */
int layoutconv_permute4(const void *src, void *dst,
                       const int64_t *src_shape,
                       const int64_t *dst_shape,
                       const int64_t *src_strides,
                       const int64_t *dst_strides,
                       const int *perm,
                       int itemsize,
                       int num_threads,
                       char *err, int err_cap);

/*
 * Canonical NCHW -> NHWC convenience wrapper.
 *
 * n, c, h, w are the semantic dimensions. src_strides (when non-NULL) are
 * the element strides of the physical NCHW-ordered source axes (N,C,H,W).
 * dst is written as a C-contiguous NHWC tensor of shape (n,h,w,c).
 */
int layoutconv_nchw_to_nhwc(const void *src, void *dst,
                           int64_t n, int64_t c, int64_t h, int64_t w,
                           int itemsize,
                           const int64_t *src_strides,
                           int num_threads,
                           char *err, int err_cap);

/*
 * Canonical NHWC -> NCHW convenience wrapper.
 *
 * n, c, h, w are the semantic dimensions. src_strides (when non-NULL) are
 * the element strides of the physical NHWC-ordered source axes (N,H,W,C),
 * i.e. stride[1] is the H stride and stride[3] is the C stride.
 * dst is written as a C-contiguous NCHW tensor of shape (n,c,h,w).
 */
int layoutconv_nhwc_to_nchw(const void *src, void *dst,
                             int64_t n, int64_t c, int64_t h, int64_t w,
                             int itemsize,
                             const int64_t *src_strides,
                             int num_threads,
                             char *err, int err_cap);

/* Returns a static version string such as "1.0.0". */
const char *layoutconv_version(void);

/* Effective worker count used when num_threads == 0. */
int layoutconv_default_threads(void);

#ifdef __cplusplus
}
#endif

#endif /* LAYOUTCONV_C_API_H */
