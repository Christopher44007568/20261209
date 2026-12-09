// Core implementation of the layoutconv C ABI.
//
// The canonical NCHW <-> NHWC conversion is, per batch item, a 2D matrix
// transpose between a (C, H*W) plane and an (H*W, C) plane. The fast path
// uses cache-blocked tiles and OpenMP parallelism over batch/tile tasks.
// Arbitrary (possibly non-contiguous) strides take a general 4-axis nested
// loop kernel so that sliced views and length-one dimensions never alias.

#include "layoutconv/c_api.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <type_traits>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace layoutconv {
namespace {

constexpr int kTile = 32;
constexpr int64_t kParallelMinElements = 1 << 16; // 65536 elements

void write_error(char *err, int cap, const char *message) {
    if (err == nullptr || cap <= 0 || message == nullptr) {
        return;
    }
    int written = 0;
    while (message[written] != '\0' && written + 1 < cap) {
        err[written] = message[written];
        ++written;
    }
    err[written] = '\0';
}

bool shape_valid(const int64_t *shape) {
    if (shape == nullptr) {
        return false;
    }
    for (int axis = 0; axis < 4; ++axis) {
        if (shape[axis] < 0) {
            return false;
        }
    }
    return true;
}

int64_t element_count(const int64_t *shape) {
    int64_t total = 1;
    for (int axis = 0; axis < 4; ++axis) {
        if (shape[axis] == 0) {
            return 0;
        }
        total *= shape[axis];
    }
    return total;
}

void make_contiguous_strides(const int64_t *shape, int64_t *strides) {
    strides[3] = 1;
    for (int axis = 2; axis >= 0; --axis) {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
}

bool strides_are_contiguous(const int64_t *shape, const int64_t *strides) {
    int64_t expected[4];
    make_contiguous_strides(shape, expected);
    for (int axis = 0; axis < 4; ++axis) {
        if (strides[axis] != expected[axis]) {
            return false;
        }
    }
    return true;
}

int resolve_threads(int requested) {
    int available = 1;
#if defined(_OPENMP)
    available = omp_get_max_threads();
#endif
    if (available < 1) {
        available = 1;
    }
    if (requested <= 0) {
        return available;
    }
    return std::min(requested, available);
}

int parallel_threads(int elements, int requested_threads) {
    if (elements < kParallelMinElements || requested_threads <= 1) {
        return 1;
    }
    return requested_threads;
}

// Cache-blocked transpose of `batches` independent R x K row-major matrices
// into K x R row-major matrices. Work is flattened over (batch, tile) so a
// single batch with a large plane still uses every core.
template <typename T>
void tiled_canonical_transpose(const T *__restrict src, T *__restrict dst,
                              int64_t batches, int64_t rows, int64_t cols,
                              int threads) {
    (void)threads;
    if (batches == 0 || rows == 0 || cols == 0) {
        return;
    }
    const int64_t row_tiles = (rows + kTile - 1) / kTile;
    const int64_t col_tiles = (cols + kTile - 1) / kTile;
    const int64_t tiles_per_batch = row_tiles * col_tiles;
    const int64_t total_tiles = batches * tiles_per_batch;
    const int64_t plane_elements = rows * cols;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int64_t task = 0; task < total_tiles; ++task) {
        const int64_t batch = task / tiles_per_batch;
        const int64_t local = task % tiles_per_batch;
        const int64_t tile_row = local / col_tiles;
        const int64_t tile_col = local % col_tiles;

        const int64_t row_begin = tile_row * kTile;
        const int64_t row_end = std::min(rows, row_begin + kTile);
        const int64_t col_begin = tile_col * kTile;
        const int64_t col_end = std::min(cols, col_begin + kTile);

        const T *src_plane = src + batch * plane_elements;
        T *dst_plane = dst + batch * plane_elements;

        for (int64_t i = row_begin; i < row_end; ++i) {
            const T *src_row = src_plane + i * cols;
            for (int64_t j = col_begin; j < col_end; ++j) {
                dst_plane[j * rows + i] = src_row[j];
            }
        }
    }
}

// General 4-axis copy with arbitrary source/destination element strides and
// an explicit destination-axis -> source-axis permutation. Correct for
// every strided view, including slices and dimensions of length one.
template <typename T>
void generic_permute_words(const T *__restrict src, T *__restrict dst,
                          const int64_t *dst_shape,
                          const int64_t *dst_strides,
                          const int64_t *src_stride_for_dst_axis,
                          int threads) {
    (void)threads;
    const int64_t d0 = dst_shape[0];
    const int64_t d1 = dst_shape[1];
    const int64_t d2 = dst_shape[2];
    const int64_t d3 = dst_shape[3];
    const int64_t ds0 = dst_strides[0];
    const int64_t ds1 = dst_strides[1];
    const int64_t ds2 = dst_strides[2];
    const int64_t ds3 = dst_strides[3];
    const int64_t ss0 = src_stride_for_dst_axis[0];
    const int64_t ss1 = src_stride_for_dst_axis[1];
    const int64_t ss2 = src_stride_for_dst_axis[2];
    const int64_t ss3 = src_stride_for_dst_axis[3];

#if defined(_OPENMP)
#pragma omp parallel for collapse(4) schedule(static) num_threads(threads)
#endif
    for (int64_t a0 = 0; a0 < d0; ++a0) {
        for (int64_t a1 = 0; a1 < d1; ++a1) {
            for (int64_t a2 = 0; a2 < d2; ++a2) {
                for (int64_t a3 = 0; a3 < d3; ++a3) {
                    const int64_t src_offset =
                        a0 * ss0 + a1 * ss1 + a2 * ss2 + a3 * ss3;
                    const int64_t dst_offset =
                        a0 * ds0 + a1 * ds1 + a2 * ds2 + a3 * ds3;
                    dst[dst_offset] = src[src_offset];
                }
            }
        }
    }
}

void generic_permute_bytes(const unsigned char *__restrict src,
                           unsigned char *__restrict dst, int itemsize,
                           const int64_t *dst_shape,
                           const int64_t *dst_strides,
                           const int64_t *src_stride_for_dst_axis,
                           int threads) {
    (void)threads;
    const int64_t d0 = dst_shape[0];
    const int64_t d1 = dst_shape[1];
    const int64_t d2 = dst_shape[2];
    const int64_t d3 = dst_shape[3];
    const int64_t ds0 = dst_strides[0];
    const int64_t ds1 = dst_strides[1];
    const int64_t ds2 = dst_strides[2];
    const int64_t ds3 = dst_strides[3];
    const int64_t ss0 = src_stride_for_dst_axis[0];
    const int64_t ss1 = src_stride_for_dst_axis[1];
    const int64_t ss2 = src_stride_for_dst_axis[2];
    const int64_t ss3 = src_stride_for_dst_axis[3];
    const size_t byte_size = static_cast<size_t>(itemsize);

#if defined(_OPENMP)
#pragma omp parallel for collapse(4) schedule(static) num_threads(threads)
#endif
    for (int64_t a0 = 0; a0 < d0; ++a0) {
        for (int64_t a1 = 0; a1 < d1; ++a1) {
            for (int64_t a2 = 0; a2 < d2; ++a2) {
                for (int64_t a3 = 0; a3 < d3; ++a3) {
                    const int64_t src_offset =
                        a0 * ss0 + a1 * ss1 + a2 * ss2 + a3 * ss3;
                    const int64_t dst_offset =
                        a0 * ds0 + a1 * ds1 + a2 * ds2 + a3 * ds3;
                    std::memcpy(dst + dst_offset * itemsize,
                                src + src_offset * itemsize, byte_size);
                }
            }
        }
    }
}

} // namespace
} // namespace layoutconv

namespace layoutconv {

template <typename T>
int execute_typed(const void *src, void *dst,
                  const int64_t *src_shape,
                  const int64_t *dst_shape,
                  const int64_t *src_strides,
                  const int64_t *dst_strides,
                  const int *perm,
                  bool canonical_nchw_nhwc,
                  bool canonical_nhwc_nchw,
                  bool src_contiguous,
                  bool dst_contiguous,
                  int threads, int64_t total_elements) {
    const T *src_typed = static_cast<const T *>(src);
    T *dst_typed = static_cast<T *>(dst);
    const int worker_count = parallel_threads(total_elements, threads);

    if (src_contiguous && dst_contiguous &&
        (canonical_nchw_nhwc || canonical_nhwc_nchw)) {
        if (canonical_nchw_nhwc) {
            // Source physical order (N, C, H, W): each batch is a
            // C x (H*W) matrix transposed into (H*W) x C.
            const int64_t batches = src_shape[0];
            const int64_t rows = src_shape[1];
            const int64_t cols = src_shape[2] * src_shape[3];
            tiled_canonical_transpose<T>(src_typed, dst_typed, batches,
                                          rows, cols, worker_count);
        } else {
            // Source physical order (N, H, W, C): each batch is an
            // (H*W) x C matrix transposed into C x (H*W).
            const int64_t batches = src_shape[0];
            const int64_t rows = src_shape[1] * src_shape[2];
            const int64_t cols = src_shape[3];
            tiled_canonical_transpose<T>(src_typed, dst_typed, batches,
                                          rows, cols, worker_count);
        }
        return LAYOUTCONV_OK;
    }

    int64_t src_stride_for_dst_axis[4];
    for (int axis = 0; axis < 4; ++axis) {
        src_stride_for_dst_axis[axis] = src_strides[perm[axis]];
    }
    generic_permute_words<T>(src_typed, dst_typed, dst_shape, dst_strides,
                             src_stride_for_dst_axis, worker_count);
    return LAYOUTCONV_OK;
}

} // namespace layoutconv

namespace {
int fail(char *err, int err_cap, int code, const char *message) {
    layoutconv::write_error(err, err_cap, message);
    return code;
}

bool is_permutation(const int *perm) {
    bool seen[4] = {false, false, false, false};
    for (int axis = 0; axis < 4; ++axis) {
        const int value = perm[axis];
        if (value < 0 || value > 3 || seen[value]) {
            return false;
        }
        seen[value] = true;
    }
    return true;
}

} // namespace

extern "C" int layoutconv_permute4(const void *src, void *dst,
                                   const int64_t *src_shape,
                                   const int64_t *dst_shape,
                                   const int64_t *src_strides,
                                   const int64_t *dst_strides,
                                   const int *perm,
                                   int itemsize,
                                   int num_threads,
                                   char *err, int err_cap) {
    try {
        if (src == nullptr || dst == nullptr) {
            return fail(err, err_cap, LAYOUTCONV_INVALID_ARGUMENT,
                        "layoutconv: null source or destination pointer");
        }
        if (!layoutconv::shape_valid(src_shape) ||
            !layoutconv::shape_valid(dst_shape)) {
            return fail(err, err_cap, LAYOUTCONV_INVALID_ARGUMENT,
                        "layoutconv: shape must contain four non-negative dims");
        }
        if (perm == nullptr) {
            return fail(err, err_cap, LAYOUTCONV_INVALID_ARGUMENT,
                        "layoutconv: perm must not be null");
        }
        if (!is_permutation(perm)) {
            return fail(err, err_cap, LAYOUTCONV_INVALID_ARGUMENT,
                        "layoutconv: perm must be a permutation of {0,1,2,3}");
        }
        if (itemsize <= 0) {
            return fail(err, err_cap, LAYOUTCONV_INVALID_ARGUMENT,
                        "layoutconv: itemsize must be positive");
        }

        int64_t source_strides[4];
        int64_t destination_strides[4];
        if (src_strides != nullptr) {
            std::copy(src_strides, src_strides + 4, source_strides);
        } else {
            layoutconv::make_contiguous_strides(src_shape, source_strides);
        }
        if (dst_strides != nullptr) {
            std::copy(dst_strides, dst_strides + 4, destination_strides);
        } else {
            layoutconv::make_contiguous_strides(dst_shape,
                                                destination_strides);
        }

        const int64_t source_total = layoutconv::element_count(src_shape);
        const int64_t destination_total = layoutconv::element_count(dst_shape);
        if (source_total != destination_total) {
            return fail(err, err_cap, LAYOUTCONV_INVALID_ARGUMENT,
                        "layoutconv: source and destination element counts differ");
        }
        for (int axis = 0; axis < 4; ++axis) {
            if (dst_shape[axis] != src_shape[perm[axis]]) {
                return fail(err, err_cap, LAYOUTCONV_INVALID_ARGUMENT,
                            "layoutconv: dst_shape[k] must equal src_shape[perm[k]]");
            }
        }

        // Empty tensors (any zero dimension): nothing to move, stable no-op.
        if (source_total == 0) {
            return LAYOUTCONV_OK;
        }

        const int threads = layoutconv::resolve_threads(num_threads);
        const bool src_contiguous =
            layoutconv::strides_are_contiguous(src_shape, source_strides);
        const bool dst_contiguous =
            layoutconv::strides_are_contiguous(dst_shape,
                                                destination_strides);
        const bool identity = perm[0] == 0 && perm[1] == 1 &&
                              perm[2] == 2 && perm[3] == 3;
        const bool nchw_to_nhwc = perm[0] == 0 && perm[1] == 2 &&
                                  perm[2] == 3 && perm[3] == 1;
        const bool nhwc_to_nchw = perm[0] == 0 && perm[1] == 3 &&
                                  perm[2] == 1 && perm[3] == 2;

        // Same physical order and contiguous buffers: a single byte copy.
        if (identity && src_contiguous && dst_contiguous) {
            std::memcpy(dst, src,
                        static_cast<size_t>(source_total) *
                            static_cast<size_t>(itemsize));
            return LAYOUTCONV_OK;
        }

        const auto *src_bytes = static_cast<const unsigned char *>(src);
        auto *dst_bytes = static_cast<unsigned char *>(dst);

        switch (itemsize) {
        case 1:
            return layoutconv::execute_typed<uint8_t>(
                src, dst, src_shape, dst_shape, source_strides,
                destination_strides, perm, nchw_to_nhwc, nhwc_to_nchw,
                src_contiguous, dst_contiguous, threads, source_total);
        case 2:
            return layoutconv::execute_typed<uint16_t>(
                src, dst, src_shape, dst_shape, source_strides,
                destination_strides, perm, nchw_to_nhwc, nhwc_to_nchw,
                src_contiguous, dst_contiguous, threads, source_total);
        case 4:
            return layoutconv::execute_typed<uint32_t>(
                src, dst, src_shape, dst_shape, source_strides,
                destination_strides, perm, nchw_to_nhwc, nhwc_to_nchw,
                src_contiguous, dst_contiguous, threads, source_total);
        case 8:
            return layoutconv::execute_typed<uint64_t>(
                src, dst, src_shape, dst_shape, source_strides,
                destination_strides, perm, nchw_to_nhwc, nhwc_to_nchw,
                src_contiguous, dst_contiguous, threads, source_total);
        default: {
            int64_t src_stride_for_dst_axis[4];
            for (int axis = 0; axis < 4; ++axis) {
                src_stride_for_dst_axis[axis] =
                    source_strides[perm[axis]];
            }
            const int worker_count =
                layoutconv::parallel_threads(source_total, threads);
            layoutconv::generic_permute_bytes(
                src_bytes, dst_bytes, itemsize, dst_shape,
                destination_strides, src_stride_for_dst_axis,
                worker_count);
            return LAYOUTCONV_OK;
        }
        }
    } catch (const std::exception &ex) {
        layoutconv::write_error(err, err_cap, ex.what());
        return LAYOUTCONV_INTERNAL_ERROR;
    } catch (...) {
        layoutconv::write_error(err, err_cap,
                                "layoutconv: unknown internal error");
        return LAYOUTCONV_INTERNAL_ERROR;
    }
}

extern "C" int layoutconv_nchw_to_nhwc(const void *src, void *dst,
                                      int64_t n, int64_t c, int64_t h,
                                      int64_t w, int itemsize,
                                      const int64_t *src_strides,
                                      int num_threads, char *err,
                                      int err_cap) {
    const int64_t src_shape[4] = {n, c, h, w};
    const int64_t dst_shape[4] = {n, h, w, c};
    const int perm[4] = {0, 2, 3, 1};
    int64_t fallback_strides[4];
    const int64_t *strides = src_strides;
    if (strides == nullptr) {
        layoutconv::make_contiguous_strides(src_shape, fallback_strides);
        strides = fallback_strides;
    }
    return layoutconv_permute4(src, dst, src_shape, dst_shape, strides,
                                nullptr, perm, itemsize, num_threads, err,
                                err_cap);
}

extern "C" int layoutconv_nhwc_to_nchw(const void *src, void *dst,
                                      int64_t n, int64_t c, int64_t h,
                                      int64_t w, int itemsize,
                                      const int64_t *src_strides,
                                      int num_threads, char *err,
                                      int err_cap) {
    // The source buffer is physically NHWC: axes (N, H, W, C).
    const int64_t src_shape[4] = {n, h, w, c};
    const int64_t dst_shape[4] = {n, c, h, w};
    const int perm[4] = {0, 3, 1, 2};
    int64_t fallback_strides[4];
    const int64_t *strides = src_strides;
    if (strides == nullptr) {
        layoutconv::make_contiguous_strides(src_shape, fallback_strides);
        strides = fallback_strides;
    }
    return layoutconv_permute4(src, dst, src_shape, dst_shape, strides,
                                nullptr, perm, itemsize, num_threads, err,
                                err_cap);
}

extern "C" const char *layoutconv_version(void) { return "1.0.0"; }

extern "C" int layoutconv_default_threads(void) {
    return layoutconv::resolve_threads(0);
}
