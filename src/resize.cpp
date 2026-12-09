#include "resize.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

namespace fastresize {

namespace {

// Axis tables up to this many entries live on the stack, so ordinary images
// need zero heap allocations inside the kernel. Larger axes fall back to a
// single small malloc per axis (never a full-image temporary).
constexpr int kStackAxisEntries = 4096;

struct AxisTable {
    AxisContrib stack_buf[kStackAxisEntries];
    AxisContrib* entries;
    bool heap;

    AxisTable() : entries(stack_buf), heap(false) {}

    ~AxisTable() {
        if (heap) {
            std::free(entries);
        }
    }

    AxisContrib* allocate(int length) {
        if (length > kStackAxisEntries) {
            entries = static_cast<AxisContrib*>(
                std::malloc(sizeof(AxisContrib) * static_cast<size_t>(length)));
            if (entries == nullptr) {
                throw std::bad_alloc();
            }
            heap = true;
        }
        return entries;
    }
};

void fill_axis_map(AxisContrib* out, int src_len, int dst_len) {
    const double scale = static_cast<double>(src_len)
                       / static_cast<double>(dst_len);
    const int last = src_len - 1;
    for (int i = 0; i < dst_len; ++i) {
        double center = (static_cast<double>(i) + 0.5) * scale - 0.5;
        if (center < 0.0) {
            center = 0.0;
        }
        if (center > static_cast<double>(last)) {
            center = static_cast<double>(last);
        }
        int i0 = static_cast<int>(std::floor(center));
        if (i0 < 0) i0 = 0;
        if (i0 > last) i0 = last;
        int i1 = i0 + 1;
        double w1 = center - static_cast<double>(i0);
        if (i1 > last) {
            i1 = last;
            w1 = 0.0;
        }
        AxisContrib& e = out[i];
        e.i0 = i0;
        e.i1 = i1;
        e.w0 = 1.0 - w1;
        e.w1 = w1;
    }
}

inline uint8_t round_u8(double v) {
    v = std::floor(v + 0.5);
    if (v < 0.0) v = 0.0;
    if (v > 255.0) v = 255.0;
    return static_cast<uint8_t>(v);
}

template <typename T, bool ROUND>
void run_kernel(const T* src, int src_w, int channels,
                T* dst, int dst_h, int dst_w,
                const AxisContrib* row_map, const AxisContrib* col_map) {
    const size_t src_row_stride = static_cast<size_t>(src_w) * channels;
    const size_t dst_row_stride = static_cast<size_t>(dst_w) * channels;
    for (int oy = 0; oy < dst_h; ++oy) {
        const AxisContrib& ry = row_map[oy];
        const T* srow0 = src + static_cast<size_t>(ry.i0) * src_row_stride;
        const T* srow1 = src + static_cast<size_t>(ry.i1) * src_row_stride;
        T* drow = dst + static_cast<size_t>(oy) * dst_row_stride;
        for (int ox = 0; ox < dst_w; ++ox) {
            const AxisContrib& rx = col_map[ox];
            const T* p00 = srow0 + static_cast<size_t>(rx.i0) * channels;
            const T* p01 = srow0 + static_cast<size_t>(rx.i1) * channels;
            const T* p10 = srow1 + static_cast<size_t>(rx.i0) * channels;
            const T* p11 = srow1 + static_cast<size_t>(rx.i1) * channels;
            T* out = drow + static_cast<size_t>(ox) * channels;
            for (int c = 0; c < channels; ++c) {
                // Every multiply and add stays a separate IEEE-754 operation
                // (build with -ffp-contract=off) to match the Python reference
                // bit-for-bit, including exact-half uint8 rounding cases.
                double top = static_cast<double>(p00[c]) * rx.w0
                           + static_cast<double>(p01[c]) * rx.w1;
                double bot = static_cast<double>(p10[c]) * rx.w0
                           + static_cast<double>(p11[c]) * rx.w1;
                double value = top * ry.w0 + bot * ry.w1;
                if (ROUND) {
                    out[c] = static_cast<T>(round_u8(value));
                } else {
                    out[c] = static_cast<T>(value);
                }
            }
        }
    }
}

}  // namespace

AxisMap build_axis_map(int src_len, int dst_len) {
    if (src_len <= 0 || dst_len < 0) {
        throw std::invalid_argument("axis length must be positive (dst may be 0)");
    }
    AxisMap map;
    map.src_len = src_len;
    map.length = dst_len;
    if (dst_len == 0) {
        map.entries = nullptr;
        return map;
    }
    map.entries = static_cast<AxisContrib*>(
        std::malloc(sizeof(AxisContrib) * static_cast<size_t>(dst_len)));
    if (map.entries == nullptr) {
        throw std::bad_alloc();
    }
    fill_axis_map(map.entries, src_len, dst_len);
    return map;
}

void free_axis_map(AxisMap* map) {
    if (map != nullptr && map->entries != nullptr) {
        std::free(map->entries);
        map->entries = nullptr;
        map->length = 0;
    }
}

int resize_2d(const void* src,
              int src_h, int src_w, int channels,
              void* dst,
              int dst_h, int dst_w,
              int dtype) {
    if (src_h <= 0 || src_w <= 0 || channels <= 0) {
        return -1;
    }
    if (dst_h < 0 || dst_w < 0) {
        return -2;
    }
    if (dst_h == 0 || dst_w == 0) {
        return 0;
    }
    if (src == nullptr || dst == nullptr) {
        return -3;
    }
    if (dtype != DTYPE_U8 && dtype != DTYPE_F32) {
        return -4;
    }

    try {
        AxisTable row_table;
        AxisTable col_table;
        AxisContrib* row_map = row_table.allocate(dst_h);
        AxisContrib* col_map = col_table.allocate(dst_w);
        fill_axis_map(row_map, src_h, dst_h);
        fill_axis_map(col_map, src_w, dst_w);

        if (dtype == DTYPE_U8) {
            run_kernel<uint8_t, true>(
                static_cast<const uint8_t*>(src), src_w, channels,
                static_cast<uint8_t*>(dst), dst_h, dst_w, row_map, col_map);
        } else {
            run_kernel<float, false>(
                static_cast<const float*>(src), src_w, channels,
                static_cast<float*>(dst), dst_h, dst_w, row_map, col_map);
        }
    } catch (const std::bad_alloc&) {
        return -5;
    } catch (...) {
        return -6;
    }
    return 0;
}

}  // namespace fastresize
