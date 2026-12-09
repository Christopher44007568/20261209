#ifndef FASTRESIZE_RESIZE_H
#define FASTRESIZE_RESIZE_H

#include <cstddef>
#include <cstdint>

namespace fastresize {

enum DType : int { DTYPE_U8 = 0, DTYPE_F32 = 1 };

struct AxisContrib {
    int32_t i0;
    int32_t i1;
    double w0;
    double w1;
};

struct AxisMap {
    AxisContrib* entries;
    int length;
    int src_len;
};

AxisMap build_axis_map(int src_len, int dst_len);
void free_axis_map(AxisMap* map);

int resize_2d(const void* src,
              int src_h, int src_w, int channels,
              void* dst,
              int dst_h, int dst_w,
              int dtype);

}  // namespace fastresize

#endif
