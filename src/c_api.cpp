#include "resize.h"

using namespace fastresize;

extern "C" {

int fastresize_resize(const void* src,
                      int src_h, int src_w, int channels,
                      void* dst,
                      int dst_h, int dst_w,
                      int dtype) {
    return resize_2d(src, src_h, src_w, channels,
                     dst, dst_h, dst_w, dtype);
}

int fastresize_dtype_u8() { return DTYPE_U8; }
int fastresize_dtype_f32() { return DTYPE_F32; }

int fastresize_version() { return 1; }

}  // extern "C"
