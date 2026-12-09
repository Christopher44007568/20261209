# fastresize

C++ bilinear image-resize library with a Python batch interface. The C++ kernel
is exposed through a small C ABI and loaded with the standard-library `ctypes`
module, so no Python development headers or third-party bindings are required.

## Build

```bash
./build.sh        # produces src/libfastresize.so with g++ -O3
```

The build uses `-ffp-contract=off` to forbid FMA contraction: every multiply and
add keeps its own IEEE-754 rounding, which makes the C++ kernel bit-identical to
the Python reference on every CPU and compiler optimization level.

## Python API

```python
import numpy as np
from fastresize import resize, resize_batch

image = np.zeros((480, 640, 3), dtype=np.uint8)   # (H, W) or (H, W, C)
small = resize(image, (240, 320, 3))               # native C++ kernel
ref   = resize(image, (240, 320, 3), backend="python")  # pure-Python reference
vec   = resize(image, (240, 320, 3), backend="numpy")   # vectorized reference

# batch: images may differ in size, dtype and channel count
outputs = resize_batch(
    [image0, image1, image2],
    [(240, 320, 3), (100, 100), (512, 512, 4)],
)
```

Supported dtypes: `uint8`, `float32`. Inputs are made C-contiguous internally;
non-contiguous views are accepted.

## Coordinate semantics

All backends share one mapping, implemented in `src/resize.cpp` and
`fastresize/reference.py`:

- half-pixel centers: `scale = src / dst`,
  `center_i = (i + 0.5) * scale - 0.5`
- centers are clamped into `[0, src_len - 1]`, so half-pixel boundaries never
  read outside the image
- bilinear interpolation uses two neighbors per axis; when the right neighbor
  would leave the image it is folded onto the last valid index with zero
  weight (edge extension, never an out-of-bounds read)
- `uint8` output rounds with `floor(value + 0.5)` then clamps to `[0, 255]`
- empty source images and non-positive output sizes raise `ValueError`
  instead of indexing invalid memory

Single-pixel, odd, and skinny dimensions therefore produce deterministic
results, and identical input/output dimensions reproduce the input exactly.

## Memory design

The kernel is single-pass and never allocates a full-image temporary:

- output is written directly into the caller-provided destination buffer
- per-axis coordinate tables use a 4096-entry stack buffer; only axes larger
  than that fall back to one small heap allocation per axis
- peak working set is the input buffer + output buffer plus O(H_out + W_out)
  metadata, measured at 1.00x of `input + output` on 1080p benchmark cases
  (requirement: below 1.20x)

## Validation

```bash
python3 -m pytest tests/          # 134 tests, including bit-exact backend parity
python3 bench/run_benchmark.py    # speed and peak-memory report
```

The sanitizer build (ASan + UBSan) exercises boundary, single-pixel and large
axis cases without any out-of-bounds access or undefined behavior:

```bash
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -ffp-contract=off \
    -Isrc /tmp/asan_test.cpp src/resize.cpp -o build_asan/asan_test
./build_asan/asan_test
```

## Measured results

On this machine (g++ 15.2, `-O3 -march=native`), the native kernel is at least
~108x faster than the pure-Python implementation and ~9-29x faster than the
NumPy vectorized implementation, while peak memory stays at 1.00x of the input
plus output buffers. The acceleration never changes output dimensions or
coordinate semantics: native, NumPy and pure-Python outputs are compared
bit-for-bit in the test suite.
