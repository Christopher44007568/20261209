// linearpost: fused bias + activation post-processing for linear layers.
//
// Operation (row-major tensors):
//   y[r, j] = activation(x[r, j] + bias[j])
// for r in [0, n), j in [0, k). The kernel is a single fused pass, keeps no
// mutable per-call state and performs no temporary allocation, so successive
// batches (including different tail lengths and reused output buffers) can
// never observe residue from a previous call.

#pragma once

#include <cstdint>

namespace linearpost {

// Stable status codes returned by every entry point.
constexpr int LP_OK = 0;
constexpr int LP_ERR_NULL = -1;        // a required pointer is null
constexpr int LP_ERR_SHAPE = -2;       // negative / inconsistent dimensions
constexpr int LP_ERR_DTYPE = -3;       // unsupported element type
constexpr int LP_ERR_ACTIVATION = -4;  // unknown activation id
constexpr int LP_ERR_STRIDE = -5;      // row stride smaller than width

// Element types (matches the Python dtype code table).
constexpr int DTYPE_F32 = 0;  // IEEE-754 binary32
constexpr int DTYPE_F64 = 1;  // IEEE-754 binary64

// Activation ids. The reference implementations in linearpost/reference.py
// and linearpost/numpy_ref.py share exactly these semantics.
constexpr int ACT_IDENTITY = 0;    // y = z                       (bias only)
constexpr int ACT_RELU = 1;        // y = max(z, 0)
constexpr int ACT_LEAKY_RELU = 2;  // y = z if z >= 0 else alpha * z
constexpr int ACT_SIGMOID = 3;     // y = 1 / (1 + exp(-z)), stable form
constexpr int ACT_TANH = 4;        // y = tanh(z)
constexpr int ACT_GELU = 5;        // y = 0.5 * z * (1 + erf(z / sqrt(2)))

constexpr int ACT_COUNT = 6;

// Execute the fused operation.
//
// x     : input matrix, n rows of k elements
// bias  : bias vector of k elements (read-only)
// y     : output matrix, n rows of k elements
// ldx   : distance in elements between consecutive x rows (>= k)
// ldy   : distance in elements between consecutive y rows (>= k)
// alpha : negative slope for leaky ReLU (ignored otherwise)
//
// n == 0 or k == 0 is a legal no-op that returns LP_OK without touching any
// pointer. Every valid output element is written exactly once; tail lanes
// beyond k are never loaded or stored, so partial blocks cannot spill into
// the next row or the next batch.
int apply(const void* x, int64_t n, int64_t k, const void* bias, void* y,
           int dtype, int activation, double alpha,
           int64_t ldx, int64_t ldy);

// Auxiliary bytes allocated by the engine for one call. Always 0: the kernel
// is stateless and writes directly into the caller's output buffer.
uint64_t scratch_bytes();

// Human-readable message for a status code (static storage, never null).
const char* status_message(int code);

// Library version string, e.g. "1.0.0".
const char* version();

}  // namespace linearpost

// C ABI consumed by the ctypes binding. Symbol names are part of the contract.
extern "C" {

int linearpost_apply(const void* x, int64_t n, int64_t k,
                     const void* bias, void* y,
                     int dtype, int activation, double alpha,
                     int64_t ldx, int64_t ldy);

uint64_t linearpost_scratch_bytes(void);
const char* linearpost_status_message(int code);
const char* linearpost_version(void);

}  // extern "C"
