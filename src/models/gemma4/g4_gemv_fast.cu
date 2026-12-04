// src/models/gemma4/g4_gemv_fast.cu - the Q8_0 GEMV of Gemma 4's dense set and tied head (G1b-3a).
//
// THE WALL.  G1b-2 measured the exact lane's GEMV at 111-133 GB/s and the tied 262,144 x 2,816 head at 5.905-5.996 ms
// of a step (g1b2-runs/ab-gemv.txt).  The card reads 504 GB/s on that transfer.
//
// THE MEASUREMENT THAT DECIDED THE DESIGN.  A first version gave each lane ONE VALUE of every block and reduced with a
// warp butterfly.  It hit 448 GB/s on the head and matched the exact GEMV to 1e-7 relative per row - and it still cost
// Q-STD KL 0.080 over the p1 24-token gate, because this model amplifies a last-bit difference through 30 layers and
// its 30-tanh softcap (layers 0-1 came out exact, layer 2 was already 6e-4 off).  Matching the exact lane's q8_1
// activation rounding did not close it either: the difference is the summation tree, not the activation
// (mr0b-audit/g1b3-runs/ab-gemv-order.txt).  On this model the dense GEMV therefore has to reproduce the reference's
// summation tree bit for bit, not approximately.
//
// WHAT THE DEFAULT KERNEL IS.  `k_gemv`'s arithmetic exactly - thread `t` accumulates blocks `t, t+128, t+256, ...` on
// one float accumulator in ascending block order, each block's 32 products in ascending dim order, then the same
// 128-wide shared-memory tree (`sh[t] += sh[t+s]`, s = 64..1) - with ONE change: several rows share a block, so the
// block reads several rows' 34-byte Q8_0 blocks as one contiguous stream.  Staging, one thread driving many rows, and a
// shared-memory tile were each built and measured; all three were slower than this shape (the tree sum is not the
// bottleneck, the 34-byte-per-thread access is).
//
// Because the arithmetic is the reference's, this lane is BIT-IDENTICAL to the exact GEMV - `ab_gemv_check` reports
// max|d| exactly 0.0 and `--gemv-fast` vs `--no-gemv-fast` on the p1 gate are compared byte for byte, never by KL.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "g4_gemv_fast.hpp"
#include "g4_kernels.hpp"

namespace strata::models::gemma4::gpu {

#define GFACK(x)                                                                                                       \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "g4: gemv_fast: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__,       \
                         __LINE__);                                                                                    \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr int kQK = 32;        // values a Q8_0 block
constexpr int kBB = 34;        // bytes a Q8_0 block: fp16 scale + 32 int8
constexpr int kThreads = 128;  // threads a row: k_gemv's own block width, and what makes the tree the same tree

__device__ __forceinline__ float h2f16(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }

/// `R` rows a block, `kThreads` threads each.  Per row this is `k_gemv`: thread `t` walks blocks `t, t+128, ...` on one
/// accumulator in ascending block order, then the 128-wide shared tree.  `R` only decides how many rows share a block.
template <int R>
__global__ __launch_bounds__(R * kThreads) void k_gemv_q8_0_order(const uint8_t* __restrict__ W,
                                                                 const float* __restrict__ x, float* __restrict__ y,
                                                                 int nb, int n_out) {
    __shared__ float sh[R][kThreads];
    const int r = threadIdx.x / kThreads;   // which row of the block
    const int t = threadIdx.x % kThreads;   // this row's thread
    const int row = blockIdx.x * R + r;
    float acc = 0.f;
    if (row < n_out) {
        const uint8_t* __restrict__ rowp = W + (size_t) row * (size_t) nb * kBB;
        // k_gemv's partition and order, unchanged: thread t owns blocks t, t+128, t+256, ...
        for (int c = t; c < nb; c += kThreads) {
            const uint8_t* blk = rowp + (size_t) c * kBB;
            const float d = h2f16(*reinterpret_cast<const uint16_t*>(blk));
            const int8_t* q = (const int8_t*) (blk + 2);
            const float* xc = x + (size_t) c * kQK;
            // one block's 32 values, ascending dim order, on the same accumulator - k_gemv's deq32 loop
            for (int l = 0; l < kQK; ++l) acc += (d * (float) q[l]) * xc[l];
        }
    }
    sh[r][t] = acc;
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (t < s) sh[r][t] += sh[r][t + s];
        __syncthreads();
    }
    if (t == 0 && row < n_out) y[row] = sh[r][0];
}

/// The FAST tree - 448 GB/s on the head, measured - and the reason it is NOT the default.  Lane `l` of a warp owns
/// value `l` of every Q8_0 block, so a block's 32 bytes are one coalesced read and its scale one broadcast; the
/// reduction is a warp butterfly.  That is a different summation tree from `k_gemv`, and on this model a last-bit
/// difference is not a rounding detail: measured on the p1 24-token gate against a bit-exact f32 oracle it is
/// KL 0.07686, top-1 0.917, 22/24 (mr0b-audit/g1b3-runs/ab-gemv-order.txt:22), where the exact-tree kernel in this
/// file is KL 0.000 / 24-of-24 bit-identical.  Kept as an explicit switch (`--gemv-turbo`) so the trade is a number a
/// caller chooses, never a silent default.
__global__ __launch_bounds__(256, 3) void k_gemv_q8_0_butterfly(const uint8_t* __restrict__ W,
                                                               const float* __restrict__ x, float* __restrict__ y,
                                                               int nb, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint8_t* __restrict__ r = W + (size_t) row * (size_t) nb * kBB;
    float acc = 0.f;
    // Uniform trip count for the whole warp: a per-lane start would make the shuffle at the end a divergent call on
    // shapes whose block count is not a multiple of 32 (the first draft deadlocked on n_in = 2112, 66 blocks).
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = r + (size_t) b * kBB;
        const float d = h2f16(*reinterpret_cast<const uint16_t*>(blk));
        const float xv = __ldg(x + (size_t) b * kQK + lane);
        acc += d * (float) ((const int8_t*) (blk + 2))[lane] * xv;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

}  // namespace

void gemv_q8_0_fp32act_turbo(const void* w, const float* x, float* y, int n_in, int n_out, void* stream) {
    const int nb = n_in / 32;
    if (nb <= 0 || n_out <= 0) return;
    if (!stream) stream = g4_stream();   // G1b-3b: a null stream is the module's step stream
    const int grid = (n_out + 7) / 8;
    k_gemv_q8_0_butterfly<<<grid, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) w, x, y, nb, n_out);
    GFACK(cudaGetLastError());
}

void gemv_q8_0_fp32act(const void* w, const float* x, float* y, int n_in, int n_out, void* stream) {
    const int nb = n_in / 32;
    if (nb <= 0 || n_out <= 0) return;
    if (!stream) stream = g4_stream();   // G1b-3b: a null stream is the module's step stream
    if (n_out >= 8192) {
        constexpr int R = 8;
        const int grid = (n_out + R - 1) / R;
        k_gemv_q8_0_order<R><<<grid, R * kThreads, 0, (cudaStream_t) stream>>>((const uint8_t*) w, x, y, nb, n_out);
    } else {
        constexpr int R = 4;
        const int grid = (n_out + R - 1) / R;
        k_gemv_q8_0_order<R><<<grid, R * kThreads, 0, (cudaStream_t) stream>>>((const uint8_t*) w, x, y, nb, n_out);
    }
    GFACK(cudaGetLastError());
}

void gemv_q8_0_fp32act_cols(const void* w, const float* x, float* y, int n_in, int n_out, int n_cols, void* stream) {
    for (int c = 0; c < n_cols; ++c)
        gemv_q8_0_fp32act(w, x + (size_t) c * n_in, y + (size_t) c * n_out, n_in, n_out, stream);
}

}  // namespace strata::models::gemma4::gpu
