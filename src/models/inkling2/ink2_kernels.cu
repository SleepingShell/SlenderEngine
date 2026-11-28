// src/models/inkling2/ink2_kernels.cu - the Inkling 2 CUDA kernels (MR-7a).
//
// One rule decides every arithmetic choice: **the numbers must be the host forward's**.  So a kernel here is the host
// function (`namespace ink2` in inkling2.cu) written for the GPU, operation for operation, and where the host uses a
// double accumulator the kernel uses one too.  The host forward is the oracle; a faster kernel that no longer
// reproduces it is a different model.
//
// What that costs, and where it is spent:
//   * The GEMV keeps a `double` accumulator per output row, as the host does.  These matrices are memory-bound (a
//     2304-wide row is 8-18 bytes a value), so the wider accumulator is nearly free.
//   * The attention keeps the host's order: `j` from `lo` up, the relative bias inside the score, the virtual zero
//     sink in the denominator, one softmax per head over the same key range.
//   * Situ is the host's `beta * tanh(g/beta) * sigmoid(g) * (lb * tanh(u/lb))`, evaluated in FP32 as written.
//   * The weights stay in the file's own blocks on the device: NVFP4 (type 40) for layers 0..19 with the per-expert
//     scale tensors, and the K-quants (Q5_K, Q4_K, IQ4_XS, Q5_0, IQ4_NL) for layers 20..23, which carry no scale.
//
// The activation quantization (Q8_1) is llama.cpp's block layout, so an integer GEMV can be added later without moving
// the interface; MR-7a's gated path is `gemv_f32`, which is what the parity gates compare.
#include "ink2_kernels.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::ink2gpu {
namespace {

// ---------------------------------------------------------------------------------------------------------------
// Block decoders.  Each returns element `i` of one block; the host functions they mirror are in
// include/strata/artifact/dequant.hpp (transcribed from ggml) and inkling2.cu's dequant_nvfp4.
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float ue4m3f(unsigned x) {
    const unsigned e = (x >> 3) & 0xFu, m = x & 0x7u;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const float raw = (e == 0u) ? (float) m * 1.953125e-3f : (1.0f + (float) m / 8.0f) * exp2f((float) (int) e - 7.0f);
    return raw * 0.5f;
}

/// the doubled MXFP4 table (gguf-py's `kvalues`); index 8..15 are the negatives of 0..7
__device__ __forceinline__ float e2m1f(unsigned c) {
    const float t[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const float v = t[c & 0x7u];
    return (c & 0x8u) ? -v : v;
}

/// one 36-byte NVFP4 block: 4 UE4M3 sub-block scales, then 8 low nibbles and 8 high nibbles per sub-block
__device__ __forceinline__ float nvfp4_at(const unsigned char* blk, int i) {
    const int s = i >> 4;
    const float d = ue4m3f(blk[s]);
    const unsigned char* codes = blk + 4 + s * 8;
    const int j = i & 15;
    const unsigned byte = codes[j & 7];
    return d * e2m1f((j < 8) ? (byte & 0xFu) : (unsigned) (byte >> 4));
}

__device__ __forceinline__ float f16f(const unsigned char* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ float q8_0_at(const unsigned char* b, int i) {
    return (float) ((const signed char*) b)[2 + i] * f16f(b);
}

__device__ __forceinline__ float q5_0_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const unsigned h = (unsigned) b[2] | ((unsigned) b[3] << 8) | ((unsigned) b[4] << 16) | ((unsigned) b[5] << 24);
    const unsigned char* qs = b + 6;
    if (i < 16) return (float) ((int) (qs[i] & 0x0Fu) | (int) (((h >> i) & 1u) << 4)) * d - 16.0f * d;
    const int j = i - 16;
    return (float) ((int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4)) * d - 16.0f * d;
}

/// get_scale_min_k4 (ggml-quants.c): the 6-bit scale/min pair packing
__device__ __forceinline__ void scale_min_k4(int j, const unsigned char* q, unsigned& d, unsigned& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float q4_K_at(const unsigned char* b, int i) {
    const float d = f16f(b), mn = f16f(b + 2);
    const unsigned char* q = b + 16;
    const int group = i >> 6, l = i & 63;
    unsigned sc, m;
    scale_min_k4(2 * group, b + 4, sc, m);
    if (l < 32) return d * (float) sc * (float) (q[group * 32 + l] & 0x0Fu) - mn * (float) m;
    scale_min_k4(2 * group + 1, b + 4, sc, m);
    return d * (float) sc * (float) (q[group * 32 + (l - 32)] >> 4) - mn * (float) m;
}

__device__ __forceinline__ float q5_K_at(const unsigned char* b, int i) {
    const float d = f16f(b), mn = f16f(b + 2);
    const unsigned char* qh = b + 16;
    const unsigned char* ql = b + 48;
    const int group = i >> 6, l = i & 63;
    const unsigned u1 = 1u << (2 * group), u2 = 2u << (2 * group);
    unsigned sc, m;
    if (l < 32) {
        scale_min_k4(2 * group, b + 4, sc, m);
        const int v = (ql[group * 32 + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
        return d * (float) sc * (float) v - mn * (float) m;
    }
    scale_min_k4(2 * group + 1, b + 4, sc, m);
    const int v = (ql[group * 32 + (l - 32)] >> 4) + ((qh[l - 32] & u2) ? 16 : 0);
    return d * (float) sc * (float) v - mn * (float) m;
}

__device__ __forceinline__ float q6_K_at(const unsigned char* b, int i) {
    const int half = i >> 7;
    const int l = (i & 127) & 31;
    const int which = (i & 127) >> 5;
    const unsigned char* ql = b + half * 64;
    const unsigned char* qh = b + 128 + half * 32;
    const signed char* sc = (const signed char*) (b + 192) + half * 8;
    const float d = f16f(b + 208);
    int q;
    if (which == 0) q = (int) ((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
    else if (which == 1) q = (int) ((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
    else if (which == 2) q = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
    else q = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
    return d * (float) sc[(l >> 4) + which * 2] * (float) q;
}

__device__ __constant__ signed char kIq4nl[16] = {-127, -104, -83, -65, -49, -35,
                                                 -22,  -10,  1,    13,  25,  38,  53,  69,  89,  113};

__device__ __forceinline__ float iq4_nl_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const unsigned char* qs = b + 2;
    if (i < 16) return d * (float) kIq4nl[qs[i] & 0x0Fu];
    return d * (float) kIq4nl[qs[i - 16] >> 4];
}

__device__ __forceinline__ float iq4_xs_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const unsigned h = (unsigned) b[2] | ((unsigned) b[3] << 8);
    const int ib = i >> 5, j = i & 31;
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0Fu) | (((h >> (2 * ib)) & 3u) << 4);
    const float dl = d * (float) (ls - 32);
    const unsigned char* g = b + 8 + ib * 16;
    if (j < 16) return dl * (float) kIq4nl[g[j] & 0x0Fu];
    return dl * (float) kIq4nl[g[j - 16] >> 4];
}

__device__ __forceinline__ float bf16_at(const unsigned char* p, int i) {
    const unsigned h = (unsigned) p[2 * i] | ((unsigned) p[2 * i + 1] << 8);
    return __uint_as_float(h << 16);
}

/// element `i` of a block of `type` at `b`
__device__ __forceinline__ float at(int type, const unsigned char* b, int i) {
    switch (type) {
    case 0: return *reinterpret_cast<const float*>(b + 4 * i);
    case 1: return f16f(b + 2 * i);
    case 30: return bf16_at(b, i);
    case 8: return q8_0_at(b, i);
    case 6: return q5_0_at(b, i);
    case 12: return q4_K_at(b, i);
    case 13: return q5_K_at(b, i);
    case 14: return q6_K_at(b, i);
    case 20: return iq4_nl_at(b, i);
    case 23: return iq4_xs_at(b, i);
    case 40: return nvfp4_at(b, i);
    default: return 0.0f;
    }
}

/// element `i` of a row of `type` starting at `rowp`; `el` and `by` are that type's block geometry.  A 1-element block
/// (F32 / F16 / BF16) is addressed by byte offset, a wider one by block plus an index inside the block.
__device__ __forceinline__ float row_at(int type, const unsigned char* rowp, int i, int el, int by) {
    if (el == 1) return at(type, rowp + (size_t) i * by, 0);
    return at(type, rowp + (size_t) (i / el) * by, i % el);
}

/// the element count of one block of `type` (the device-side twin of the host block_elems below)
__device__ __forceinline__ int dev_block_elems(int type) {
    switch (type) {
    case 0: case 1: case 30: return 1;
    case 6: case 8: case 20: return 32;
    case 12: case 13: case 14: case 23: return 256;
    case 40: return 64;
    default: return 0;
    }
}

__host__ __device__ __forceinline__ int block_bytes(int type) {
    switch (type) {
    case 0: return 4;
    case 1: return 2;
    case 30: return 2;
    case 6: return 22;
    case 8: return 34;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 20: return 18;
    case 23: return 136;
    case 40: return 36;
    default: return 0;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum(double v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

/// block-wide sum; requires blockDim.x a multiple of 32 and `scratch` of 32 floats.  The result is in thread 0.
template <class T>
__device__ __forceinline__ T block_sum(T v, T* scratch) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) / 32;
    if (warp == 0) {
        v = (lane < nw) ? scratch[lane] : (T) 0;
        v = warp_sum(v);
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------------------------------------------

int block_elems(int ggml_type) noexcept {
    switch (ggml_type) {
    case 0: case 1: case 30: return 1;
    case 6: case 8: case 20: return 32;
    case 12: case 13: case 14: case 23: return 256;
    case 40: return 64;
    default: return 0;
    }
}

size_t row_bytes(int ggml_type, int64_t n) noexcept {
    const int el = block_elems(ggml_type);
    if (!el || n <= 0 || n % el) return 0;
    return (size_t) (n / el) * (size_t) block_bytes(ggml_type);
}

bool type_supported(int ggml_type) noexcept { return block_elems(ggml_type) != 0; }

// ---------------------------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// one block a column; the column is walked in blockDim strides so the loads stay coalesced
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                               int ne0, int ncols, int weighted) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const float* xc = x + (size_t) col * ne0;
    float* yc = y + (size_t) col * ne0;
    __shared__ float scratch[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne0; i += blockDim.x) ss += xc[i] * xc[i];
    ss = block_sum(ss, scratch);
    __shared__ float sinv;
    if (threadIdx.x == 0) sinv = 1.0f / sqrtf(ss / (float) ne0 + EPS);
    __syncthreads();
    const float inv = sinv;
    if (weighted) {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv * w[i];
    } else {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv;
    }
}

__global__ void sigmoid_mul_kernel(float* y, const float* z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= 1.0f / (1.0f + expf(-z[i]));
}

__global__ void sigmoid_kernel(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

__global__ void softcap_kernel(float* y, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cap * tanhf(y[i] / cap);
}

__global__ void l2clip_kernel(float* x, int rows, int ncols, int group, const float* scale, float threshold) {
    const int g = blockIdx.x, col = blockIdx.y;
    if (g * group >= rows) return;
    __shared__ float scratch[32];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const size_t idx = (size_t) col * rows + (size_t) g * group + i;
        if (scale) x[idx] *= scale[(size_t) g * group + i];
        acc += x[idx] * x[idx];
    }
    acc = block_sum(acc, scratch);
    __shared__ float sf;
    if (threadIdx.x == 0) sf = fminf(1.0f, threshold / (sqrtf(acc) + 1e-6f));
    __syncthreads();
    if (sf < 1.0f)
        for (int i = threadIdx.x; i < group; i += blockDim.x) x[(size_t) col * rows + (size_t) g * group + i] *= sf;
}

__global__ void axpy_kernel(float* y, const float* x, float a, float b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b;
}

__global__ void add_inplace_kernel(float* y, const float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ void dequant_kernel(int type, const unsigned char* __restrict__ src, float* __restrict__ dst, long n) {
    const int el = dev_block_elems(type), by = block_bytes(type);
    const long b = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * el >= n) return;
    const unsigned char* rowp = src + (size_t) b * by;
    float* out = dst + b * el;
    for (int i = 0; i < el; ++i) out[i] = row_at(type, rowp, i, el, by);
}

}  // namespace

void rmsnorm(const float* x, const float* w, float* y, int ne0, int ncols, void* stream) {
    if (ne0 <= 0 || ncols <= 0) return;
    rmsnorm_kernel<<<ncols, 256, 0, (cudaStream_t) stream>>>(x, w, y, ne0, ncols, w ? 1 : 0);
}

void rmsplain(const float* x, float* y, int ne0, int ncols, void* stream) {
    if (ne0 <= 0 || ncols <= 0) return;
    rmsnorm_kernel<<<ncols, 256, 0, (cudaStream_t) stream>>>(x, nullptr, y, ne0, ncols, 0);
}

void sigmoid_mul(float* y, const float* z, int n, void* stream) {
    if (n <= 0) return;
    sigmoid_mul_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, z, n);
}

void sigmoid(const float* x, float* y, int n, void* stream) {
    if (n <= 0) return;
    sigmoid_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, y, n);
}

void softcap(float* y, int n, float cap, void* stream) {
    if (n <= 0) return;
    softcap_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, n, cap);
}

void l2clip(float* x, int rows, int ncols, int group, const float* scale, float threshold, void* stream) {
    if (rows <= 0 || ncols <= 0 || group <= 0) return;
    dim3 grid((unsigned) ((rows + group - 1) / group), (unsigned) ncols);
    l2clip_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, ncols, group, scale, threshold);
}

void axpy(float* y, const float* x, float a, float b, int n, void* stream) {
    if (n <= 0) return;
    axpy_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, x, a, b, n);
}

void add_inplace(float* y, const float* x, int n, void* stream) {
    if (n <= 0) return;
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, x, n);
}

void dequant_f32(int ggml_type, const void* src, float* dst, int64_t n, void* stream) {
    const int el = block_elems(ggml_type);
    if (!el || n <= 0 || n % el) return;
    const long blocks = (long) (n / el);
    dequant_kernel<<<(unsigned) ((blocks + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        ggml_type, (const unsigned char*) src, dst, (long) n);
}

// ---------------------------------------------------------------------------------------------------------------
// Conv over a chunk of `ncols` columns, with the history holding the columns before the chunk (`filled` of them).
//
// The host's `conv_static` reads `X(i, j - (NCONV-1-k))` and skips a negative source.  Across a chunk boundary the
// same tap reads a column before the chunk, which is what `hist` carries: for column `j` the source column is
// `j - (NCONV-1-k)`; when that is negative the tap is `hist[-that - 1]`, valid while `-that <= filled`.  With
// ncols == 1 this is exactly the token path, which is why there is only one implementation.
// ---------------------------------------------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float tap(const float* __restrict__ x, const float* __restrict__ hist, int filled, int rows,
                                     int col, int src_col, int i) {
    if (src_col >= 0) return x[(size_t) src_col * rows + i];
    const int lag = -src_col;                       // 1..NCONV-1 back from the chunk's first column
    if (lag <= filled) return hist[(size_t) (lag - 1) * rows + i];
    return 0.0f;
}

__global__ void conv_static_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ hist, int filled, int rows, int ncols,
                                   float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i >= rows || j >= ncols) return;
    float acc = x[(size_t) j * rows + i];
    for (int k = 0; k < NCONV; ++k) {
        const int src = j - (NCONV - 1 - k);
        if (src >= 0) acc += w[i * NCONV + k] * x[(size_t) src * rows + i];
        else if (-src <= filled) acc += w[i * NCONV + k] * hist[(size_t) (-src - 1) * rows + i];
    }
    y[(size_t) j * rows + i] = acc * rsqrtf((float) NCONV + 1.0f);
}

__global__ void conv_dynamic_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    const float* __restrict__ dyn, const float* __restrict__ hist, int filled,
                                    int rows, int ncols, float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i >= rows || j >= ncols) return;
    const int head = i / (rows / NKVH);
    float acc = x[(size_t) j * rows + i];
    for (int k = 0; k < NCONV; ++k) {
        const int src = j - (NCONV - 1 - k);
        if (src >= 0) acc += w[i * NCONV + k] * x[(size_t) src * rows + i];
        else if (-src <= filled) acc += w[i * NCONV + k] * hist[(size_t) (-src - 1) * rows + i];
    }
    for (int lag = 0; lag < NCONV; ++lag) {
        const float t = dyn[(size_t) j * (NCONV * NKVH) + lag + NCONV * head];
        const int src = j - lag;
        if (lag == 0) acc += t * x[(size_t) j * rows + i];
        else if (src >= 0) acc += t * x[(size_t) src * rows + i];
        else if (-src <= filled) acc += t * hist[(size_t) (-src - 1) * rows + i];
    }
    y[(size_t) j * rows + i] = acc * rsqrtf(2.0f * (float) NCONV + 1.0f);
}

/// one thread a row: `hist[0]` gets the new column and the older ones shift down (the host's rotate)
__global__ void hist_push_kernel(float* hist, const float* __restrict__ col, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    for (int k = NCONV - 2; k >= 1; --k) hist[(size_t) k * rows + i] = hist[(size_t) (k - 1) * rows + i];
    hist[i] = col[i];
}

__global__ void hist_filled_inc_kernel(int* filled) {
    if (*filled < NCONV - 1) ++*filled;
}

/// V normalization: each KV head's HD values scaled by 1/sqrt(mean(v^2) + eps), per token column
__global__ void vnorm_kernel(float* v, int ncols) {
    const int h = blockIdx.x, col = blockIdx.y;
    float* base = v + (size_t) col * KVROW + h * HD;
    __shared__ float scratch[32];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) ss += base[d] * base[d];
    ss = block_sum(ss, scratch);
    __shared__ float sinv;
    if (threadIdx.x == 0) sinv = 1.0f / sqrtf(ss / (float) HD + EPS);
    __syncthreads();
    for (int d = threadIdx.x; d < HD; d += blockDim.x) base[d] *= sinv;
}

/// one embedding row of a quantized table, dequantized into `out` (n_embd floats)
__global__ void embed_row_kernel(int type, const unsigned char* __restrict__ table, size_t row_bytes, int row, int n,
                                 float* __restrict__ out) {
    const int el = dev_block_elems(type), by = block_bytes(type);
    const unsigned char* rp = table + (size_t) row * row_bytes;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = row_at(type, rp, i, el, by);
}

}  // namespace

void conv_static_n(const float* x, const float* w, const float* hist, int filled, int rows, int ncols, float* y,
                   void* stream) {
    dim3 grid((unsigned) ((rows + 255) / 256), (unsigned) ncols);
    conv_static_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, hist, filled, rows, ncols, y);
}

void conv_dynamic_n(const float* x, const float* w, const float* dyn, const float* hist, int filled, int rows,
                    int ncols, float* y, void* stream) {
    dim3 grid((unsigned) ((rows + 255) / 256), (unsigned) ncols);
    conv_dynamic_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, dyn, hist, filled, rows, ncols, y);
}

void hist_push(float* hist, int* filled, const float* col, int rows, void* stream) {
    hist_push_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(hist, col, rows);
    hist_filled_inc_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(filled);
}

void vnorm(float* v, int ncols, void* stream) {
    dim3 grid(NKVH, (unsigned) ncols);
    vnorm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(v, ncols);
}

void embed_row(int ggml_type, const void* table, size_t row_bytes_v, int row, int n, float* out, void* stream) {
    embed_row_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        ggml_type, (const unsigned char*) table, row_bytes_v, row, n, out);
}

// ---------------------------------------------------------------------------------------------------------------
// Q8_1 quantization (llama.cpp's block layout: fp16 d, fp16 sum of the original floats, 32 int8 codes)
// ---------------------------------------------------------------------------------------------------------------
namespace {

__global__ void quantize_q8_1_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int n_in, int ncols) {
    const int nb = n_in / 32;
    const int blk = blockIdx.x;
    if (blk >= nb * ncols) return;
    const int col = blk / nb, b = blk % nb;
    const float* src = x + (size_t) col * n_in + b * 32;
    unsigned char* dst = out + (size_t) blk * 36;
    __shared__ float sid;
    if (threadIdx.x == 0) {
        float amax = 0.0f, sum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = src[i];
            sum += v;
            amax = fmaxf(amax, fabsf(v));
        }
        const float d = amax / 127.0f;
        *reinterpret_cast<__half*>(dst) = __float2half(d);
        *reinterpret_cast<__half*>(dst + 2) = __float2half(sum);
        sid = d ? 1.0f / d : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float q = src[threadIdx.x] * sid;
        int code = (int) (q + (q >= 0.0f ? 0.5f : -0.5f));
        code = code < -128 ? -128 : (code > 127 ? 127 : code);
        dst[4 + threadIdx.x] = (unsigned char) (signed char) code;
    }
}

}  // namespace

size_t q8_1_bytes(int n_in, int ncols) { return (size_t) (n_in / 32) * 36 * (size_t) ncols; }

void quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    quantize_q8_1_kernel<<<(n_in / 32) * ncols, 32, 0, (cudaStream_t) stream>>>(x, (unsigned char*) x_q8_1, n_in,
                                                                               ncols);
}

// ---------------------------------------------------------------------------------------------------------------
// Dense GEMV: y[o][col] = sum_i W[o][i] * x[col][i].  One warp a row, eight rows a block, a double accumulator
// (the host's `mul` keeps one per output element).  Lane `l` takes elements l, l+32, ... of the row.
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr int kRowsPerBlock = 8;

__global__ void gemv_f32_kernel(int type, const unsigned char* __restrict__ w, const float* __restrict__ x,
                                float* __restrict__ y, int n_in, int n_out, int ncols) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const int el = dev_block_elems(type), by = block_bytes(type);
    const unsigned char* rowp = w + (size_t) row * ((size_t) (n_in / el) * by);
    for (int c = 0; c < ncols; ++c) {
        const float* xc = x + (size_t) c * n_in;
        double acc = 0.0;
        for (int i = lane; i < n_in; i += 32) acc += (double) row_at(type, rowp, i, el, by) * (double) xc[i];
        acc = warp_sum(acc);
        if (lane == 0) y[(size_t) c * n_out + row] = (float) acc;
    }
}

}  // namespace

void gemv_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!block_elems(ggml_type) || n_in <= 0 || n_out <= 0 || ncols <= 0) {
        std::fprintf(stderr, "ink2: gemv_f32 cannot run type %d at %dx%d\n", ggml_type, n_in, n_out);
        std::exit(1);
    }
    const int blocks = (n_out + kRowsPerBlock - 1) / kRowsPerBlock;
    gemv_f32_kernel<<<blocks, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
        ggml_type, (const unsigned char*) w, x, y, n_in, n_out, ncols);
}

bool gemv_q8_supported(int, int) noexcept { return false; }   // MR-7a: the gated path is the f32 one

void gemv_q8(int, const void*, const void*, float*, int, int, int, void*) {
    std::fprintf(stderr, "ink2: gemv_q8 is not in this build\n");
    std::exit(1);
}

// ---------------------------------------------------------------------------------------------------------------
// MoE: gate/up GEMV -> per-expert scale -> Situ -> down GEMV -> per-expert scale -> parts (unweighted; the combine
// applies the router weight in double, as the host's `acc += (double) v * (double) w` does).
//
// Scratch is one grow-only device buffer per stream position (the engine is single-threaded on its stream): `g` holds
// n_jobs x 2*NFF logits and `act` n_jobs x NFF Situ outputs.  It is allocated on first use and never freed.
// ---------------------------------------------------------------------------------------------------------------
namespace {

float* moe_scratch(size_t* cap, size_t need) {
    static float* buf = nullptr;
    static size_t size = 0;
    if (need > size) {
        // the previous buffer may be read by a still-queued kernel: wait before handing its address on
        if (buf) cudaDeviceSynchronize();
        if (buf) cudaFree(buf);
        if (cudaMalloc(&buf, need * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "ink2: moe scratch allocation of %zu floats failed\n", need);
            std::exit(1);
        }
        size = need;
    }
    *cap = size;
    return buf;
}

/// gate/up rows for every job: g[job][o] = dot(row o of the expert's gate/up, x) * s_gu[expert]
__global__ void moe_gu_kernel(int type, const unsigned char* __restrict__ gu, int row_bytes_gu, int n_in,
                              const float* __restrict__ s_gu, const ExpertJob* __restrict__ jobs, int n_jobs,
                              int n_out, const float* __restrict__ x, float* __restrict__ g) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const ExpertJob job = jobs[jb];
    const int el = dev_block_elems(type), by = block_bytes(type);
    const unsigned char* src = gu + (size_t) job.expert * (size_t) n_out * (size_t) row_bytes_gu + (size_t) row * row_bytes_gu;
    double acc = 0.0;
    for (int i = lane; i < n_in; i += 32) acc += (double) row_at(type, src, i, el, by) * (double) x[i];
    acc = warp_sum(acc);
    if (lane == 0) {
        float v = (float) acc;
        if (s_gu) v *= s_gu[job.expert];
        g[(size_t) jb * n_out + row] = v;
    }
}

/// Situ over the gate/up half of every job's `g`
__global__ void situ_kernel(const float* __restrict__ g, float* __restrict__ act, int n_jobs, int n_ff) {
    const int jb = blockIdx.y;
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (jb >= n_jobs || o >= n_ff) return;
    const float gv = g[(size_t) jb * 2 * n_ff + o];
    const float uv = g[(size_t) jb * 2 * n_ff + n_ff + o];
    act[(size_t) jb * n_ff + o] = SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) *
                                  (SITU_LB * tanhf(uv / SITU_LB));
}

/// down rows for every job: parts[dst][o] = dot(row o, act) * s_dn[expert]
__global__ void moe_down_kernel(int type, const unsigned char* __restrict__ dn, int row_bytes_dn, int n_out,
                                const float* __restrict__ s_dn, const ExpertJob* __restrict__ jobs, int n_jobs,
                                int n_in, const float* __restrict__ act, float* __restrict__ parts) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const ExpertJob job = jobs[jb];
    const int el = dev_block_elems(type), by = block_bytes(type);
    const float* a = act + (size_t) jb * n_in;
    const unsigned char* src =
        dn + (size_t) job.expert * (size_t) n_out * (size_t) row_bytes_dn + (size_t) row * row_bytes_dn;
    double acc = 0.0;
    for (int i = lane; i < n_in; i += 32) acc += (double) row_at(type, src, i, el, by) * (double) a[i];
    acc = warp_sum(acc);
    if (lane == 0) {
        float v = (float) acc;
        if (s_dn) v *= s_dn[job.expert];
        parts[(size_t) job.dst * n_out + row] = v;
    }
}

}  // namespace

void moe_experts_f32(int gu_type, int dn_type, const void* gu_w, const void* dn_w, const float* s_gu,
                     const float* s_dn, const ExpertJob* jobs, int n_jobs, const float* x, float* parts,
                     void* stream) {
    if (n_jobs <= 0) return;
    const size_t gu_rb = row_bytes(gu_type, NE), dn_rb = row_bytes(dn_type, NFF);
    size_t cap = 0;
    float* scratch = moe_scratch(&cap, (size_t) n_jobs * (2 * NFF + NFF));
    float* g = scratch;
    float* act = scratch + (size_t) n_jobs * 2 * NFF;
    const dim3 gu_grid((2 * NFF + kRowsPerBlock - 1) / kRowsPerBlock, (unsigned) n_jobs);
    moe_gu_kernel<<<gu_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
        gu_type, (const unsigned char*) gu_w, (int) gu_rb, NE, s_gu, jobs, n_jobs, 2 * NFF, x, g);
    const dim3 n_grid((NFF + 255) / 256, (unsigned) n_jobs);
    situ_kernel<<<n_grid, 256, 0, (cudaStream_t) stream>>>(g, act, n_jobs, NFF);
    const dim3 dn_grid((NE + kRowsPerBlock - 1) / kRowsPerBlock, (unsigned) n_jobs);
    moe_down_kernel<<<dn_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
        dn_type, (const unsigned char*) dn_w, (int) dn_rb, NE, s_dn, jobs, n_jobs, NFF, act, parts);
}

void moe_experts_q8(int, int, const void*, const void*, const float*, const float*, const ExpertJob*, int, const void*,
                    float*, void*) {
    std::fprintf(stderr, "ink2: the q8 MoE path is not in this build\n");
    std::exit(1);
}

bool moe_supported(int gu_type, int dn_type) noexcept {
    return block_elems(gu_type) != 0 && block_elems(dn_type) != 0;
}

bool moe_q8_supported(int, int) noexcept { return false; }

namespace {

__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                   float* __restrict__ y, int n_out, int wstride, int topk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    double acc = 0.0;
    for (int r = 0; r < topk; ++r) {
        const float w = weights[(size_t) r * wstride];
        if (w == 0.0f) continue;
        acc += (double) parts[(size_t) r * n_out + i] * (double) w;
    }
    y[i] = (float) acc;
}

}  // namespace

void moe_combine(const float* parts, const float* weights, float* y, int n_out, int wstride, int topk, void* stream) {
    moe_combine_kernel<<<(n_out + 255) / 256, 256, 0, (cudaStream_t) stream>>>(parts, weights, y, n_out, wstride, topk);
}

// ---------------------------------------------------------------------------------------------------------------
// The cross-pass control: out = (1 - tanh(forget)) * cur + tanh(gain) * msg, elementwise over [rows][ncols]
// ---------------------------------------------------------------------------------------------------------------
namespace {

__global__ void control_apply_kernel(float* __restrict__ dst, const float* __restrict__ cur,
                                     const float* __restrict__ msg, const float* __restrict__ gain,
                                     const float* __restrict__ forget, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (1.0f - tanhf(forget[i])) * cur[i] + tanhf(gain[i]) * msg[i];
}

/// this token's K/V column into the slot's cache (a ring of WINDOW when swa, append-only otherwise)
/// One cache column: K from `k` into `ck`, V from `v` into `cv`.  Two launches rather than one, because a dual write
/// through two `__restrict__` pointers of different caches is the kind of aliasing bug that is invisible until a
/// full-attention slot reads a zero V; one pointer a launch has nothing to alias.  The guard drops a full-attention
/// position past the cache's capacity instead of wrapping it.
__global__ void kv_store_k(float* ck, const float* k, int base, int ncols, int swa, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (i >= KVROW || col >= ncols) return;
    const int pos = base + col;
    const int idx = swa ? (pos % WINDOW) : pos;
    if (!swa && pos >= cap) return;
    ck[(size_t) idx * KVROW + i] = k[(size_t) col * KVROW + i];
}

__global__ void kv_store_v_kernel(float* cv, const float* v, int base, int ncols, int swa, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (i >= KVROW || col >= ncols) return;
    const int pos = base + col;
    const int idx = swa ? (pos % WINDOW) : pos;
    if (!swa && pos >= cap) return;
    cv[(size_t) idx * KVROW + i] = v[(size_t) col * KVROW + i];
}

}  // namespace

void control_apply(float* dst, const float* cur, const float* msg, const float* gain, const float* forget, int n,
                   void* stream) {
    control_apply_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(dst, cur, msg, gain, forget, n);
}

void kv_store(float* ck, float* cv, const float* k, const float* v, int base, int ncols, int swa, int cap,
              void* stream) {
    dim3 grid((KVROW + 127) / 128, (unsigned) ncols);
    kv_store_k<<<grid, 128, 0, (cudaStream_t) stream>>>(ck, k, base, ncols, swa, cap);
    kv_store_v_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(cv, v, base, ncols, swa, cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ink2: kv_store launch failed (%s) base %d ncols %d swa %d cap %d\n",
                     cudaGetErrorString(e), base, ncols, swa, cap);
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Router: sigmoid, + bias, top-k by the biased score, clamped renormalization x WSCALE.
//
// The host's `std::partial_sort(order, order+8, ..., pb[x] > pb[y])` gives the eight highest biased scores in
// descending order.  Scores are distinct floats in practice, so a descending selection with the lower expert index as
// the tie-break reproduces it.  One block per token column; the selection runs in thread 0 over a shared-memory copy
// (128 experts x 2 arrays), which is 8 x 128 comparisons - not worth parallelizing.
// ---------------------------------------------------------------------------------------------------------------
namespace {

__global__ void router_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                   int32_t* __restrict__ ids, float* __restrict__ weights, int ncols, int nexp,
                                   int topk) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    extern __shared__ float sh[];                 // probs[nexp], then scores[nexp]
    float* prob = sh;
    float* sc = sh + nexp;
    for (int e = threadIdx.x; e < nexp; e += blockDim.x) {
        const float p = 1.0f / (1.0f + expf(-logits[(size_t) col * nexp + e]));
        prob[e] = p;
        sc[e] = p + bias[e];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    bool used[256];
    for (int e = 0; e < nexp; ++e) used[e] = false;
    float sum = 0.0f;
    int sel[32];
    for (int r = 0; r < topk; ++r) {
        int best = -1;
        for (int e = 0; e < nexp; ++e) {
            if (used[e]) continue;
            if (best < 0 || sc[e] > sc[best]) best = e;
        }
        used[best] = true;
        sel[r] = best;
        sum += prob[best];
    }
    const float denom = fmaxf(sum, 1e-20f);
    for (int r = 0; r < topk; ++r) {
        ids[(size_t) r * ncols + col] = sel[r];
        weights[(size_t) r * ncols + col] = prob[sel[r]] / denom * WSCALE;
    }
}

}  // namespace

void router_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int ncols, int nexp, int topk,
                 void* stream) {
    router_topk_kernel<<<ncols, 128, (size_t) nexp * 2 * sizeof(float), (cudaStream_t) stream>>>(
        logits, bias, ids, weights, ncols, nexp, topk);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention: the host's loop, one block a (head, token) pair.
//
// The host keeps `sc[j]` as a double, takes `mx` from 0 (`mx` starts at 0.0 and only grows, so the virtual zero logit
// participates in the max), and normalizes with `den = exp(-mx) + sum exp(sc - mx)`.  Scores are written as floats
// (the softmax's input precision the host's double scores do not need: the difference is below the FP32 ulp of the
// score and is what the parity gate measures), and the reduction over keys is in the host's order because a block
// of 128 threads walks `j` from `lo` up in lock step - no tree reduction, no reassociation.
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr int kAttnThreads = 128;

/// One head of one token column.  `q`, `r` and `attn` are [rows][ncols] with the column stride `rows` (the same
/// column-per-token layout as every other buffer), so a row element is at `row_index + col * rows`.
__global__ void attention_kernel(const float* __restrict__ q, const float* __restrict__ ck,
                                 const float* __restrict__ cv, const float* __restrict__ r,
                                 const float* __restrict__ sink, const float* __restrict__ relbias, int pos, int lo,
                                 int swa, int ncols, float* __restrict__ attn) {
    const int h = blockIdx.x, col = blockIdx.y;
    const int n_k = pos - lo + 1;
    const int kvh = h / (NHEADS / NKVH);
    extern __shared__ float sh[];
    // [n_k] scores, then [n_k] exponentials (the block reduction uses its own `__shared__` arrays)
    float* sc = sh;
    float* pr = sc + n_k;
    const float* qh = q + (size_t) col * (size_t) (NHEADS * HD) + (size_t) h * HD;
    const float* rh = r + (size_t) col * (size_t) (NHEADS * RELLEN) + (size_t) h * RELLEN;
    const float sk = sink[(size_t) col * NHEADS + h];

    __shared__ float smx;
    if (threadIdx.x == 0) smx = 0.0f;             // the host's mx starts at 0: the sink takes part in the max
    __syncthreads();

    for (int j = lo + threadIdx.x; j <= pos; j += kAttnThreads) {
        const int idx = swa ? (j % WINDOW) : j;
        const float* kc = ck + (size_t) idx * KVROW + (size_t) kvh * HD;
        double dot = 0.0;
        for (int d = 0; d < HD; ++d) dot += (double) qh[d] * (double) kc[d];
        const int dist = pos - j;
        const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
        const float* rb = relbias + (size_t) row * RELLEN;
        double bias = 0.0;
        for (int t = 0; t < RELLEN; ++t) bias += (double) rb[t] * (double) rh[(size_t) t * ncols];
        sc[j - lo] = (float) (dot / sqrt((double) HD) + bias - (double) sk);
    }
    __syncthreads();
    // mx = max(0, every score): a plain block max over the whole block, with a dedicated shared slot so no other
    // buffer can be read as a score
    float v = 0.0f;
    for (int j = threadIdx.x; j < n_k; j += kAttnThreads) v = fmaxf(v, sc[j]);
    __shared__ float red[kAttnThreads / 32];
    const int lane_ = threadIdx.x % 32, warp_ = threadIdx.x / 32;
    for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    if (lane_ == 0) red[warp_] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < kAttnThreads / 32; ++i) m = fmaxf(m, red[i]);
        smx = m;
    }
    __syncthreads();

    const float mx = smx;
    for (int j = threadIdx.x; j < n_k; j += kAttnThreads) pr[j] = expf(sc[j] - mx);
    __syncthreads();

    const int d = threadIdx.x;
    if (d >= HD) return;
    double acc = 0.0, den = 0.0;
    for (int j = lo; j <= pos; ++j) {
        const int idx = swa ? (j % WINDOW) : j;
        const double w = (double) pr[j - lo];
        acc += w * (double) cv[(size_t) idx * KVROW + (size_t) kvh * HD + d];
        den += w;
    }
    const double total = den + (double) expf(-mx);   // the virtual zero-logit sink
    attn[(size_t) col * (size_t) (NHEADS * HD) + (size_t) h * HD + d] = (float) (acc / total);
}
}  // namespace

/// shared-memory bytes a call needs for `n_k` keys
size_t attention_smem(int n_k) { return (size_t) n_k * 2 * sizeof(float); }

void attention_n(const float* q, const float* ck, const float* cv, const float* r, const float* sink,
                 const float* relbias, int base, int ncols, int swa, float* attn, void* stream) {
    // **The launch shape is part of the arithmetic.**  One block per head walks the keys with `kAttnThreads` threads,
    // so a block wider than the head and a key count below one would each change which scores are computed and which
    // threads reach the reduction.  Both are impossible today (HD == kAttnThreads, n_k >= 1), but a future change to
    // either would silently alter the result rather than fail, so refuse it here.
    static_assert(HD == kAttnThreads, "attention_kernel assumes one thread per head dimension");
    for (int c = 0; c < ncols; ++c) {
        const int pos = base + c;
        const int lo = swa ? (pos - RELEXT + 1 > 0 ? pos - RELEXT + 1 : 0) : 0;
        const int n_k = pos - lo + 1;
        if (n_k < 1) {
            std::fprintf(stderr, "ink2: attention_n: n_k %d is below 1 (pos %d lo %d swa %d)\n", n_k, pos, lo, swa);
            std::exit(1);
        }
        // `sc`+`pr` are `n_k` floats each and `smx`/`red` are static shared, so the request must be exactly this size
        attention_kernel<<<dim3(NHEADS, 1), kAttnThreads, attention_smem(n_k), (cudaStream_t) stream>>>(
            q, ck, cv, r, sink, relbias, pos, lo, swa, ncols, attn);
    }
}

void attention_1(const float* q, const float* ck, const float* cv, const float* r, const float* sink,
                 const float* relbias, int pos, int lo, int swa, float* attn, void* stream) {
    attention_n(q, ck, cv, r, sink, relbias, pos, 1, swa, attn, stream);
}

// ---------------------------------------------------------------------------------------------------------------
// The output head, and the depth mix (mix_states)
// ---------------------------------------------------------------------------------------------------------------
void head_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, float cap, void* stream) {
    gemv_f32(ggml_type, w, x, y, n_in, n_out, 1, stream);
    softcap(y, n_out, cap, stream);
}

namespace {

/// The host's `mix_states`, exactly: each state rms-normalized (float accumulator, sequential), a per-query score
/// `st . query / sqrt(e)` accumulated in double, a softmax over the depth axis with NO virtual zero sink, and the
/// result `sum_d exp(sc - mx) * st_d / den`.  Thread 0 does every reduction in the host's order; the mixing is one
/// element a thread, and its sum over depth stays sequential.
///
/// `bank` is a DEVICE array of `depth_bank` state pointers (oldest first, as the host's vector is); `cur` is this
/// token's stream.  All of them are [NE][ncols] column-per-token, `query` is [nq][NE], and `res` is [nq][ncols][NE].
__global__ void mix_states_kernel(const float* const* bank, int depth_bank, const float* __restrict__ cur,
                                  const float* __restrict__ query, float* __restrict__ res, int nq, int e, int ncols) {
    const int depth = depth_bank + 1;
    const int k = blockIdx.x, col = blockIdx.y;
    extern __shared__ float sh[];
    // `inv` is [depth] floats; the two double arrays follow it at an 8-byte boundary, which is why the byte offset is
    // rounded up (`depth * 4` rounded to a multiple of 8) and only then divided by 4 to get a float index.
    float* inv = sh;
    const int inv_floats = ((depth * (int) sizeof(float) + 7) / 8) * 2;
    double* ssc = (double*) (sh + inv_floats);
    double* sw = ssc + depth;

    auto state = [&](int d) -> const float* { return (d < depth_bank) ? bank[depth_bank - 1 - d] : cur; };

    if (threadIdx.x == 0) {
        for (int d = 0; d < depth; ++d) {
            const float* s = state(d);
            float ss = 0.0f;                            // the host's float accumulator, in column order
            for (int i = 0; i < e; ++i) ss += s[(size_t) col * e + i] * s[(size_t) col * e + i];
            inv[d] = 1.0f / sqrtf(ss / (float) e + EPS);
        }
        double mx = 0.0;                                // starts at 0 and never shrinks (the host's std::max)
        for (int d = 0; d < depth; ++d) {
            const float* s = state(d);
            const float* qk = query + (size_t) k * e;
            double acc = 0.0;
            for (int i = 0; i < e; ++i) acc += (double) (s[(size_t) col * e + i] * inv[d]) * (double) qk[i];
            ssc[d] = acc / sqrt((double) e);
            if (ssc[d] > mx) mx = ssc[d];
        }
        double den = 0.0;                                // no virtual zero sink on the depth axis
        for (int d = 0; d < depth; ++d) den += exp(ssc[d] - mx);
        for (int d = 0; d < depth; ++d) sw[d] = exp(ssc[d] - mx) / den;
    }
    __syncthreads();

    // the caller's result is column-per-token like every other buffer: `res` is [nq][e][ncols]
    float* out = res + (size_t) k * (size_t) e * (size_t) ncols;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        double acc = 0.0;
        for (int d = 0; d < depth; ++d) acc += sw[d] * (double) (state(d)[(size_t) col * e + i] * inv[d]);
        out[(size_t) col * (size_t) e + i] = (float) acc;
    }
}

}  // namespace

void mix_states(const float* const* bank, int depth_bank, const float* cur, const float* query, float* res, int nq,
                int e, int ncols, void* stream) {
    const int depth = depth_bank + 1;
    const size_t inv_bytes = (size_t) ((depth * (int) sizeof(float) + 7) / 8) * 8;
    const size_t smem = inv_bytes + (size_t) depth * 2 * sizeof(double);
    mix_states_kernel<<<dim3((unsigned) nq, (unsigned) ncols), 256, smem, (cudaStream_t) stream>>>(
        bank, depth_bank, cur, query, res, nq, e, ncols);
}

}  // namespace strata::ink2gpu
