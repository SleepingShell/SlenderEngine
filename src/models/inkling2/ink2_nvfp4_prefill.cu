// MR-7c P8 Step 3: 2-term NVFP4 grouped MoE prefill.
//
// Compiled in its own static target `strata_ink2_fp4` with `12x -> 12xa` CUDA arch rewriting (identical to
// `strata_mmq_w4a4`), so on Blackwell (`sm_120a`) it uses hardware `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`
// Tensor Cores, while on Ada (`sm_89`) and Ampere (`sm_80`/`sm_86`) it compiles cleanly with ZERO `sm_120a` PTX and
// runs exact register-decoded E2M1*UE4M3 -> FP16 on `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.

#include "ink2_nvfp4_prefill.hpp"
#include "ink2_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::ink2gpu::fp4pf {
namespace {

constexpr int kMmaTileM = 64;   // weight rows per block (for fused Gate/Up: 64 gate + 64 up)
constexpr int kMmaTileN = 32;   // token columns per tile

// Compact 36-byte 64-value NVFP4 block (exact same layout as ggml `block_nvfp4` / `ink2_nvfp4.hpp`):
//   d[0..3]: four UE4M3 sub-block scales (16 values each)
//   qs[0..31]: 8 uint32_t words; for sub-block `sub` (0..3), words `2*sub + 0` (`q0`) and `2*sub + 1` (`q1`) hold:
//     q0 byte k (0..3): lo = elem k,     hi = elem k + 8
//     q1 byte k (0..3): lo = elem k + 4, hi = elem k + 12
struct NvFp4Blk {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(NvFp4Blk) == 36, "NvFp4Blk must be 36 bytes");

struct TileTask {
    int32_t expert;
    int32_t row_start;   // starting index in sorted job array [0 .. n_jobs)
    int32_t row_count;   // number of tokens in this tile (1 .. kMmaTileN)
};

// ---------------------------------------------------------------------------------------------------------------
// Portable E2M1 & UE4M3 encode/decode helpers (100% sm_80+ clean, zero sm_120a-only PTX)
// ---------------------------------------------------------------------------------------------------------------

__device__ __constant__ float kE2m1F32[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/// Exact IEEE E4M3 unsigned (0x00..0x7E) -> FP32 (bias 7; max 0x7E = 448.0).
__device__ __forceinline__ float ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 0x7u;
    if (e == 0) return (float) m * 0.001953125f;  // m * 2^-9
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

/// Portable round-to-nearest-even FP32 (>= 0) -> UE4M3 byte (0x00..0x7E, saturating at 448.0).
__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 0x7E;
    const uint32_t bits = __float_as_uint(x);
    const int exp_unbiased = (int) ((bits >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -10) return 0;
    if (exp_unbiased < -6) {
        // Subnormal UE4M3: values k * 2^-9 for k = 0..7, ties-to-even.
        const float scaled = x * 512.0f;
        int q = (int) rintf(scaled);
        if (q <= 0) return 0;
        if (q >= 8) return 0x08;  // 8 * 2^-9 = 2^-6 = e=1, m=0
        return (uint8_t) q;
    }
    // Normal UE4M3: e = exp_unbiased + 7 (1..15), mantissa top 3 bits of 23-bit mantissa with round-to-nearest-even.
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e = (uint32_t) (exp_unbiased + 7);
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t m3 = mant >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++e;
        }
    }
    if (e >= 15u && m3 >= 7u) return 0x7Eu;  // clamp NaN 0x7F -> max finite 0x7E (448.0)
    return (uint8_t) ((e << 3) | m3);
}

/// Portable round-to-nearest-even FP32 -> E2M1 nibble (exact tie-to-even at midpoints 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0).
__device__ __forceinline__ uint32_t f32_to_e2m1(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t c;
    if (a <= 0.25f)      c = 0u;  // 0.0 (even)
    else if (a < 0.75f)  c = 1u;  // 0.5 (odd)
    else if (a <= 1.25f) c = 2u;  // 1.0 (even)
    else if (a < 1.75f)  c = 3u;  // 1.5 (odd)
    else if (a <= 2.5f)  c = 4u;  // 2.0 (even)
    else if (a < 3.5f)   c = 5u;  // 3.0 (odd)
    else if (a <= 5.0f)  c = 6u;  // 4.0 (even)
    else                 c = 7u;  // 6.0 (max)
    return sgn | c;
}

/// Exact E2M1 nibble -> FP16 scaled by UE4M3 factor (used by sm_89 fallback; product is 100% exact in FP16).
__device__ __forceinline__ __half2 e2m1_pair_to_h2(uint32_t byte_val, float scale) {
    const float lo = kE2m1F32[byte_val & 0xFu] * scale;
    const float hi = kE2m1F32[(byte_val >> 4) & 0xFu] * scale;
    return __floats2half2_rn(lo, hi);
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 1: Device-side MoE planner (counts, bounds, tok_idx, tok_w, by_tok, TileTask worklist) — ZERO host syncs
// ---------------------------------------------------------------------------------------------------------------

__global__ void moe_plan_kernel(const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                int ncols, int ids_stride, int32_t* __restrict__ bounds,
                                int32_t* __restrict__ tok_idx, float* __restrict__ tok_w,
                                int32_t* __restrict__ by_tok,
                                TileTask* __restrict__ tasks, int32_t* __restrict__ n_tasks_out) {
    const int tid = threadIdx.x;  // 128 threads = 1 thread per expert
    __shared__ int32_t sh_cnt[NEXP];
    __shared__ int32_t sh_off[NEXP + 1];
    __shared__ int32_t sh_fill[NEXP];
    __shared__ int32_t sh_tile_off[NEXP + 1];

    if (tid < NEXP) sh_cnt[tid] = 0;
    __syncthreads();

    const int n_jobs = ncols * TOPK;
    for (int i = tid; i < n_jobs; i += 128) {
        const int r = i / ncols;
        const int t = i % ncols;
        const int e = ids[(size_t) r * ids_stride + t];
        atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();

    // Prefix sums (128 experts -> fast serial scan on thread 0: < 1 us)
    if (tid == 0) {
        int acc = 0, tacc = 0;
        for (int e = 0; e < NEXP; ++e) {
            sh_off[e] = acc;
            sh_fill[e] = acc;
            bounds[e] = acc;
            acc += sh_cnt[e];
            sh_tile_off[e] = tacc;
            tacc += (sh_cnt[e] + kMmaTileN - 1) / kMmaTileN;
        }
        sh_off[NEXP] = acc;
        bounds[NEXP] = acc;
        sh_tile_off[NEXP] = tacc;
        *n_tasks_out = tacc;
    }
    __syncthreads();

    for (int i = tid; i < n_jobs; i += 128) {
        const int t = i / TOPK;
        const int r = i % TOPK;
        const int e = ids[(size_t) r * ids_stride + t];
        const float w = weights[(size_t) r * ids_stride + t];
        const int slot = atomicAdd(&sh_fill[e], 1);
        tok_idx[slot] = t;
        tok_w[slot] = w;
        by_tok[(size_t) t * TOPK + r] = slot;
    }
    __syncthreads();

    // Emit TileTasks for expert `tid`
    if (tid < NEXP) {
        const int cnt = sh_cnt[tid];
        const int base = sh_off[tid];
        const int toff = sh_tile_off[tid];
        const int ntiles = (cnt + kMmaTileN - 1) / kMmaTileN;
        for (int k = 0; k < ntiles; ++k) {
            TileTask tt;
            tt.expert = tid;
            tt.row_start = base + k * kMmaTileN;
            const int rem = cnt - k * kMmaTileN;
            tt.row_count = rem < kMmaTileN ? rem : kMmaTileN;
            tasks[toff + k] = tt;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 2: 2-term NVFP4 Activation Quantizer (`e2m1_residual`), with optional token gather
// ---------------------------------------------------------------------------------------------------------------
// Grid: n_rows blocks, Block: 128 threads (4 warps).
// Produces TWO NvFp4Blk rows per input row (`q0`, `q1`) and TWO per-row global scales (`gs0`, `gs1`),
// where `x ≈ gs0 * dequant(q0) + gs1 * dequant(q1)`.
__global__ void quantize_2term_kernel(const float* __restrict__ x, const int32_t* __restrict__ gather_tok,
                                      int n_rows, int K,
                                      NvFp4Blk* __restrict__ q0_out, float* __restrict__ gs0_out,
                                      NvFp4Blk* __restrict__ q1_out, float* __restrict__ gs1_out) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int src_row = gather_tok != nullptr ? gather_tok[row] : row;
    const float* xr = x + (size_t) src_row * K;
    const int nb64 = K / 64;
    const int nsub = K / 16;  // 144 for NE=2304, 72 for NFF=1152

    // Pass 1: row amax -> gs0
    __shared__ float sh_wmax[4];
    __shared__ float sh_gs0;
    __shared__ float sh_gs1;
    __shared__ float sh_res[NE];  // max K is NE = 2304 -> 9,216 B smem

    float amax0 = 0.0f;
    const int k4 = K >> 2;
    const float4* x4 = (const float4*) xr;
    for (int i = tid; i < k4; i += 128) {
        const float4 v = x4[i];
        amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int off = 16; off; off >>= 1) amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, off));
    if (lane == 0) sh_wmax[warp] = amax0;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
        sh_gs0 = m * (1.0f / (6.0f * 448.0f));
        gs0_out[row] = sh_gs0;
    }
    __syncthreads();

    const float gs0 = sh_gs0;
    const float inv_gs0 = gs0 > 0.0f ? (1.0f / gs0) : 0.0f;
    NvFp4Blk* b0_row = q0_out + (size_t) row * nb64;

    // Pass 2: quantize Term 0 (1 thread per 16-value sub-block) and compute exact residual into `sh_res`
    float amax1 = 0.0f;
    for (int s = tid; s < nsub; s += 128) {
        const int base = s * 16;
        float vals[16];
        float smax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = xr[base + i];
            vals[i] = v;
            smax = fmaxf(smax, fabsf(v));
        }
        const uint8_t d0_code = f32_to_ue4m3(smax * inv_gs0 * (1.0f / 6.0f));
        const float d0_eff = ue4m3_to_f32(d0_code) * gs0;
        const float inv0 = d0_eff > 0.0f ? (1.0f / d0_eff) : 0.0f;

        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c0 = f32_to_e2m1(vals[k + 0] * inv0);
            const uint32_t c8 = f32_to_e2m1(vals[k + 8] * inv0);
            const uint32_t c4 = f32_to_e2m1(vals[k + 4] * inv0);
            const uint32_t c12 = f32_to_e2m1(vals[k + 12] * inv0);
            w0 |= (c0 | (c8 << 4)) << (8 * k);
            w1 |= (c4 | (c12 << 4)) << (8 * k);

            const float r0 = vals[k + 0] - kE2m1F32[c0] * d0_eff;
            const float r8 = vals[k + 8] - kE2m1F32[c8] * d0_eff;
            const float r4 = vals[k + 4] - kE2m1F32[c4] * d0_eff;
            const float r12 = vals[k + 12] - kE2m1F32[c12] * d0_eff;
            sh_res[base + k + 0] = r0;
            sh_res[base + k + 8] = r8;
            sh_res[base + k + 4] = r4;
            sh_res[base + k + 12] = r12;
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(r0), fabsf(r8)), fmaxf(fabsf(r4), fabsf(r12))));
        }
        const int blk = s >> 2;
        const int sub = s & 3;
        b0_row[blk].d[sub] = d0_code;
        uint32_t* q32 = (uint32_t*) b0_row[blk].qs;
        q32[2 * sub + 0] = w0;
        q32[2 * sub + 1] = w1;
    }

    for (int off = 16; off; off >>= 1) amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, off));
    if (lane == 0) sh_wmax[warp] = amax1;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
        sh_gs1 = m * (1.0f / (6.0f * 448.0f));
        gs1_out[row] = sh_gs1;
    }
    __syncthreads();

    // Pass 3: quantize Term 1 (the residual) from `sh_res`
    const float gs1 = sh_gs1;
    const float inv_gs1 = gs1 > 0.0f ? (1.0f / gs1) : 0.0f;
    NvFp4Blk* b1_row = q1_out + (size_t) row * nb64;

    for (int s = tid; s < nsub; s += 128) {
        const int base = s * 16;
        float vals[16];
        float smax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = sh_res[base + i];
            vals[i] = v;
            smax = fmaxf(smax, fabsf(v));
        }
        const uint8_t d1_code = f32_to_ue4m3(smax * inv_gs1 * (1.0f / 6.0f));
        const float d1_eff = ue4m3_to_f32(d1_code) * gs1;
        const float inv1 = d1_eff > 0.0f ? (1.0f / d1_eff) : 0.0f;

        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c0 = f32_to_e2m1(vals[k + 0] * inv1);
            const uint32_t c8 = f32_to_e2m1(vals[k + 8] * inv1);
            const uint32_t c4 = f32_to_e2m1(vals[k + 4] * inv1);
            const uint32_t c12 = f32_to_e2m1(vals[k + 12] * inv1);
            w0 |= (c0 | (c8 << 4)) << (8 * k);
            w1 |= (c4 | (c12 << 4)) << (8 * k);
        }
        const int blk = s >> 2;
        const int sub = s & 3;
        b1_row[blk].d[sub] = d1_code;
        uint32_t* q32 = (uint32_t*) b1_row[blk].qs;
        q32[2 * sub + 0] = w0;
        q32[2 * sub + 1] = w1;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MMA tile primitives: Blackwell `mxf4nvf4` (sm_120a) and Ada/Ampere `mma.f16` (sm_80+/sm_89)
// ---------------------------------------------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void mma_nvfp4_k64(float (&d)[4],
                                              const uint32_t (&a)[4], const uint32_t (&b)[2],
                                              uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}
#endif

__device__ __forceinline__ void mma_f16_k16(float (&d)[4],
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

/// Compute `D[16x8] += A[16x64 NVFP4] * B[8x64 NVFP4]^T` from shared memory rows:
///   A_qs[row][0..7] (uint32_t), A_sc[row] (uint32_t = 4 UE4M3 bytes)
///   B_qs[col][0..7] (uint32_t), B_sc[col] (uint32_t = 4 UE4M3 bytes)
template <bool UseFp4Tc>
__device__ __forceinline__ void tile_mma_k64(float (&c)[4],
                                             const uint32_t (*a_qs)[8], const uint32_t* a_sc, int a_row0,
                                             const uint32_t (*b_qs)[8], const uint32_t* b_sc, int b_row0,
                                             int lane) {
    const int group = lane >> 2;  // 0..7
    const int tid4 = lane & 3;    // 0..3
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (UseFp4Tc) {
        uint32_t a[4];
        a[0] = a_qs[a_row0 + group + 0][tid4 + 0];
        a[1] = a_qs[a_row0 + group + 8][tid4 + 0];
        a[2] = a_qs[a_row0 + group + 0][tid4 + 4];
        a[3] = a_qs[a_row0 + group + 8][tid4 + 4];
        uint32_t b[2];
        b[0] = b_qs[b_row0 + group][tid4 + 0];
        b[1] = b_qs[b_row0 + group][tid4 + 4];
        const uint32_t sfa = a_sc[a_row0 + group + ((lane & 1) << 3)];
        const uint32_t sfb = b_sc[b_row0 + group];
        mma_nvfp4_k64(c, a, b, sfa, sfb);
        return;
    }
#endif
    // Portable sm_80+/sm_89 exact FP16 Tensor Core fallback (4 sub-blocks of 16 K each).
    const uint32_t sa0_all = a_sc[a_row0 + group + 0];
    const uint32_t sa1_all = a_sc[a_row0 + group + 8];
    const uint32_t sb_all  = b_sc[b_row0 + group];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const float sa0 = ue4m3_to_f32((uint8_t) ((sa0_all >> (8 * sub)) & 0xFFu));
        const float sa1 = ue4m3_to_f32((uint8_t) ((sa1_all >> (8 * sub)) & 0xFFu));
        const float sb  = ue4m3_to_f32((uint8_t) ((sb_all  >> (8 * sub)) & 0xFFu));
        const uint32_t shift = (uint32_t) (8 * tid4);
        const uint32_t aq0_lo = (a_qs[a_row0 + group + 0][2 * sub + 0] >> shift) & 0xFFu;
        const uint32_t aq0_hi = (a_qs[a_row0 + group + 0][2 * sub + 1] >> shift) & 0xFFu;
        const uint32_t aq1_lo = (a_qs[a_row0 + group + 8][2 * sub + 0] >> shift) & 0xFFu;
        const uint32_t aq1_hi = (a_qs[a_row0 + group + 8][2 * sub + 1] >> shift) & 0xFFu;
        const uint32_t bq_lo  = (b_qs[b_row0 + group][2 * sub + 0] >> shift) & 0xFFu;
        const uint32_t bq_hi  = (b_qs[b_row0 + group][2 * sub + 1] >> shift) & 0xFFu;

        const __half2 h_a0 = e2m1_pair_to_h2(aq0_lo, sa0);
        const __half2 h_a1 = e2m1_pair_to_h2(aq1_lo, sa1);
        const __half2 h_a2 = e2m1_pair_to_h2(aq0_hi, sa0);
        const __half2 h_a3 = e2m1_pair_to_h2(aq1_hi, sa1);
        const __half2 h_b0 = e2m1_pair_to_h2(bq_lo, sb);
        const __half2 h_b1 = e2m1_pair_to_h2(bq_hi, sb);
        mma_f16_k16(c,
                    *reinterpret_cast<const uint32_t*>(&h_a0),
                    *reinterpret_cast<const uint32_t*>(&h_a1),
                    *reinterpret_cast<const uint32_t*>(&h_a2),
                    *reinterpret_cast<const uint32_t*>(&h_a3),
                    *reinterpret_cast<const uint32_t*>(&h_b0),
                    *reinterpret_cast<const uint32_t*>(&h_b1));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 3: Grouped 2-term NVFP4 Gate/Up + fused Situ -> H_f32[n_jobs][NFF]
// ---------------------------------------------------------------------------------------------------------------
// Grid: dim3(NFF / 64, max_tasks).  Block: 128 threads (4 warps: 2x2 over 64 rows x 32 tokens).
// Loads W_gate[64x64] and W_up[64x64] ONCE per K-step and multiplies against BOTH X0[32x64] and X1[32x64].
template <bool UseFp4Tc>
__global__ void nvfp4_grouped_gu_situ_kernel(const uint8_t* __restrict__ gu_w, size_t gu_stride,
                                             const uint8_t* const* __restrict__ gu_ptrs,
                                             const float* __restrict__ s_gu,
                                             const TileTask* __restrict__ tasks,
                                             const int32_t* __restrict__ n_tasks_d,
                                             const NvFp4Blk* __restrict__ x0, const float* __restrict__ gs0,
                                             const NvFp4Blk* __restrict__ x1, const float* __restrict__ gs1,
                                             float* __restrict__ h_out) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tasks_d) return;
    const TileTask task = tasks[tidx];
    const int ex = task.expert;
    const int m_block = blockIdx.x * kMmaTileM;  // 0, 64, ..., NFF - 64
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1;  // 0..1 (32 rows each)
    const int wn = warp & 1;   // 0..1 (16 cols each)

    const uint8_t* base = gu_ptrs != nullptr ? gu_ptrs[ex] : (gu_w + (size_t) ex * gu_stride);
    constexpr int kNb = NE / 64;  // 36
    const size_t row_bytes = (size_t) kNb * 36;

    __shared__ uint32_t sh_wg_qs[kMmaTileM][8];
    __shared__ uint32_t sh_wg_sc[kMmaTileM];
    __shared__ uint32_t sh_wu_qs[kMmaTileM][8];
    __shared__ uint32_t sh_wu_sc[kMmaTileM];
    __shared__ uint32_t sh_x0_qs[kMmaTileN][8];
    __shared__ uint32_t sh_x0_sc[kMmaTileN];
    __shared__ uint32_t sh_x1_qs[kMmaTileN][8];
    __shared__ uint32_t sh_x1_sc[kMmaTileN];
    __shared__ float sh_gs0[kMmaTileN];
    __shared__ float sh_gs1[kMmaTileN];

    if (tid < kMmaTileN) {
        if (tid < task.row_count) {
            sh_gs0[tid] = gs0[task.row_start + tid];
            sh_gs1[tid] = gs1[task.row_start + tid];
        } else {
            sh_gs0[tid] = 0.0f;
            sh_gs1[tid] = 0.0f;
        }
    }

    float cg0[2][2][4] = {};
    float cg1[2][2][4] = {};
    float cu0[2][2][4] = {};
    float cu1[2][2][4] = {};

    for (int kb = 0; kb < kNb; ++kb) {
        // Load 64 gate rows + 64 up rows (128 threads -> 1 row per thread!)
        if (tid < kMmaTileM) {
            const NvFp4Blk* bg = (const NvFp4Blk*) (base + (size_t) (m_block + tid) * row_bytes) + kb;
            sh_wg_sc[tid] = *reinterpret_cast<const uint32_t*>(bg->d);
            const uint32_t* qs = reinterpret_cast<const uint32_t*>(bg->qs);
#pragma unroll
            for (int w = 0; w < 8; ++w) sh_wg_qs[tid][w] = qs[w];
        } else {
            const int r = tid - kMmaTileM;
            const NvFp4Blk* bu = (const NvFp4Blk*) (base + (size_t) (NFF + m_block + r) * row_bytes) + kb;
            sh_wu_sc[r] = *reinterpret_cast<const uint32_t*>(bu->d);
            const uint32_t* qs = reinterpret_cast<const uint32_t*>(bu->qs);
#pragma unroll
            for (int w = 0; w < 8; ++w) sh_wu_qs[r][w] = qs[w];
        }

        // Load 32 token rows of X0 and X1 (threads 0..31 -> X0, threads 32..63 -> X1)
        if (tid < kMmaTileN) {
            if (tid < task.row_count) {
                const NvFp4Blk* bx = x0 + (size_t) (task.row_start + tid) * kNb + kb;
                sh_x0_sc[tid] = *reinterpret_cast<const uint32_t*>(bx->d);
                const uint32_t* qs = reinterpret_cast<const uint32_t*>(bx->qs);
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_x0_qs[tid][w] = qs[w];
            } else {
                sh_x0_sc[tid] = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_x0_qs[tid][w] = 0u;
            }
        } else if (tid < 2 * kMmaTileN) {
            const int c = tid - kMmaTileN;
            if (c < task.row_count) {
                const NvFp4Blk* bx = x1 + (size_t) (task.row_start + c) * kNb + kb;
                sh_x1_sc[c] = *reinterpret_cast<const uint32_t*>(bx->d);
                const uint32_t* qs = reinterpret_cast<const uint32_t*>(bx->qs);
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_x1_qs[c][w] = qs[w];
            } else {
                sh_x1_sc[c] = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_x1_qs[c][w] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mr = wm * 32 + mi * 16;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int nr = wn * 16 + ni * 8;
                tile_mma_k64<UseFp4Tc>(cg0[mi][ni], sh_wg_qs, sh_wg_sc, mr, sh_x0_qs, sh_x0_sc, nr, lane);
                tile_mma_k64<UseFp4Tc>(cg1[mi][ni], sh_wg_qs, sh_wg_sc, mr, sh_x1_qs, sh_x1_sc, nr, lane);
                tile_mma_k64<UseFp4Tc>(cu0[mi][ni], sh_wu_qs, sh_wu_sc, mr, sh_x0_qs, sh_x0_sc, nr, lane);
                tile_mma_k64<UseFp4Tc>(cu1[mi][ni], sh_wu_qs, sh_wu_sc, mr, sh_x1_qs, sh_x1_sc, nr, lane);
            }
        }
        __syncthreads();
    }

    // Epilogue: scale by `s_gu * (gs0 * c0 + gs1 * c1)`, apply Situ, store directly to `h_out[job][NFF]`
    const float sw = s_gu != nullptr ? s_gu[ex] : 1.0f;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_block + wm * 32 + mi * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = wn * 16 + ni * 8 + 2 * tid4;
            const int c1 = c0 + 1;
            if (c0 < task.row_count) {
                const float g0 = sh_gs0[c0], g1 = sh_gs1[c0];
                {
                    const float gv = sw * (g0 * cg0[mi][ni][0] + g1 * cg1[mi][ni][0]);
                    const float uv = sw * (g0 * cu0[mi][ni][0] + g1 * cu1[mi][ni][0]);
                    h_out[(size_t) (task.row_start + c0) * NFF + r0] =
                        SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) * (SITU_LB * tanhf(uv / SITU_LB));
                }
                {
                    const float gv = sw * (g0 * cg0[mi][ni][2] + g1 * cg1[mi][ni][2]);
                    const float uv = sw * (g0 * cu0[mi][ni][2] + g1 * cu1[mi][ni][2]);
                    h_out[(size_t) (task.row_start + c0) * NFF + r1] =
                        SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) * (SITU_LB * tanhf(uv / SITU_LB));
                }
            }
            if (c1 < task.row_count) {
                const float g0 = sh_gs0[c1], g1 = sh_gs1[c1];
                {
                    const float gv = sw * (g0 * cg0[mi][ni][1] + g1 * cg1[mi][ni][1]);
                    const float uv = sw * (g0 * cu0[mi][ni][1] + g1 * cu1[mi][ni][1]);
                    h_out[(size_t) (task.row_start + c1) * NFF + r0] =
                        SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) * (SITU_LB * tanhf(uv / SITU_LB));
                }
                {
                    const float gv = sw * (g0 * cg0[mi][ni][3] + g1 * cg1[mi][ni][3]);
                    const float uv = sw * (g0 * cu0[mi][ni][3] + g1 * cu1[mi][ni][3]);
                    h_out[(size_t) (task.row_start + c1) * NFF + r1] =
                        SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) * (SITU_LB * tanhf(uv / SITU_LB));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 4: Grouped 2-term NVFP4 Down -> parts[n_jobs][NE]
// ---------------------------------------------------------------------------------------------------------------
// Grid: dim3(NE / 64, max_tasks).  Block: 128 threads (4 warps: 2x2 over 64 rows x 32 tokens).
template <bool UseFp4Tc>
__global__ void nvfp4_grouped_down_kernel(const uint8_t* __restrict__ dn_w, size_t dn_stride,
                                          const uint8_t* const* __restrict__ dn_ptrs,
                                          const float* __restrict__ s_dn,
                                          const TileTask* __restrict__ tasks,
                                          const int32_t* __restrict__ n_tasks_d,
                                          const NvFp4Blk* __restrict__ h0, const float* __restrict__ hgs0,
                                          const NvFp4Blk* __restrict__ h1, const float* __restrict__ hgs1,
                                          float* __restrict__ d_out) {
    const int tidx = blockIdx.y;
    if (tidx >= *n_tasks_d) return;
    const TileTask task = tasks[tidx];
    const int ex = task.expert;
    const int m_block = blockIdx.x * kMmaTileM;  // 0, 64, ..., NE - 64
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    const uint8_t* base = dn_ptrs != nullptr ? dn_ptrs[ex] : (dn_w + (size_t) ex * dn_stride);
    constexpr int kNb = NFF / 64;  // 18
    const size_t row_bytes = (size_t) kNb * 36;

    __shared__ uint32_t sh_w_qs[kMmaTileM][8];
    __shared__ uint32_t sh_w_sc[kMmaTileM];
    __shared__ uint32_t sh_h0_qs[kMmaTileN][8];
    __shared__ uint32_t sh_h0_sc[kMmaTileN];
    __shared__ uint32_t sh_h1_qs[kMmaTileN][8];
    __shared__ uint32_t sh_h1_sc[kMmaTileN];
    __shared__ float sh_gs0[kMmaTileN];
    __shared__ float sh_gs1[kMmaTileN];

    if (tid < kMmaTileN) {
        if (tid < task.row_count) {
            sh_gs0[tid] = hgs0[task.row_start + tid];
            sh_gs1[tid] = hgs1[task.row_start + tid];
        } else {
            sh_gs0[tid] = 0.0f;
            sh_gs1[tid] = 0.0f;
        }
    }

    float c0[2][2][4] = {};
    float c1[2][2][4] = {};

    for (int kb = 0; kb < kNb; ++kb) {
        // Threads 0..63 load 64 down weight rows; threads 64..95 load H0; threads 96..127 load H1 (all 128 busy!)
        if (tid < kMmaTileM) {
            const NvFp4Blk* bw = (const NvFp4Blk*) (base + (size_t) (m_block + tid) * row_bytes) + kb;
            sh_w_sc[tid] = *reinterpret_cast<const uint32_t*>(bw->d);
            const uint32_t* qs = reinterpret_cast<const uint32_t*>(bw->qs);
#pragma unroll
            for (int w = 0; w < 8; ++w) sh_w_qs[tid][w] = qs[w];
        } else if (tid < kMmaTileM + kMmaTileN) {
            const int c = tid - kMmaTileM;
            if (c < task.row_count) {
                const NvFp4Blk* bh = h0 + (size_t) (task.row_start + c) * kNb + kb;
                sh_h0_sc[c] = *reinterpret_cast<const uint32_t*>(bh->d);
                const uint32_t* qs = reinterpret_cast<const uint32_t*>(bh->qs);
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_h0_qs[c][w] = qs[w];
            } else {
                sh_h0_sc[c] = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_h0_qs[c][w] = 0u;
            }
        } else {
            const int c = tid - (kMmaTileM + kMmaTileN);
            if (c < task.row_count) {
                const NvFp4Blk* bh = h1 + (size_t) (task.row_start + c) * kNb + kb;
                sh_h1_sc[c] = *reinterpret_cast<const uint32_t*>(bh->d);
                const uint32_t* qs = reinterpret_cast<const uint32_t*>(bh->qs);
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_h1_qs[c][w] = qs[w];
            } else {
                sh_h1_sc[c] = 0u;
#pragma unroll
                for (int w = 0; w < 8; ++w) sh_h1_qs[c][w] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int mr = wm * 32 + mi * 16;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int nr = wn * 16 + ni * 8;
                tile_mma_k64<UseFp4Tc>(c0[mi][ni], sh_w_qs, sh_w_sc, mr, sh_h0_qs, sh_h0_sc, nr, lane);
                tile_mma_k64<UseFp4Tc>(c1[mi][ni], sh_w_qs, sh_w_sc, mr, sh_h1_qs, sh_h1_sc, nr, lane);
            }
        }
        __syncthreads();
    }

    const float sw = s_dn != nullptr ? s_dn[ex] : 1.0f;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_block + wm * 32 + mi * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col0 = wn * 16 + ni * 8 + 2 * tid4;
            const int col1 = col0 + 1;
            if (col0 < task.row_count) {
                const float g0 = sh_gs0[col0], g1 = sh_gs1[col0];
                d_out[(size_t) (task.row_start + col0) * NE + r0] = sw * (g0 * c0[mi][ni][0] + g1 * c1[mi][ni][0]);
                d_out[(size_t) (task.row_start + col0) * NE + r1] = sw * (g0 * c0[mi][ni][2] + g1 * c1[mi][ni][2]);
            }
            if (col1 < task.row_count) {
                const float g0 = sh_gs0[col1], g1 = sh_gs1[col1];
                d_out[(size_t) (task.row_start + col1) * NE + r0] = sw * (g0 * c0[mi][ni][1] + g1 * c1[mi][ni][1]);
                d_out[(size_t) (task.row_start + col1) * NE + r1] = sw * (g0 * c0[mi][ni][3] + g1 * c1[mi][ni][3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel 5: Deterministic rank-order weighted combine (`out[tok][o] = sum_{r=0..TOPK-1} parts[by_tok[tok,r]][o] * w`)
// ---------------------------------------------------------------------------------------------------------------
__global__ void combine_rank_order_kernel(const float* __restrict__ parts, const float* __restrict__ tok_w,
                                          const int32_t* __restrict__ by_tok, float* __restrict__ out,
                                          int ncols, int ne) {
    const int tok = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= ncols || i >= ne) return;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < TOPK; ++r) {
        const int slot = by_tok[(size_t) tok * TOPK + r];
        acc += parts[(size_t) slot * ne + i] * tok_w[slot];
    }
    out[(size_t) tok * ne + i] = acc;
}

__global__ void fp4_tc_probe_kernel(int* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    *out = 1;
#else
    *out = 0;
#endif
}

size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

}  // namespace

bool fp4_tc_available() {
    static int cached = -1;
    if (cached >= 0) return cached == 1;
    int* d = nullptr;
    int h = 0;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) {
        (void) cudaGetLastError();
        cached = 0;
        return false;
    }
    fp4_tc_probe_kernel<<<1, 1>>>(d);
    const bool ok = cudaGetLastError() == cudaSuccess &&
                    cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
    (void) cudaGetLastError();
    cudaFree(d);
    cached = (ok && h == 1) ? 1 : 0;
    return cached == 1;
}

size_t scratch_bytes(int max_ncols) {
    const size_t n_jobs = (size_t) max_ncols * TOPK;
    const size_t max_tasks = (size_t) NEXP + (n_jobs + kMmaTileN - 1) / kMmaTileN;
    size_t off = 0;
    off = align256(off + (size_t) (NEXP + 1) * sizeof(int32_t));      // bounds
    off = align256(off + n_jobs * sizeof(int32_t));                  // tok_idx
    off = align256(off + n_jobs * sizeof(float));                    // tok_w
    off = align256(off + n_jobs * sizeof(int32_t));                  // by_tok
    off = align256(off + max_tasks * sizeof(TileTask));              // tasks
    off = align256(off + sizeof(int32_t));                           // n_tasks
    off = align256(off + n_jobs * (NE / 64) * sizeof(NvFp4Blk));     // q0
    off = align256(off + n_jobs * (NE / 64) * sizeof(NvFp4Blk));     // q1
    off = align256(off + n_jobs * sizeof(float));                    // gs0
    off = align256(off + n_jobs * sizeof(float));                    // gs1
    off = align256(off + n_jobs * NFF * sizeof(float));              // h_f32
    return off;
}

void quantize_2term_f32(const float* x, const int32_t* gather_tok, int n_rows, int K,
                        void* q0_out, float* gs0_out, void* q1_out, float* gs1_out, void* stream) {
    if (n_rows <= 0) return;
    quantize_2term_kernel<<<(unsigned) n_rows, 128, 0, (cudaStream_t) stream>>>(
        x, gather_tok, n_rows, K, (NvFp4Blk*) q0_out, gs0_out, (NvFp4Blk*) q1_out, gs1_out);
}

void moe_2term_grouped(const void* gu_w, size_t gu_stride, const uint8_t* const* gu_ptrs,
                       const void* dn_w, size_t dn_stride, const uint8_t* const* dn_ptrs,
                       const float* s_gu, const float* s_dn,
                       const int32_t* ids, const float* weights,
                       const float* x, float* out,
                       float* parts_buf, void* scratch, size_t scratch_sz,
                       int ncols, void* stream, bool force_f16_fallback,
                       int ids_stride) {
    if (ncols <= 0) return;
    if (ids_stride <= 0) ids_stride = ncols;
    const size_t need = scratch_bytes(ncols);
    if (scratch == nullptr || scratch_sz < need) {
        std::fprintf(stderr, "ink2: fp4pf::moe_2term_grouped scratch too small (%zu < %zu for ncols=%d)\n",
                     scratch_sz, need, ncols);
        std::exit(1);
    }
    const int n_jobs = ncols * TOPK;
    const int max_tasks = NEXP + (n_jobs + kMmaTileN - 1) / kMmaTileN;
    uint8_t* p = (uint8_t*) scratch;
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        void* r = p + off;
        off = align256(off + bytes);
        return r;
    };
    int32_t* bounds   = (int32_t*)  take((size_t) (NEXP + 1) * sizeof(int32_t));
    int32_t* tok_idx  = (int32_t*)  take((size_t) n_jobs * sizeof(int32_t));
    float*   tok_w    = (float*)    take((size_t) n_jobs * sizeof(float));
    int32_t* by_tok   = (int32_t*)  take((size_t) n_jobs * sizeof(int32_t));
    TileTask* tasks   = (TileTask*) take((size_t) max_tasks * sizeof(TileTask));
    int32_t* n_tasks  = (int32_t*)  take(sizeof(int32_t));
    NvFp4Blk* q0      = (NvFp4Blk*) take((size_t) n_jobs * (NE / 64) * sizeof(NvFp4Blk));
    NvFp4Blk* q1      = (NvFp4Blk*) take((size_t) n_jobs * (NE / 64) * sizeof(NvFp4Blk));
    float*   gs0      = (float*)    take((size_t) n_jobs * sizeof(float));
    float*   gs1      = (float*)    take((size_t) n_jobs * sizeof(float));
    float*   h_f32    = (float*)    take((size_t) n_jobs * NFF * sizeof(float));

    cudaStream_t s = (cudaStream_t) stream;
    const bool use_fp4 = !force_f16_fallback && fp4_tc_available();

    // 1. Device-side bucketing + tile worklist
    moe_plan_kernel<<<1, 128, 0, s>>>(ids, weights, ncols, ids_stride, bounds, tok_idx, tok_w, by_tok, tasks, n_tasks);
    // 2. Gather x + 2-term NVFP4 quantize
    quantize_2term_kernel<<<(unsigned) n_jobs, 128, 0, s>>>(x, tok_idx, n_jobs, NE, q0, gs0, q1, gs1);
    // 3. Grouped 2-term Gate/Up + Situ
    const dim3 gu_grid((unsigned) (NFF / kMmaTileM), (unsigned) max_tasks);
    if (use_fp4) {
        nvfp4_grouped_gu_situ_kernel<true><<<gu_grid, 128, 0, s>>>(
            (const uint8_t*) gu_w, gu_stride, gu_ptrs, s_gu, tasks, n_tasks, q0, gs0, q1, gs1, h_f32);
    } else {
        nvfp4_grouped_gu_situ_kernel<false><<<gu_grid, 128, 0, s>>>(
            (const uint8_t*) gu_w, gu_stride, gu_ptrs, s_gu, tasks, n_tasks, q0, gs0, q1, gs1, h_f32);
    }
    // 4. 2-term NVFP4 quantize of Situ output `h_f32` (reuses `q0, q1, gs0, gs1`)
    quantize_2term_kernel<<<(unsigned) n_jobs, 128, 0, s>>>(h_f32, nullptr, n_jobs, NFF, q0, gs0, q1, gs1);
    // 5. Grouped 2-term Down -> `parts_buf`
    const dim3 dn_grid((unsigned) (NE / kMmaTileM), (unsigned) max_tasks);
    if (use_fp4) {
        nvfp4_grouped_down_kernel<true><<<dn_grid, 128, 0, s>>>(
            (const uint8_t*) dn_w, dn_stride, dn_ptrs, s_dn, tasks, n_tasks, q0, gs0, q1, gs1, parts_buf);
    } else {
        nvfp4_grouped_down_kernel<false><<<dn_grid, 128, 0, s>>>(
            (const uint8_t*) dn_w, dn_stride, dn_ptrs, s_dn, tasks, n_tasks, q0, gs0, q1, gs1, parts_buf);
    }
    // 6. Deterministic rank-order combine -> `out`
    combine_rank_order_kernel<<<dim3((unsigned) ((NE + 255) / 256), (unsigned) ncols), 256, 0, s>>>(
        parts_buf, tok_w, by_tok, out, ncols, NE);
}

}  // namespace strata::ink2gpu::fp4pf
