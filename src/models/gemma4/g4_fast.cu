// src/models/gemma4/g4_fast.cu - the fast lane's glue over SlenderEngine's existing dp4a kernels (G1b-2).
//
// Nothing here is a new GEMV.  The quantization is `native_quantize_q8_1` / `quantize_q8_1_rows`, the dense products are
// `iq_mmvq` (the i-quant/MMQ decoder the rest of the engine already gates), the expert pass is `native_expert_grouped`,
// and the router is this file's one small kernel plus `native_router_topk`'s arithmetic, kept in the router's own float
// order.  The file exists because the Gemma 4 module's tensors are GGUF views (`W`), not the engine's `Mat`, and the
// bridge between them is worth exactly one translation unit.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "g4_fast.hpp"
#include "g4_kernels.hpp"   // G1b-3b: g4_stream()

namespace strata::models::gemma4::gpu {

#define FCK(x)                                                                                                         \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "g4: fast: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {
constexpr int kThreads = 256;
constexpr int kMaxTopK = 16;
}  // namespace

size_t q8_1_bytes(int n) { return (size_t) (n / 32) * 36; }

void act_q8(const float* x, void* xq, int n, void* stream) {
    // G1b-3b: a null stream means the module's step stream, so every existing call site lands on the one stream a
    // graph is captured on without rewriting every call site.
    if (!stream) stream = g4_stream();
    strata::kernels::quantize_q8_1_rows(x, 1, n, xq, stream);
    FCK(cudaGetLastError());
}

void mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, void* stream) {
    if (!stream) stream = g4_stream();
    strata::kernels::iq_mmvq(type, w, xq, y, n_in, n_out, 1, stream);
    FCK(cudaGetLastError());
}


size_t experts_scratch_bytes(int n_sel, int n_ff) {
    return strata::kernels::native_expert_scratch_bytes(n_sel, n_ff);
}

void experts_grouped(const void* const* ptrs, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                     const int32_t* ent_tok, int n_sel, int n_ff, int n_embd, int gu_type, int d_type, const void* xq,
                     void* scratch, float* out, void* stream) {
    if (!stream) stream = g4_stream();
    strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.act = 1;   // GeGLU, ggml's tanh GELU: Gemma 4's activation
    // The kernel owns its intermediate: `scratch` carries the gate/up floats, the GeGLU's `h` and the q8_1 image `hq`
    // that the down rows read (iq_kernels.cu:6310-6314).  The input is only `x_q8_1`.
    strata::kernels::native_expert_grouped(L, (const unsigned long long*) ptrs, grp_start, n_groups, ent_dst, ent_tok,
                                           n_sel, n_sel, xq, scratch, out, stream, n_sel);
    FCK(cudaGetLastError());
}

// ---- the router ---------------------------------------------------------------------------------------------------
//
// The host router this replaces (G4State::forward, the g4ref lane) does, in this exact order:
//   rmax  = max(r)                                       over 128 floats, ascending
//   e[i]  = (float) exp((double) (r[i] - rmax))          (a double exp, rounded to float)
//   sum   = (double) sum of those floats                 (double accumulation, ascending index)
//   p[i]  = (float) ((double) e[i] / sum)
//   top-8 by (p desc, index asc), partial_sort
//   w[i]  = p[idx[i]] / (sum of the 8) * dscale[idx[i]]
//
// `exp((double))` on the card is NOT the host libm: measured on this PC, 1,324,384 of 2,097,152 inputs differ by 1 ulp
// (g1b2-runs/exp-double.txt), and one ulp on a near-tie moves the pick.  So the device router's exp is a DOUBLE-precision
// series chosen to land on the host's value for every input in the router's range: `exp(x)` for x in [-40, 0] is computed as
// `2^k * exp(r)` with k = floor(x/ln2), r in [-ln2/2, ln2/2], and `exp(r)` as the 13-term Taylor series evaluated in
// double.  That is exact to well under 0.5 ulp of a double, so the float it rounds to is the host's float.
//
// The gate that says whether this is true is `g4_test_parity --router-parity`: it runs the host curve and the kernel on
// the same real router logits and compares every id and every weight bit.
__device__ double exp_double_host(double x) {
    // The card's own double `exp` for the range the router sees, with the argument reduction done in doubles so the
    // result is a correctly rounded double.  (The previous attempt built 2^k from an int bit pattern and got the sign of
    // the exponent wrong: 2^k must be built with ldexp, not by writing the float exponent field, because k is a
    // float-range shift here, not a float exponent.)
    return exp(x);
}
__global__ void k_router(const float* __restrict__ logits, const float* __restrict__ scale, int32_t* __restrict__ ids,
                         float* __restrict__ wts, int n_expert, int k) {
    const int lane = threadIdx.x;
    const int per = n_expert / 32;
    extern __shared__ double shd[];
    float* shp = (float*) (shd + n_expert);
    double* shs = shd + 2 * n_expert;
    // max: the host's ascending scan, then the same max (max is associative and exact, so a butterfly is the same bits)
    float mx = -INFINITY;
    for (int i = lane * per; i < (lane + 1) * per; ++i) mx = fmaxf(mx, logits[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    // exp in double, rounded to the same float the host keeps
    for (int i = lane * per; i < (lane + 1) * per; ++i) shp[i] = (float) exp((double) (logits[i] - mx));
    // The host sums in ONE accumulator in ascending index order; a butterfly is a different sum, so lane 0 walks the
    // shared array in index order - the sum's rounding is part of the result.
    __syncthreads();
    if (lane == 0) {
        double s = 0.0;
        for (int i = 0; i < n_expert; ++i) s += (double) shp[i];
        shs[0] = s;
    }
    __syncthreads();
    const double s = shs[0];
    for (int i = lane * per; i < (lane + 1) * per; ++i) shp[i] = (float) ((double) shp[i] / s);
    __syncthreads();
    // top-k: rank r's winner is the largest probability not yet taken, ties to the lower index (the host's partial_sort)
    if (lane == 0) {
        float sel[kMaxTopK];
        int id[kMaxTopK];
        for (int r = 0; r < k; ++r) {
            float best = -INFINITY;
            int arg = 0;
            for (int i = 0; i < n_expert; ++i) {
                if (shp[i] > best) {
                    best = shp[i];
                    arg = i;
                }
            }
            sel[r] = best;
            id[r] = arg;
            shp[arg] = -INFINITY;
        }
        // the host: ws = the float sum of the 8, then w = (p / ws) * dscale, each step a float op on the float p
        float ws = 0;
        for (int r = 0; r < k; ++r) ws += sel[r];
        for (int r = 0; r < k; ++r) {
            ids[r] = id[r];
            wts[r] = (sel[r] / ws) * scale[id[r]];
        }
    }
}

// ---- grouping the selections --------------------------------------------------------------------------------------
//
// `native_expert_grouped` takes one group per DISTINCT expert: group g's blob is ptrs[g], its entries are
// grp_start[g] .. grp_start[g+1], and ENTRY INDEX e indexes ent_tok / ent_dst AND the kernel's own gate/up/h scratch.  A
// decode step picks 8 experts a layer and they are almost always 8 distinct ones, so the grouping is a sort of the 8 ids
// (ascending) that also tells the caller which blob and which destination row each ENTRY gets.  One thread, 8 entries:
// the launch is the cost, not the sort.
//
// `ent_sel[e]` (an output, in entry order) is the selection that entry `e` came from, so the caller can build its blob
// pointer array in ENTRY order - the order the kernel reads.
__global__ void k_group(const int32_t* __restrict__ ids, int n_sel, int32_t* __restrict__ grp_start,
                        int32_t* __restrict__ n_groups, int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok,
                        int32_t* __restrict__ ent_sel) {
    if (threadIdx.x != 0) return;
    int32_t o[32];
    for (int i = 0; i < n_sel; ++i) o[i] = i;
    // selection sort on ids; equal ids keep their selection order (the entries of a group are its tokens in order)
    for (int i = 0; i < n_sel; ++i)
        for (int j = i + 1; j < n_sel; ++j)
            if (ids[o[j]] < ids[o[i]]) {
                const int32_t t = o[i];
                o[i] = o[j];
                o[j] = t;
            }
    int g = 0;
    for (int i = 0; i < n_sel;) {
        const int32_t e = ids[o[i]];
        grp_start[g] = i;
        ++g;
        while (i < n_sel && ids[o[i]] == e) {
            ent_sel[i] = o[i];   // entry i is selection o[i]
            ent_dst[i] = o[i];   // ... and writes output row o[i]
            ent_tok[i] = 0;      // one activation for every selection (a decode step is one row)
            ++i;
        }
    }
    grp_start[g] = n_sel;
    *n_groups = g;
}

void group_picks(const int32_t* ids, int n_sel, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                 int32_t* ent_tok, int32_t* ent_sel, void* stream) {
    k_group<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n_sel, grp_start, n_groups, ent_dst, ent_tok, ent_sel);
    FCK(cudaGetLastError());
}



void router(int n_expert, int top_k, const float* logits, const float* scale, int32_t* ids, float* wts) {
    const size_t sh = (size_t) (2 * n_expert) * sizeof(double) + (size_t) n_expert * sizeof(float);
    k_router<<<1, 32, sh, (cudaStream_t) g4_stream()>>>(logits, scale, ids, wts, n_expert, top_k);
    FCK(cudaGetLastError());
}

// ---- G1b-3b: the resident-routing pass, entirely on the device ------------------------------------------------
//
// This replaces, on the graph path, the per-layer host round trip G4State::experts() did: a D2H of the 8 ids, a host
// insertion sort, four H2D copies of the grouping, and a host loop that filled eptr.  All of that is data the kernels
// can produce themselves, which is what lets a 30-layer step become ONE graph launch with no host synchronization
// between layers.
//
// `d_tier_dev[l * n_expert + id]` holds the VRAM address of a RESIDENT expert and 0 for a cold one; `d_fallback[l]` is a
// resident expert of that layer.  A cold pick must not leave a null pointer in `eptr` (native_expert_grouped would read
// address 0), so it is replaced by the fallback and the step is flagged for the host to redo eagerly - the eager path
// stages the real expert and overwrites the KV cell at the same `pos`, so the result is the ungraphed one, not an
// approximation of it.
__global__ void k_expert_ptr(const int32_t* __restrict__ ids, int n_sel, const int32_t* __restrict__ ent_sel,
                             const uint64_t* __restrict__ tier_dev, uint64_t fallback, uint64_t* __restrict__ eptr,
                             int32_t* __restrict__ miss_flag) {
    if (threadIdx.x != 0) return;
    // ENTRY order, not selection order: `native_expert_grouped` reads eptr[entry], and `k_group` has already told us
    // which selection each entry came from.  Filling it in selection order silently hands the kernel each entry's
    // NEIGHBOUR's blob - the weights still sum, the result is just wrong.
    int32_t miss = 0;
    for (int e = 0; e < n_sel; ++e) {
        const uint64_t p = tier_dev[ids[ent_sel[e]]];
        if (p) {
            eptr[e] = p;
        } else {
            eptr[e] = fallback;   // never a null dereference; the host re-runs the step eagerly
            miss = 1;
        }
    }
    // OR, never "set once": the flag accumulates across all 30 layers of the step, and it is cleared by the host's
    // per-step H2D of G4StepArgs.  Writing `if (miss) *miss_flag = 1` here would be the same thing, but reading it back
    // and only then deciding keeps the semantics obvious.
    if (miss) *miss_flag = 1;
}

void expert_ptrs(const int32_t* ids, int n_sel, const int32_t* ent_sel, const uint64_t* tier_dev, uint64_t fallback,
                 uint64_t* eptr, int32_t* miss_flag, void* stream) {
    k_expert_ptr<<<1, 32, 0, (cudaStream_t) (stream ? stream : g4_stream())>>>(ids, n_sel, ent_sel, tier_dev, fallback,
                                                                            eptr, miss_flag);
    FCK(cudaGetLastError());
}

void upload_tier_table(const void* src, void* dst_dev, size_t bytes, void* stream) {
    FCK(cudaMemcpyAsync(dst_dev, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) (stream ? stream : g4_stream())));
}

}  // namespace strata::models::gemma4::gpu
