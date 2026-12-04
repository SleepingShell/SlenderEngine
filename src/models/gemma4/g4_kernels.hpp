// src/models/gemma4/g4_kernels.hpp - the device kernels of the Gemma 4 26B-A4B forward, as the loader, the session and
// the parity harness call them (MM2b-3, G1a).  Declarations only: the definitions are g4_glue.cu (everything that is not
// attention), g4_attn.cu (RoPE, cache write, the exact split-and-merge decode attention and |k_eq_v|'s key derivation)
// and g4_attn_mma.cu (the same attention on fp16 tensor cores, both head widths).
//
// Every W is a view of one GGUF tensor: `d` a device pointer (or the device-mapped address of pinned host memory - the
// experts of the layers that did not fit, exactly as g4ref places them), `type` the GGML type id, `row_bytes` the bytes
// of one row of the matrix's first dimension, `expert_bytes` the stride between experts for a 3-D expert tensor (0 for
// a 2-D weight).
#pragma once

#if defined(__CUDACC__)
#include <cuda_runtime.h>   // cudaStream_t for g4_stream_c()
#endif
#include <cstddef>
#include <cstdint>

#include "g4_common.hpp"
#include "g4_kv.hpp"

namespace strata::models::gemma4::gpu {

/// One weight as the file stores it.
struct W {
    const uint8_t* d = nullptr;
    int type = -1;
    int n_in = 0, n_out = 0;   // elements along dim 0 and dim 1
    size_t row_bytes = 0;      // bytes of one dim-0 row
    size_t expert_bytes = 0;   // 3-D expert tensors: bytes between expert e and e+1 (0: not an expert tensor)
};

/// GGML type ids this module reads (the same names g4ref uses).
enum : int { T_F32 = 0, T_F16 = 1, T_Q5_1 = 7, T_Q8_0 = 8, T_Q4_K = 12, T_Q6_K = 14, T_BF16 = 30 };

// ---- g4_glue.cu ---------------------------------------------------------------------------------------------------
/// G1b-3b: the one stream every Gemma 4 launch and device-to-device copy uses.  It is `nullptr` (the legacy default
/// stream) until `g4_set_stream` is called, so a caller that never captures keeps the old behaviour exactly; the
/// forward installs a `cudaStreamNonBlocking` stream when a graph may be captured, because capture needs a stream that
/// is not the default one.  Every launcher in this module reads it at launch time.
#if defined(__CUDACC__)
cudaStream_t g4_stream_c();   // the typed form the launch configs take
#endif
void* g4_stream();
void g4_set_stream(void* stream);

void rms(const float* x, const float* w, float* y, int n, int groups = 1, float eps = kRmsEps);
void embed_row(const W& w, int tok, float scale, float* out);
/// G1b-3b: the same row read with the token from device memory (a captured step must not bake `tok` in).
void embed_row_a(const W& w, const int32_t* tok, float scale, float* out);
void gemv(const W& w, const float* x, float* y, const int* ids = nullptr, int n_sel = 1, size_t x_stride = 0,
          bool act_q8 = true, float* act_buf = nullptr, size_t act_cap = 0);
/// The activation rounding `gemv` applies internally, one column, into the caller's buffer: `n/32` blocks of
/// `d = amax/127`, `q = round(x/d)`, written back as `q * d`.  G1b-3a's fast Q8_0 GEMV must read this same image for
/// its arithmetic to be `k_gemv`'s arithmetic; passing raw FP32 `x` instead is a different (close, but not bit-equal)
/// lane, which is exactly the tree difference the Q-STD gate rejects.
void act_q8_exact(const float* x, float* out, int n);
void gelu_mul(const float* g, const float* u, float* h, int n);
void geglu(const float* gu, size_t gstride, size_t uoff, float* h, int n, int sets);
void scale_mul(float* x, float s, const float* w, int n);
void add2(const float* a, const float* b, float* y, int n);
void moe_sum(const float* ys, const float* w, int k, float* y, int n);
void resid_scale(const float* x1, const float* r, const float* scale, float* x, int n);
void softcap(float* x, float cap, int n);

// ---- g4_attn.cu ---------------------------------------------------------------------------------------------------
/// The reference rotation, and the cache writers (one call per position; every head at once).
void rope_apply(float* v, int heads, int D, const G4Rope& rope, int pos);
void kv_store(const G4KvLayer& kv, int pos, const float* k, const float* v);
/// `k_eq_v`: the global layers have no attn_v tensor.  The cell that is stored is the normed k projection (the value),
/// and the key is derived from it when read: K = rope(V * k_norm).  That is one cell per position, 2 x 512 values,
/// instead of a K cell and a V cell.  `kproj` is the normed projection for all n_kv heads at this position.
void kv_store_k_eq_v(const G4KvLayer& kv, int pos, const float* kproj, const G4Rope& rope);
/// The derived keys of the range [first, first + n), into `kd` ([n_kv][kd_stride][D]) - the row's own key range, so the
/// attention can read float keys that were never rounded into a cache.
void kv_derive_range(const G4KvLayer& kv, int first, int n, const float* k_norm, const G4Rope& rope, float* kd,
                     int kd_stride);

/// Lane 0 - the exact attention: g4ref's kernel, one thread per key, one accumulator, ascending dims.  `first` is the
/// first key's position; `n` keys are read from it through the layer's ring.  `kd` is null for a layer whose key cache is
/// stored, and otherwise the derived key range above (`kd_off` is `first`'s index in it).
void attn_exact(const G4KvLayer& kv, const float* q, float* out, int n_head, int D, int first, int n, const float* kd,
                int kd_stride, int kd_off);
/// Lane 1 - the row-invariant split decode: the head's keys in its own chunks, merged in order.  `kd` as above.
/// G1b-3b: `part` is the caller's reusable scratch (`attn_split_scratch_bytes`), not an allocation inside the call, and
/// the dynamic shared memory is a FIXED `attn_split_smem_bytes()` - both are what make the launch sequence capturable.
void attn_split(const G4KvLayer& kv, const float* q, float* out, int pos, int n, int n_head, int D, const float* kd,
                int kd_stride, int kd_off, float* part);
/// Bytes of reusable scratch `attn_split` needs for one layer at the model's widest head.
size_t attn_split_scratch_bytes(int n_head, int D);
/// The fixed dynamic shared memory one `k_chunk` launch asks for (independent of `pos`).
int attn_split_smem_bytes();

// ---- G1b-3b: the same work with `pos` read from DEVICE memory --------------------------------------------------------
// A captured graph freezes kernel arguments, so these take a `const int32_t* pos` (the device field of G4StepArgs) and
// every launch shape is fixed: the derived-key kernel walks the whole context and skips past `pos`, and the exact
// attention asks for `attn_exact_smem_bytes(ctx)` every time.  The arithmetic is the non-`_a` kernels', unchanged.
void rope_apply_a(float* v, int heads, int D, const G4Rope& rope, const int32_t* pos);
void kv_store_a(const G4KvLayer& kv, const int32_t* pos, const float* k, const float* v);
void kv_store_k_eq_v_a(const G4KvLayer& kv, const int32_t* pos, const float* kproj);
void kv_derive_range_a(const G4KvLayer& kv, const float* k_norm, const G4Rope& rope, float* kdst, int kd_stride,
                       int ctx, const int32_t* pos);
void attn_exact_a(const G4KvLayer& kv, const float* q, float* out, int n_head, int D, bool sw, int window,
                  const float* kd, int kd_stride, int ctx, const int32_t* pos);
/// The fixed dynamic shared memory `attn_exact_a` asks for: one float a key, over the whole context.
int attn_exact_smem_bytes(int ctx);

// ---- g4_attn_mma.cu -----------------------------------------------------------------------------------------------
/// The same decode attention on fp16 tensor cores (fp32 scores, the query as two fp16 terms, probabilities fp16 -
/// basalt's choice for keeping the rounding small), with the split/merge structure above.
void attn_split_mma(const G4KvLayer& kv, const float* q, float* out, int pos, int n, int n_head, int D, const float* kd,
                    int kd_stride, int kd_off);
/// The prompt block: `n_rows` positions from `p0`, each attending over its own causal range of the cache.
void attn_prompt_mma(const G4KvLayer& kv, const float* q, float* out, int p0, int n_rows, int n_head, int D, int n_past);

}  // namespace strata::models::gemma4::gpu
