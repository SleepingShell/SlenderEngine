// src/models/inkling2/ink2_kernels.hpp - the Inkling 2 CUDA kernel surface (MR-7a).
//
// Every entry point here is one launch on the caller's stream; none allocates, and none waits.  Pointers are device
// pointers.  The arithmetic is deliberately the host forward's (`namespace ink2` in inkling2.cu), because that forward
// is the verified reference - so each kernel carries the same convention notes the host code does:
//
//   * **Weights** are the GGUF bytes, untouched: a row of `n_in` values in `W[out][in]` order, `n_in` contiguous.
//     NVFP4 (type 40) is 64 values per 36-byte block: four UE4M3 sub-block scales, then 32 bytes of E2M1 codes (8 low
//     nibbles, then 8 high).  The decoder is the host's `dequant_nvfp4`, value for value - the E2M1 table doubled and
//     the UE4M3 scale carrying a further 0.5, which is the ggml convention (`gguf-py`'s quants.NVFP4).
//   * **Activations** are FP32 columns, `X[in][token]` (column-per-token, like the host `M`).  A GEMV reads one column;
//     the prefill path reads up to 8.
//   * **The routed experts' per-expert scale** (`*_exps.scale`, FP32, one value per expert) is applied *after* the
//     GEMV and before the activation, exactly where the host applies it.  Layers 20..23 carry no scale tensor at all,
//     so the pointer is null there.
//   * **Situ** is `beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb))` with beta 4, lb 25 (`act=2` in the native
//     expert kernels' vocabulary).  It is NOT SwiGLU: the gate half is a tanh-scaled sigmoid.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::ink2gpu {

// ---------------------------------------------------------------------------------------------------------------
// Shapes and constants, mirroring namespace ink2's.
// ---------------------------------------------------------------------------------------------------------------
constexpr int NE = 2304;          ///< embedding width
constexpr int NHEADS = 24;
constexpr int NKVH = 8;
constexpr int HD = 128;
constexpr int NCONV = 4;
constexpr int NPHYS = 24;
constexpr int CORE0 = 6, CORE1 = 18;
constexpr int NPASS = 3;
constexpr int NEXP = 128, TOPK = 8;
constexpr int NFF = 1152;
constexpr int RELLEN = 16, RELEXT = 1024;
constexpr int N_VOCAB_UNPADDED = 200058;
constexpr int NLOG = NPHYS + (NPASS - 1) * (CORE1 - CORE0);   ///< 48 logical applications
constexpr int KVROW = NKVH * HD;
constexpr int WINDOW = RELEXT;

constexpr float QKCLIP = 22.627416997969522f;
constexpr float RELCLIP = 8.0f;
constexpr float WSCALE = 8.0f;
constexpr float SITU_BETA = 4.0f;
constexpr float SITU_LB = 25.0f;
constexpr float SOFTCAP = 30.0f;
constexpr float EPS = 1e-6f;

/// ggml type ids this module decodes
bool type_supported(int ggml_type) noexcept;
/// bytes of one row of `n` values; 0 when the type is unsupported or `n` is not a whole number of blocks
size_t row_bytes(int ggml_type, int64_t n) noexcept;
/// the element count of one block of `ggml_type` (32, 64 or 256), or 0
int block_elems(int ggml_type) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------------------------

/// y = x / sqrt(mean(x^2) over ne0 + eps), per token column, then `* w` when `w` is non-null.  [ne0][ncols].
void rmsnorm(const float* x, const float* w, float* y, int ne0, int ncols, void* stream);
/// the same without the weight (the depth mix's per-state normalization)
void rmsplain(const float* x, float* y, int ne0, int ncols, void* stream);
/// y *= sigmoid(z), n values (the attention gate)
void sigmoid_mul(float* y, const float* z, int n, void* stream);
/// y = 1 / (1 + exp(-x)), n values
void sigmoid(const float* x, float* y, int n, void* stream);
/// y = cap * tanh(y / cap), n values
void softcap(float* y, int n, float cap, void* stream);
/// l2-clip each group of `group` rows to at most `threshold`, after the optional per-group per-element scale
void l2clip(float* x, int rows, int ncols, int group, const float* scale, float threshold, void* stream);
/// y = a * x + b, n values
void axpy(float* y, const float* x, float a, float b, int n, void* stream);
/// y += x, n values (the residual adds)
void add_inplace(float* y, const float* x, int n, void* stream);
/// dequantize `n` values of `type` to FP32
void dequant_f32(int ggml_type, const void* src, float* dst, int64_t n, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Convolutions over a chunk of `ncols` columns, and the conv history
//
// `hist` is [NCONV-1][rows], most recent column first, holding the columns before the chunk; a tap that reaches
// further back than `filled` contributes nothing (the host's `src >= 0` guard).  The static conv divides by
// sqrt(NCONV+1), the full-attention one by sqrt(2*NCONV+1).  With ncols == 1 these are the token path.
// ---------------------------------------------------------------------------------------------------------------
void conv_static_n(const float* x, const float* w, const float* hist, int filled, int rows, int ncols, float* y,
                   void* stream);
void conv_dynamic_n(const float* x, const float* w, const float* dyn, const float* hist, int filled, int rows,
                    int ncols, float* y, void* stream);
/// `hist[0] = col`, the older columns shift down, `filled` grows to NCONV-1 (device int)
void hist_push(float* hist, int* filled, const float* col, int rows, void* stream);
/// V normalization per KV head: v /= sqrt(mean(v^2) + eps), per token column
void vnorm(float* v, int ncols, void* stream);
/// one row of a quantized embedding table into `out` (n_embd floats)
void embed_row(int ggml_type, const void* table, size_t row_bytes, int row, int n, float* out, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Activation quantization (Q8_1 blocks, llama.cpp's contract) and the dense GEMV
// ---------------------------------------------------------------------------------------------------------------
size_t q8_1_bytes(int n_in, int ncols);
void quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream);

/// y[o][c] = sum_i W[o][i] * x[c][i], x FP32 columns, y [n_out][ncols]; a double accumulator, as the host's `mul`
void gemv_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* stream);
/// the Q8_1 form (MR-7a does not ship it: `gemv_q8_supported` is false and the caller stays on f32)
bool gemv_q8_supported(int ggml_type, int n_in) noexcept;
void gemv_q8(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// The routed experts (MoE): one launch per (token, expert group)
// ---------------------------------------------------------------------------------------------------------------
struct ExpertJob {
    int expert = 0;              ///< the expert (selects the weight slice and the scale entry)
    int dst = 0;                 ///< the output row in `parts`, 0..TOPK-1
    float weight = 0.0f;         ///< the router weight (already clamped-renormalized x WSCALE)
};

/// `gu_w` / `dn_w` are the whole expert tensors' raw blocks, expert-major.  `x` is one FP32 hidden column, `n_embd`
/// values; `parts` is [TOPK][n_embd], and each job writes row `dst` (the combine applies the weight in double).
void moe_experts_f32(int gu_type, int dn_type, const void* gu_w, const void* dn_w, const float* s_gu,
                     const float* s_dn, const ExpertJob* jobs, int n_jobs, const float* x, float* parts,
                     void* stream);
void moe_experts_q8(int gu_type, int dn_type, const void* gu_w, const void* dn_w, const float* s_gu,
                    const float* s_dn, const ExpertJob* jobs, int n_jobs, const void* x_q8_1, float* parts,
                    void* stream);
bool moe_supported(int gu_type, int dn_type) noexcept;
bool moe_q8_supported(int gu_type, int dn_type) noexcept;

/// y[o] = sum_r weights[r][0] * parts[r][o], in double (`wstride` is the column stride of `weights`)
void moe_combine(const float* parts, const float* weights, float* y, int n_out, int wstride, int topk, void* stream);

/// out = (1 - tanh(forget)) * cur + tanh(gain) * msg, n values
void control_apply(float* dst, const float* cur, const float* msg, const float* gain, const float* forget, int n,
                   void* stream);

/// this token's K/V columns into the slot's cache: a ring of WINDOW when `swa`, append-only capped by `cap` otherwise
void kv_store(float* ck, float* cv, const float* k, const float* v, int base, int ncols, int swa, int cap,
              void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Router: sigmoid, + bias, top-k by the biased score, clamped renormalization x WSCALE
// ---------------------------------------------------------------------------------------------------------------
void router_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int ncols, int nexp, int topk,
                 void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Attention.  `q` is [NHEADS*HD][ncols], `r` [NHEADS*RELLEN][ncols], `sink` [NHEADS][ncols] and `attn`
// [NHEADS*HD][ncols], all column-per-token (a row element is `row + col * rows`).  `ck` / `cv` are the slot's cache:
// a ring of WINDOW indexed by `pos % WINDOW` when `swa`, append-only indexed by `pos` otherwise.
// ---------------------------------------------------------------------------------------------------------------
void attention_n(const float* q, const float* ck, const float* cv, const float* r, const float* sink,
                 const float* relbias, int base, int ncols, int swa, float* attn, void* stream);
void attention_1(const float* q, const float* ck, const float* cv, const float* r, const float* sink,
                 const float* relbias, int pos, int lo, int swa, float* attn, void* stream);
/// shared-memory bytes one attention launch needs for `n_k` keys
size_t attention_smem(int n_k);

// ---------------------------------------------------------------------------------------------------------------
// Output head and the depth mix
// ---------------------------------------------------------------------------------------------------------------
/// y[o] = softcap * tanh((W row o . x) / softcap) for o in [0, n_out)
void head_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, float cap, void* stream);

/// The host's `mix_states`: `bank` holds the depth bank's state pointers (oldest first, reversed internally),
/// `cur` is the current stream, `query` is [nq][e].  `res` is [nq][ncols][e].  No virtual zero sink on the depth axis.
void mix_states(const float* const* bank, int depth_bank, const float* cur, const float* query, float* res, int nq,
                int e, int ncols, void* stream);

}  // namespace strata::ink2gpu
