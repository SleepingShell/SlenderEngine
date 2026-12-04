// src/models/gemma4/g4_gemv_fast.hpp - the Q8_0 GEMV of Gemma 4's dense set and tied head (G1b-3a).
//
// WHY IT EXISTS.  The exact lane's GEMV (`g4_glue.cu`'s `k_gemv`) reads a Q8_0 matrix at 111-133 GB/s: one 128-thread
// block per output row, a 34-byte block read per thread, and a 128-wide shared-memory tree.  The tied 262,144 x 2,816
// head alone costs 5.905-5.996 ms of a decode step (g1b2-runs/ab-gemv.txt).  The card reads 504 GB/s on that transfer.
//
// WHAT THESE ARE.  `gemv_q8_0_fp32act` is `k_gemv`'s arithmetic BIT FOR BIT - thread `t` accumulates blocks `t, t+128,
// t+256, ...` on one float accumulator in ascending block order, each block's 32 products in ascending dim order, then
// the same 128-wide shared-memory tree (`sh[t] += sh[t+s]`, s = 64..1).  The only change is how many rows a block
// computes at once, so the tree is unchanged and the result is byte-identical to `k_gemv`.  That is what lets it be a
// default: measured `ab_gemv_check` max|d| exactly 0.0 against the exact GEMV, and KL 0.000 / 24-of-24 on the p1 gate
// (mr0b-audit/g1b3-runs/ab-gemv-order.txt:23).
//
// `gemv_q8_0_fp32act_turbo` is the fast tree: lane `l` of a warp owns value `l` of every block, so a block's 32 values
// are one coalesced read and its scale one broadcast, reduced with a warp butterfly.  It is measurably faster and it is
// a DIFFERENT summation tree - measured KL 0.07686 / top-1 0.917 / 22-of-24 against a bit-exact f32 oracle on this
// model (mr0b-audit/g1b3-runs/ab-gemv-order.txt:22), because 30 layers and the 30-tanh softcap amplify a 1e-7 per-row
// difference.  It is therefore OPT-IN ONLY (`--gemv-turbo`), never a silent default.
//
// ACTIVATION.  The caller passes the same q8_1-rounded image `k_gemv` reads (`gpu::act_q8_exact`, the one-column form of
// the rounding `gemv()` applies internally).  Rounding is what makes the exact-tree kernel bit-identical; the kernels
// themselves multiply an FP32 vector exactly, with no int8 activation image and no dp4a.
#pragma once

#include <cstddef>

namespace strata::models::gemma4::gpu {

/// y[o] = W[o] . x for `n_out` rows of `n_in` Q8_0 values: `w` is the matrix's first byte, rows are
/// `(n_in / 32) * 34` bytes apart (the GGUF block layout, unchanged).  `x` is FP32 (the caller's q8_1 image).
/// `stream` may be null (the legacy default stream).
///
/// THIS IS `k_gemv`'s ARITHMETIC, bit for bit; only the launch geometry differs (several rows share a block).  Safe to
/// make a default: max|d| exactly 0.0 against the exact GEMV at all four dense shapes and the head.
void gemv_q8_0_fp32act(const void* w, const float* x, float* y, int n_in, int n_out, void* stream);

/// The FAST tree (warp butterfly): a different summation order, and measurably NOT bit-identical - KL 0.07686 /
/// 22-of-24 on this model's p1 gate.  Opt-in only: the trade is a number a caller picks.
void gemv_q8_0_fp32act_turbo(const void* w, const float* x, float* y, int n_in, int n_out, void* stream);

/// The same product for `n_cols` activations at once (`x` is [n_cols][n_in], `y` is [n_cols][n_out]).  Each column is
/// bitwise the one-column result.  One launch a column until a tiled variant lands.
void gemv_q8_0_fp32act_cols(const void* w, const float* x, float* y, int n_in, int n_out, int n_cols, void* stream);

}  // namespace strata::models::gemma4::gpu
