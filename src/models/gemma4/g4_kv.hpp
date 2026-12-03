// src/models/gemma4/g4_kv.hpp - the KV cache of Gemma 4 26B-A4B (MM2b-3, G1a).
//
// Two shapes, because the model has two kinds of layer:
//
//   sliding (25 layers)  8 KV heads x 256, a ring of `window` (1024) cells.  A cell is a position modulo the window, so
//                        the ring needs no copy when it wraps; a row reads [pos-window+1, pos] through it.
//   global  (5 layers)   2 KV heads x 512, one cell per position, and `attention_k_eq_v`: there is no attn_v tensor at
//                        all.  The stored value IS the normed k projection (V = K before key-norm/RoPE), so the cache
//                        holds one tensor per position and K is derived from it when read: K = rope(V * k_norm).  That
//                        is what makes the 5 global layers cost 2 x 512 values per position, not 4 x 512.
//
// Three element types: fp32 (the exactness lane - g4ref's own cache, so E2 can be bit-identical), fp16, and unit-scale
// E4M3.  The fp8 lane is safe here for the reason basalt gives: every key and value in this model is RMS-normed before
// it is stored, so |k| and |v| stay in a few units and never approach E4M3's 448; one scale for the whole cache costs
// nothing (docs/precision/gemma4.md:54-55 in basalt).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace strata::models::gemma4 {

enum class KvType : uint8_t { F32 = 0, F16 = 1, Fp8 = 2 };

/// Bytes of one stored element.
inline size_t kv_elem_bytes(KvType t) { return t == KvType::F32 ? 4 : (t == KvType::F16 ? 2 : 1); }

/// The `--kv` spelling the engine, its driver and the runtime backend all accept.  `fp16` is the name the G1a gates use
/// (`--kv fp16` / `--kv fp8`), and `f16` / `q8` are kept as the spellings the earlier tools were driven with; anything
/// else is fp32.  Parsed in one place so the three entry points cannot drift apart into a silent fp32 fallback.
inline KvType kv_from_name(const std::string& s) {
    if (s == "fp16" || s == "f16") return KvType::F16;
    if (s == "fp8") return KvType::Fp8;
    return KvType::F32;
}

/// The canonical name (the log lines and the report use it).
inline const char* kv_name(KvType t) { return t == KvType::F32 ? "f32" : (t == KvType::F16 ? "fp16" : "fp8"); }

/// The cache of one layer, as the forward sees it.
struct G4KvLayer {
    int n_kv = 0;      // 8 sliding / 2 global
    int hd = 0;        // 256 / 512
    int cap = 0;       // cells per head (window for sliding, context for global)
    bool ring = false; // sliding: cell = pos % cap; global: cell = pos
    void* k = nullptr; // [n_kv][cap][hd]
    void* v = nullptr; // [n_kv][cap][hd]; null on the global layers (k_eq_v: V is k)
    KvType type = KvType::F32;
};

/// One stored element -> float.  These live in the header so the kernels of every file (attention, split/merge, the
/// MMA tile path and the parity harness) decode a cell the same way.
__device__ __forceinline__ float kv_get(KvType t, const void* base, size_t i) {
    if (t == KvType::F32) return ((const float*) base)[i];
    if (t == KvType::F16) return __half2float(((const __half*) base)[i]);
    return __half2float(__nv_cvt_fp8_to_halfraw(((const __nv_fp8_storage_t*) base)[i], __NV_E4M3));
}

__device__ __forceinline__ void kv_set(KvType t, void* base, size_t i, float x) {
    if (t == KvType::F32) {
        ((float*) base)[i] = x;
    } else if (t == KvType::F16) {
        ((__half*) base)[i] = __float2half_rn(x);
    } else {
        ((__nv_fp8_storage_t*) base)[i] = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    }
}

/// fp8 E4M3's largest finite value: the one thing a caller must keep a normed k/v under.
inline constexpr float kFp8Max = 448.0f;

}  // namespace strata::models::gemma4
