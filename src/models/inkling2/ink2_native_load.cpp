// src/models/inkling2/ink2_native_load.cpp - a native NVFP4 safetensors checkpoint of Inkling 2 Mini, as a GgufModel.
//
// P8's Step 1: `--model <checkpoint dir>` (or its single `model-00001-of-00001.safetensors`).  The device model, the
// residency planner and the host forward all take a `strata::GgufModel`, so rather than teach each of them a second
// artifact format, the checkpoint is CONVERTED AT LOAD into the exact tensors a GGUF pack would carry, in the engine's
// own types, and assembled as one synthetic in-memory shard (`GgufFile::Synth`).  From that point on nothing in the
// engine knows which artifact the bytes came from, and the IQ4_XS GGUF path is untouched.
//
// What the conversion does, tensor by tensor:
//
//   * the routed experts: each layer's `w13` (fused gate|up) and `w2` matrices are repacked into the engine's 36-byte
//     NVFP4 blocks (`ink2_nvfp4.hpp`) in the native expert blob layout [gate | up | down], with the FP32 tail
//     {s_gu, s_gu, s_d, 0}, s = amax / outer_scale_denominator.  This is exhaustive and byte-identical to the reference
//     GGUF's blocks; `nvfp4_loader_parity` gates the rule and `probe_nvfp4.py` (mr0b-audit/p8) proved it on the real
//     checkpoint before this file existed.  The per-expert scales go to `ffn_gate_up_exps.scale` / `ffn_down_exps.scale`;
//   * a projection (a BF16 trunk matrix, the head, the router): Q8_0 from the checkpoint's BF16, through ggml's own
//     `quantize_row_q8_0` (the reference rounding the packs use), so a chunk's B=32 is a real GGML_TYPE_Q8_0 tensor;
//   * the small control tensors (norms, clips, the conv taps, the rel-bias table, the router bias): F32 exactly;
//   * the embedding: BF16 kept (a row a token), with the checkpoint's 966 padded rows dropped past the vocabulary;
//   * `model.visual.*` skipped; `mtp.safetensors` not read (P7b's, not P8's).
//
// The dense trunk is Q8_0 on load as P8's budget asks (3.12 GiB of BF16 attention shrinks to ~1.66 GiB), and the head
// with it (883 MiB -> ~469 MiB).  The one exception is the token embedding, whose row a token reads from a BF16 table
// without unpacking it - and which `--inkling-nvfp4-dense bf16` keeps as BF16 as well, for the parity gate that wants
// the checkpoint's own values against the same arithmetic.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>


#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/native_ckpt.hpp"
#include "models/inkling2/ink2_native_load_api.hpp"
#include "models/inkling2/ink2_nvfp4.hpp"

namespace strata::inkling2native {
namespace {

using namespace strata::ink2nvfp4;

constexpr int kPhys = strata::kNativeInkPhys;
constexpr int64_t kEmb = 2304;
constexpr int64_t kNFF = 1152;
constexpr int64_t kExperts = 128;
constexpr int64_t kVocabPadded = 201024;
constexpr int64_t kVocabUnpadded = 200058;

/// The checkpoint's tensors a native pack carries, in the order a GGUF pack writes them (which is what makes a load a
/// sequential read of the checkpoint).
struct Built {
    strata::GgufFile::Synth shard;
    /// The converted payloads, owned here: the synthetic shard points into them, so it must outlive the GgufModel.
    std::vector<std::shared_ptr<std::vector<uint8_t>>> keep;
    std::string mx_layers;   ///< the layers whose experts were requantized from MXFP8 (a report line, not a switch)
};

/// Run `fn(i)` for `i in [0, n)` across up to `n_threads` worker threads.
template <class Fn>
void parallel_for(int64_t n, Fn&& fn) {
    unsigned nt = std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;
    if (n < 4 || nt == 1) {
        for (int64_t i = 0; i < n; ++i) fn(i);
        return;
    }
    if ((int64_t) nt > n) nt = (unsigned) n;
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (unsigned t = 0; t < nt; ++t) {
        const int64_t i0 = (n * t) / nt;
        const int64_t i1 = (n * (t + 1)) / nt;
        threads.emplace_back([&, i0, i1]() {
            for (int64_t i = i0; i < i1; ++i) fn(i);
        });
    }
    for (auto& th : threads) th.join();
}

/// One BF16 value at flat index `at` of a little-endian tensor.
inline float bf16_at(const uint16_t* src, int64_t at) {
    const uint32_t u = (uint32_t) src[(size_t) at] << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// f32 -> f16, round to nearest even (the conversion `float_to_half`/`_cvtss_sh` does).
uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t) ((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);   // overflow or inf: the pack's scales never reach it
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1))) ++q;
        return (uint16_t) (sign | q);
    }
    uint32_t q = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1))) {
        ++q;
        if (q == 0x400u) {
            q = 0;
            ++e;
            if (e >= 31) return (uint16_t) (sign | 0x7C00u);
        }
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | q);
}

/// One 32-value block of GGML Q8_0, through ggml's own reference rule (rcp, then floor(|x/d| + 0.5) with the
/// value's sign; the block's `d` the fp16 of amax/127) - the same bytes the packs carry, so a chunk's B=32 is a real
/// GGML_TYPE_Q8_0 tensor and the per-type kernel dispatch is unchanged.
void q8_0_block(const float* x, uint8_t* out) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    const float inv = d > 0.f ? 1.0f / d : 0.0f;
    const uint16_t dh = f32_to_f16(d);
    out[0] = (uint8_t) (dh & 0xFF);
    out[1] = (uint8_t) (dh >> 8);
    for (int i = 0; i < 32; ++i) {
        const float q = x[i] * inv;
        const float a = std::floor(std::fabs(q) + 0.5f);
        const int v = (int) (q < 0.f ? -a : a);
        out[2 + i] = (uint8_t) (int8_t) (v < -128 ? -128 : (v > 127 ? 127 : v));
    }
}

/// A dense projection (BF16 checkpoint [out, in], `quant` Q8_0 or BF16) as a GGUF tensor of [in, out].
void add_projection(Built& b, const strata::NativeCheckpoint& ck, const std::string& engine,
                    const std::string& ckpt_name, bool q8) {
    strata::CkTensor t;
    if (!ck.find_ckpt(ckpt_name, t)) throw std::runtime_error("native: the checkpoint has no " + ckpt_name);
    if (t.dtype != strata::StDtype::BF16) throw std::runtime_error("native: " + ckpt_name + " is not BF16");
    const int64_t n_in = t.ne0, n_out = t.rows;
    auto dst = std::make_shared<std::vector<uint8_t>>();
    strata::TensorInfo info;
    info.name = engine;
    info.shape = {(uint64_t) n_in, (uint64_t) n_out};
    if (q8) {
        if (n_in % 32 != 0) throw std::runtime_error("native: " + ckpt_name + " rows are not whole Q8_0 blocks");
        const size_t rb = (size_t) n_in / 32 * 34;
        dst->resize(rb * (size_t) n_out);
        // the checkpoint's [out, in] row-major is the engine's [in, out] with ne0 = in contiguous: one row of `in`
        // values is one engine row, so the conversion is row by row and the copy is sequential
        const uint16_t* src = (const uint16_t*) t.data;
        parallel_for(n_out, [&](int64_t r) {
            std::vector<float> row((size_t) n_in);
            for (int64_t i = 0; i < n_in; ++i) {
                const uint32_t u = (uint32_t) src[(size_t) (r * n_in + i)] << 16;
                std::memcpy(&row[(size_t) i], &u, 4);
            }
            uint8_t* o = dst->data() + (size_t) r * rb;
            for (int64_t k = 0; k < n_in; k += 32) q8_0_block(row.data() + k, o + (size_t) k / 32 * 34);
        });
        info.type = 8;
    } else {
        dst->resize((size_t) n_in * (size_t) n_out * 2);
        std::memcpy(dst->data(), t.data, dst->size());
        info.type = 30;
    }
    b.shard.tensors.push_back(std::move(info));
    b.keep.push_back(dst);
}

/// A dense tensor kept F32, in the engine's order.  `shape` is the ENGINE's shape: `shape[0]` is ne0 (the contiguous
/// dimension) and the rest is the row count.  The checkpoint's own contiguous dimension is its LAST one, so the two
/// agree only when they are equal; otherwise the source must be a rank-2 [rows, ne0] matrix and is TRANSPOSED.  That
/// rule is what makes the layouts self-checking: a tensor that neither matches nor can be transposed is refused, and
/// `attn.rel_logits_proj.proj` (torch [16, 1024] against the engine's [16, 1024] = ne0 16, 1024 rows) is the one that
/// is transposed rather than copied.
void add_f32(Built& b, const strata::NativeCheckpoint& ck, const std::string& engine, const std::string& ckpt_name,
             bool plus_one, std::vector<uint64_t> shape) {
    strata::CkTensor t;
    if (!ck.find_ckpt(ckpt_name, t)) throw std::runtime_error("native: the checkpoint has no " + ckpt_name);
    if (t.dtype != strata::StDtype::BF16 && t.dtype != strata::StDtype::F32)
        throw std::runtime_error("native: " + ckpt_name + " is not a float");
    const int64_t n = t.ne0 * t.rows;
    int64_t want = 1;
    for (uint64_t d : shape) want *= (int64_t) d;
    if (want != n)
        throw std::runtime_error("native: " + ckpt_name + " holds " + std::to_string(n) + " values, the engine's " +
                                 engine + " takes " + std::to_string(want));
    auto dst = std::make_shared<std::vector<uint8_t>>();
    dst->resize((size_t) n * 4);
    float* out = (float*) dst->data();
    std::vector<float> src((size_t) n);
    if (t.dtype == strata::StDtype::F32) {
        std::memcpy(src.data(), t.data, (size_t) n * 4);
    } else {
        const uint16_t* s = (const uint16_t*) t.data;
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t u = (uint32_t) s[i] << 16;
            std::memcpy(&src[(size_t) i], &u, 4);
        }
    }
    const int64_t dst_ne0 = (int64_t) shape[0];
    int64_t dst_rows = 1;
    for (size_t i = 1; i < shape.size(); ++i) dst_rows *= (int64_t) shape[i];
    if (shape.size() == 1) dst_rows = 1;
    if (t.ne0 == dst_ne0 && t.rows == dst_rows) {
        std::memcpy(out, src.data(), (size_t) n * 4);          // the same order
    } else if (t.ndim == 2 && t.rows == dst_ne0 && t.ne0 == dst_rows) {
        for (int64_t r = 0; r < dst_rows; ++r)                  // transposed: src[d][r] -> out[r][d]
            for (int64_t d = 0; d < dst_ne0; ++d) out[(size_t) (r * dst_ne0 + d)] = src[(size_t) (d * t.ne0 + r)];
    } else if (t.ndim == 2 && shape.size() == 2 && t.ne0 == dst_ne0 && t.rows != dst_rows) {
        // [ne0 x rows] with the same ne0 but a different row count: the engine's [ne0][rows] sub-block (a clip scale
        // of [128, 24] read against a checkpoint [24, 128], a control tensor's [4608, 64] against [64, 4608])
        throw std::runtime_error("native: " + ckpt_name + " is " + std::to_string(t.ne0) + " x " +
                                 std::to_string(t.rows) + ", which is neither the engine's " + std::to_string(dst_ne0) +
                                 " x " + std::to_string(dst_rows) + " nor its transpose");
    } else {
        throw std::runtime_error("native: " + ckpt_name + " is " + std::to_string(t.ne0) + " x " +
                                 std::to_string(t.rows) + ", which is neither the engine's " + std::to_string(dst_ne0) +
                                 " x " + std::to_string(dst_rows) + " nor its transpose");
    }
    if (plus_one)
        for (int64_t i = 0; i < n; ++i) out[i] += 1.0f;
    strata::TensorInfo info;
    info.name = engine;
    info.shape = std::move(shape);
    info.type = 0;
    b.shard.tensors.push_back(std::move(info));
    b.keep.push_back(dst);
}

/// A short convolution's static table, as the engine reads it: GGUF shape [K=4, C] (`ne0 = 4` contiguous taps,
/// `ne1 = C` channels), indexed as `w[ch * 4 + tap]` with `tap = 3` (NCONV - 1) the CURRENT token (`conv_static` in
/// ink2_kernels.cu).
///   * rank-3 `[C, 1, K]` (`k_sconv.weight` / `v_sconv.weight` / `attn_sconv.weight` / `mlp_sconv.weight`): already
///     `src[ch * K + tap]` with tap 3 = current token -> direct BF16->F32 copy (no transpose).
///   * rank-2 `[K, C]` (`k_sconv.static_w` / `v_sconv.static_w` on full-attention layers): `src[j * C + ch]` with
///     `j = 0` = current token -> reverse tap `dst_tap = K - 1 - j` and transpose to `out[ch * K + dst_tap]`.
void add_conv_static(Built& b, const strata::NativeCheckpoint& ck, const std::string& engine, const std::string& ckpt,
                     bool expect_full_layout) {
    strata::CkTensor t;
    if (!ck.find_ckpt(ckpt, t)) throw std::runtime_error("native: the checkpoint has no " + ckpt + " (static conv)");
    if (t.dtype != strata::StDtype::BF16) throw std::runtime_error("native: " + ckpt + " is not BF16");
    const int64_t k = 4;
    if (t.ndim == 3) {
        // [C, 1, K]: `rows` = C, `ne0` = K.  Memory layout is already [C][K] = GGUF [K, C].
        if (t.ne0 != k) throw std::runtime_error("native: " + ckpt + " is [C, 1, K] with K = " + std::to_string(t.ne0));
        const int64_t nch = t.rows;
        auto dst = std::make_shared<std::vector<uint8_t>>((size_t) k * (size_t) nch * 4);
        float* out = (float*) dst->data();
        const uint16_t* src = (const uint16_t*) t.data;
        for (int64_t ch = 0; ch < nch; ++ch)
            for (int64_t j = 0; j < k; ++j) out[(size_t) (ch * k + j)] = bf16_at(src, ch * k + j);
        strata::TensorInfo info;
        info.name = engine;
        info.shape = {(uint64_t) k, (uint64_t) nch};
        info.type = 0;
        b.shard.tensors.push_back(std::move(info));
        b.keep.push_back(dst);
        return;
    }
    if (t.ne0 != k && t.rows != k) throw std::runtime_error("native: " + ckpt + " has no 4-tap dimension");
    const bool tap_is_rows = t.rows == k;
    const int64_t c = tap_is_rows ? t.ne0 : t.rows;
    auto dst = std::make_shared<std::vector<uint8_t>>((size_t) k * (size_t) c * 4);
    float* out = (float*) dst->data();
    const uint16_t* src = (const uint16_t*) t.data;
    for (int64_t j = 0; j < k; ++j) {
        const int64_t dst_tap = expect_full_layout ? (k - 1 - j) : j;
        for (int64_t ch = 0; ch < c; ++ch)
            out[(size_t) (ch * k + dst_tap)] =
                tap_is_rows ? bf16_at(src, j * t.ne0 + ch) : bf16_at(src, ch * t.ne0 + j);
    }
    strata::TensorInfo info;
    info.name = engine;
    info.shape = {(uint64_t) k, (uint64_t) c};
    info.type = 0;
    b.shard.tensors.push_back(std::move(info));
    b.keep.push_back(dst);
}

/// A short convolution's dynamic taps (a FULL layer's `weight_proj`, [out, in] BF16) as the engine's Q8_0 matrix.
void add_conv_proj(Built& b, const strata::NativeCheckpoint& ck, const std::string& engine, const std::string& ckpt,
                   bool q8) {
    add_projection(b, ck, engine, ckpt, q8);
}

/// The embedding (BF16) or LM head (Q8_0 by default, BF16 when `q8 == false`), dropping padded rows past `vocab`.
void add_vocab_table(Built& b, const strata::NativeCheckpoint& ck, const std::string& engine, const std::string& ckpt,
                     int64_t vocab, bool q8) {
    strata::CkTensor t;
    if (!ck.find_ckpt(ckpt, t)) throw std::runtime_error("native: the checkpoint has no " + ckpt);
    if (t.dtype != strata::StDtype::BF16) throw std::runtime_error("native: " + ckpt + " is not BF16");
    const int64_t n_in = t.ne0;   // a checkpoint embedding stores [vocab, hidden]
    if (t.rows < vocab) throw std::runtime_error("native: " + ckpt + " has fewer rows than unpadded_vocab_size");
    auto dst = std::make_shared<std::vector<uint8_t>>();
    strata::TensorInfo info;
    info.name = engine;
    info.shape = {(uint64_t) n_in, (uint64_t) vocab};
    if (q8) {
        if (n_in % 32 != 0) throw std::runtime_error("native: " + ckpt + " rows are not whole Q8_0 blocks");
        const size_t rb = (size_t) n_in / 32 * 34;
        dst->resize(rb * (size_t) vocab);
        const uint16_t* src = (const uint16_t*) t.data;
        parallel_for(vocab, [&](int64_t r) {
            float row[4096];
            for (int64_t i = 0; i < n_in; ++i) {
                const uint32_t u = (uint32_t) src[(size_t) (r * n_in + i)] << 16;
                std::memcpy(&row[i], &u, 4);
            }
            uint8_t* o = dst->data() + (size_t) r * rb;
            for (int64_t k = 0; k < n_in; k += 32) q8_0_block(row + k, o + (size_t) k / 32 * 34);
        });
        info.type = 8;
    } else {
        dst->resize((size_t) n_in * (size_t) vocab * 2);
        std::memcpy(dst->data(), t.data, dst->size());
        info.type = 30;
    }
    b.shard.tensors.push_back(std::move(info));
    b.keep.push_back(dst);
}

/// One layer's routed experts, in the SPLIT layout the device path reads: `[all experts' gate|up][all experts' down]`,
/// one expert slice an expert (the reference GGUF's own layout), plus the two per-expert scale vectors.
void add_experts(Built& b, const strata::NativeCheckpoint& ck, int phys) {
    strata::CkTensor w13, w2, s13, s2;
    std::string why;
    if (!ck.expert_matrices(phys, w13, w2, s13, s2, why)) throw std::runtime_error("native: " + why);
    std::vector<float> s_gu, s_dn;
    if (!ck.expert_scales(phys, s_gu, s_dn, why)) throw std::runtime_error("native: " + why);
    const ExpertLayout L = expert_layout(kEmb, kNFF);
    const int64_t c_row = kEmb / 2, s_row = kEmb / 16, c_row_d = kNFF / 2, s_row_d = kNFF / 16;
    // expert e's matrices start at e * out * in in the checkpoint's [expert, out, in] tensors
    const int64_t w13_per = 2 * kNFF * c_row, s13_per = 2 * kNFF * s_row;
    const int64_t w2_per = kEmb * c_row_d, s2_per = kEmb * s_row_d;
    // one expert's slice: gate rows then up rows (gu), and the down rows (dn)
    const size_t gu_slice = L.row_gu * (size_t) (2 * kNFF), dn_slice = L.row_d * (size_t) kEmb;
    auto gu = std::make_shared<std::vector<uint8_t>>(gu_slice * (size_t) kExperts);
    auto dn = std::make_shared<std::vector<uint8_t>>(dn_slice * (size_t) kExperts);
    parallel_for(kExperts, [&](int64_t e) {
        pack_expert_split(kEmb, kNFF, w13.data + e * w13_per, s13.data + e * s13_per, w2.data + e * w2_per,
                          s2.data + e * s2_per, gu->data() + (size_t) e * gu_slice, dn->data() + (size_t) e * dn_slice);
    });
    strata::TensorInfo info;
    info.name = "blk." + std::to_string(phys) + ".ffn_gate_up_exps.weight";
    info.shape = {(uint64_t) kEmb, (uint64_t) (2 * kNFF), (uint64_t) kExperts};
    info.type = 40;
    b.shard.tensors.push_back(std::move(info));
    b.keep.push_back(gu);
    strata::TensorInfo dti;
    dti.name = "blk." + std::to_string(phys) + ".ffn_down_exps.weight";
    dti.shape = {(uint64_t) kNFF, (uint64_t) kEmb, (uint64_t) kExperts};
    dti.type = 40;
    b.shard.tensors.push_back(std::move(dti));
    b.keep.push_back(dn);

    // the per-expert scales, as the pack's F32 vectors
    auto sgu_buf = std::make_shared<std::vector<uint8_t>>((size_t) kExperts * 4);
    auto sdn_buf = std::make_shared<std::vector<uint8_t>>((size_t) kExperts * 4);
    std::memcpy(sgu_buf->data(), s_gu.data(), sgu_buf->size());
    std::memcpy(sdn_buf->data(), s_dn.data(), sdn_buf->size());
    strata::TensorInfo i1, i2;
    i1.name = "blk." + std::to_string(phys) + ".ffn_gate_up_exps.scale";
    i1.shape = {(uint64_t) kExperts};
    i1.type = 0;
    i2.name = "blk." + std::to_string(phys) + ".ffn_down_exps.scale";
    i2.shape = {(uint64_t) kExperts};
    i2.type = 0;
    b.shard.tensors.push_back(std::move(i1));
    b.keep.push_back(sgu_buf);
    b.shard.tensors.push_back(std::move(i2));
    b.keep.push_back(sdn_buf);
}

/// One MXFP8 layer's routed experts, requantized to the same NVFP4 blocks (see ink2_nvfp4.hpp's MXFP8 section).  The
/// checkpoint stores E4M3 codes ([expert, out, in], a byte a value) and a UE8M0 scale a 32 values.
void add_experts_mxfp8(Built& b, const strata::NativeCheckpoint& ck, int phys) {
    const std::string p = "model.llm.layers." + std::to_string(phys) + ".mlp.experts.";
    strata::CkTensor w13, s13, w2, s2;
    if (!ck.find_ckpt(p + "w13_weight", w13) || !ck.find_ckpt(p + "w13_weight_scale", s13) ||
        !ck.find_ckpt(p + "w2_weight", w2) || !ck.find_ckpt(p + "w2_weight_scale", s2))
        throw std::runtime_error("native: layer " + std::to_string(phys) + " has no MXFP8 expert tensors");
    if (w13.dtype != strata::StDtype::F8_E4M3 || w2.dtype != strata::StDtype::F8_E4M3 ||
        s13.dtype != strata::StDtype::U8 || s2.dtype != strata::StDtype::U8)
        throw std::runtime_error("native: layer " + std::to_string(phys) + "'s MXFP8 tensors are not E4M3/U8");
    const ExpertLayout L = expert_layout(kEmb, kNFF);
    const size_t gu_slice = L.row_gu * (size_t) (2 * kNFF), dn_slice = L.row_d * (size_t) kEmb;
    const int64_t c13_row = kEmb, s13_row = kEmb / 32;     // w13's rows are 2304 values, a scale a 32
    const int64_t c2_row = kNFF, s2_row = kNFF / 32;
    auto gu = std::make_shared<std::vector<uint8_t>>(gu_slice * (size_t) kExperts);
    auto dn = std::make_shared<std::vector<uint8_t>>(dn_slice * (size_t) kExperts);
    auto sgu = std::make_shared<std::vector<uint8_t>>((size_t) kExperts * 4);
    auto sdn = std::make_shared<std::vector<uint8_t>>((size_t) kExperts * 4);
    parallel_for(kExperts, [&](int64_t e) {
        uint8_t* g = gu->data() + (size_t) e * gu_slice;
        uint8_t* d = dn->data() + (size_t) e * dn_slice;
        const uint8_t* c13 = w13.data + (size_t) e * (size_t) (2 * kNFF) * (size_t) c13_row;
        const uint8_t* q13 = s13.data + (size_t) e * (size_t) (2 * kNFF) * (size_t) s13_row;
        const uint8_t* c2 = w2.data + (size_t) e * (size_t) kEmb * (size_t) c2_row;
        const uint8_t* q2 = s2.data + (size_t) e * (size_t) kEmb * (size_t) s2_row;
        const float gs_gu = mxfp8_matrix_global_scale(c13, q13, 2 * kNFF, (int) kEmb);
        const float gs_dn = mxfp8_matrix_global_scale(c2, q2, kEmb, (int) kNFF);
        std::memcpy(sgu->data() + (size_t) e * 4, &gs_gu, 4);
        std::memcpy(sdn->data() + (size_t) e * 4, &gs_dn, 4);
        for (int64_t r = 0; r < kNFF; ++r) {
            // gate rows are w13's even rows, up rows its odd ones (the converter's 0::2 / 1::2 split)
            requant_row_mxfp8(c13 + (size_t) (2 * r) * c13_row, q13 + (size_t) (2 * r) * s13_row, (int) kEmb, gs_gu,
                              g + (size_t) r * L.row_gu);
            requant_row_mxfp8(c13 + (size_t) (2 * r + 1) * c13_row, q13 + (size_t) (2 * r + 1) * s13_row, (int) kEmb,
                              gs_gu, g + L.up_off + (size_t) r * L.row_gu);
        }
        for (int64_t r = 0; r < kEmb; ++r)
            requant_row_mxfp8(c2 + (size_t) r * c2_row, q2 + (size_t) r * s2_row, (int) kNFF, gs_dn,
                              d + (size_t) r * L.row_d);
    });
    strata::TensorInfo info;
    info.name = "blk." + std::to_string(phys) + ".ffn_gate_up_exps.weight";
    info.shape = {(uint64_t) kEmb, (uint64_t) (2 * kNFF), (uint64_t) kExperts};
    info.type = 40;
    b.shard.tensors.push_back(std::move(info));
    b.keep.push_back(gu);
    strata::TensorInfo dti;
    dti.name = "blk." + std::to_string(phys) + ".ffn_down_exps.weight";
    dti.shape = {(uint64_t) kNFF, (uint64_t) kEmb, (uint64_t) kExperts};
    dti.type = 40;
    b.shard.tensors.push_back(std::move(dti));
    b.keep.push_back(dn);
    strata::TensorInfo i1, i2;
    i1.name = "blk." + std::to_string(phys) + ".ffn_gate_up_exps.scale";
    i1.shape = {(uint64_t) kExperts};
    i1.type = 0;
    i2.name = "blk." + std::to_string(phys) + ".ffn_down_exps.scale";
    i2.shape = {(uint64_t) kExperts};
    i2.type = 0;
    b.shard.tensors.push_back(std::move(i1));
    b.keep.push_back(sgu);
    b.shard.tensors.push_back(std::move(i2));
    b.keep.push_back(sdn);
}

/// One layer's experts, in whichever scheme the checkpoint quantized them.
void add_experts_any(Built& b, const strata::NativeCheckpoint& ck, int phys, std::string& note) {
    const std::string& kind = ck.expert_kind(phys);
    if (kind == "nvfp4") {
        add_experts(b, ck, phys);
    } else if (kind == "mxfp8") {
        add_experts_mxfp8(b, ck, phys);
        if (!note.empty()) note += ", ";
        note += std::to_string(phys);
    } else {
        throw std::runtime_error("native: layer " + std::to_string(phys) + " has no expert scheme in hf_quant_config");
    }
}

void meta_num(std::map<std::string, strata::MetaValue>& m, const char* key, double v, bool f32) {
    strata::MetaValue mv;
    if (f32) {
        mv.type = strata::MetaType::F32;
        mv.f = v;
    } else {
        mv.type = strata::MetaType::U32;
        mv.u = (uint64_t) (int64_t) v;
    }
    m[key] = mv;
}

void meta_str(std::map<std::string, strata::MetaValue>& m, const char* key, const std::string& s) {
    strata::MetaValue mv;
    mv.type = strata::MetaType::STRING;
    mv.s = s;
    m[key] = mv;
}

/// A synthetic shard from the checkpoint: the one entry point this file exports.
Built build(const strata::NativeCheckpoint& ck, bool dense_bf16) {
    Built b;
    std::string mx_layers;   // the layers requantized from MXFP8 (reported by the caller)
    const strata::json::Value& tc = ck.text_config();
    auto jnum = [&](const char* k, int64_t dflt) {
        const strata::json::Value* v = tc.get(k);
        int64_t x = 0;
        return v && v->integer(x) ? x : dflt;
    };
    auto jf = [&](const char* k, float dflt) {
        const strata::json::Value* v = tc.get(k);
        return v && v->is_num() ? (float) v->number : dflt;
    };

    const strata::json::Value* local = tc.get("local_layer_ids");
    std::vector<bool> swa((size_t) kPhys, true);
    if (local && local->is_arr())
        for (int i = 0; i < kPhys; ++i) {
            bool is_local = false;
            for (const auto& v : local->array) {
                int64_t id = 0;
                if (v.integer(id) && id == i) is_local = true;
            }
            swa[(size_t) i] = is_local;
        }

    std::map<std::string, strata::MetaValue>& m = b.shard.meta;
    meta_str(m, "general.architecture", "inkling2");
    meta_str(m, "general.name", "Inkling-2-Mini (native NVFP4)");
    meta_str(m, "general.type", "model");
    // the engine's geometry, in the GGUF's keys
    meta_num(m, "inkling2.block_count", 48, false);
    meta_num(m, "inkling2.embedding_length", (double) kEmb, false);
    meta_num(m, "inkling2.expert_count", (double) kExperts, false);
    meta_num(m, "inkling2.expert_used_count", (double) jnum("num_experts_per_tok", 8), false);
    meta_num(m, "inkling2.expert_feed_forward_length", (double) kNFF, false);
    meta_num(m, "inkling2.attention.key_length", (double) jnum("head_dim", 128), false);
    meta_num(m, "inkling2.attention.value_length", (double) jnum("head_dim", 128), false);
    meta_num(m, "inkling2.attention.layer_norm_rms_epsilon", (double) jf("rms_norm_eps", 1e-6f), true);
    meta_num(m, "inkling2.attention.sliding_window", (double) jnum("sliding_window_size", 1024), false);
    meta_num(m, "inkling2.attention.relative_length", (double) jnum("d_rel", 16), false);
    meta_num(m, "inkling2.attention.relative_extent", (double) jnum("rel_extent", 1024), false);
    meta_num(m, "inkling2.attention.qk_clip", (double) jf("qk_l2_clip_threshold", 22.6274166f), true);
    meta_num(m, "inkling2.attention.relative_clip", (double) jf("rel_l2_clip_threshold", 8.0f), true);
    meta_num(m, "inkling2.attention.log_scale_floor", (double) jnum("log_scaling_n_floor", 8192), false);
    meta_num(m, "inkling2.attention.log_scale_alpha", (double) jf("log_scaling_alpha", 0.1f), true);
    meta_num(m, "inkling2.rope.dimension_count", 0, false);
    meta_num(m, "inkling2.shortconv.l_cache", (double) jnum("sconv_kernel_size", 4), false);
    meta_num(m, "inkling2.expert_weights_scale", (double) jf("route_scale", 8.0f), true);
    meta_num(m, "inkling2.activation.situ_beta", (double) jf("mlp_gate_softcap", 4.0f), true);
    meta_num(m, "inkling2.activation.situ_linear_beta", (double) jf("mlp_up_softcap", 25.0f), true);
    meta_num(m, "inkling2.attn_res.block_size", (double) jnum("n_layers_per_attn_res_block", 6), false);
    meta_num(m, "inkling2.final_logit_softcapping", (double) jf("final_logit_softcapping", 30.0f), true);
    meta_num(m, "inkling2.vocab_size", (double) kVocabPadded, false);
    meta_num(m, "inkling2.vocab_size_unpadded", (double) kVocabUnpadded, false);
    meta_num(m, "inkling2.num_loops", 3, false);
    meta_num(m, "inkling2.loop.core_start", 6, false);
    meta_num(m, "inkling2.loop.core_end", 18, false);
    meta_num(m, "inkling2.loop.gate_rank", 64, false);
    // the two per-layer arrays the loader reads
    {
        strata::MetaValue nh, nkv, pat;
        nh.type = nkv.type = pat.type = strata::MetaType::ARRAY;
        nh.elem = nkv.elem = strata::MetaType::U32;
        pat.elem = strata::MetaType::BOOL;
        for (int i = 0; i < kPhys; ++i) {
            strata::MetaValue a, k, w;
            a.type = strata::MetaType::U32;
            a.u = (uint64_t) jnum("num_attention_heads", 24);
            k.type = strata::MetaType::U32;
            k.u = (uint64_t) jnum("num_key_value_heads", 8);
            w.type = strata::MetaType::BOOL;
            w.u = swa[(size_t) i] ? 1u : 0u;
            nh.items.push_back(a);
            nkv.items.push_back(k);
            pat.items.push_back(w);
        }
        nh.count = nkv.count = pat.count = (uint64_t) kPhys;
        m["inkling2.attention.head_count"] = nh;
        m["inkling2.attention.head_count_kv"] = nkv;
        m["inkling2.attention.sliding_window_pattern"] = pat;
        // the tokenizer's count is what the loader reads the vocabulary from; the real token list is the
        // tokenizer.json this checkpoint carries (the engine's --tokens runs take ids), so the array is its count
        strata::MetaValue toks;
        toks.type = strata::MetaType::ARRAY;
        toks.elem = strata::MetaType::STRING;
        toks.count = (uint64_t) kVocabUnpadded;
        m["tokenizer.ggml.tokens"] = toks;
    }
    // ---- the tensors, in the order the engine's loader reads them per layer
    // Embedding stays BF16 (kept in pinned host RAM on GPU: 0 MiB VRAM).
    // LM head (`output.weight`) is quantized to Q8_0 on load (~469 MiB vs 883 MiB BF16) unless dense_bf16.
    add_vocab_table(b, ck, "token_embd.weight", "model.llm.embed.weight", kVocabUnpadded, false);
    add_vocab_table(b, ck, "output.weight", "model.llm.unembed.weight", kVocabUnpadded, !dense_bf16);
    add_f32(b, ck, "token_embd_norm.weight", "model.llm.embed_norm.weight", false, {kEmb});
    add_f32(b, ck, "output_norm.weight", "model.llm.norm.weight", false, {kEmb});
    add_f32(b, ck, "output_res_query.weight", "model.llm.attn_res.output_query", false, {kEmb});
    add_f32(b, ck, "loop_res_query.weight", "model.llm.middle_cycle_cross_pass_queries", false, {kEmb, (uint64_t) 24});
    add_f32(b, ck, "loop_kv_res_query.weight", "model.llm.middle_cycle_cross_pass_kv_queries", false, {kEmb, (uint64_t) 24});

    for (int l = 0; l < kPhys; ++l) {
        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        const std::string e = "blk." + std::to_string(l) + ".";
        // the dense attention trunk: Q8_0 (or BF16 with STRATA_INK2_DENSE_BF16=1)
        add_projection(b, ck, e + "attn_q.weight", p + "attn.wq_du.weight", !dense_bf16);
        add_projection(b, ck, e + "attn_k.weight", p + "attn.wk_dv.weight", !dense_bf16);
        add_projection(b, ck, e + "attn_v.weight", p + "attn.wv_dv.weight", !dense_bf16);
        add_projection(b, ck, e + "attn_output.weight", p + "attn.wo_ud.weight", !dense_bf16);
        add_projection(b, ck, e + "attn_gate.weight", p + "attn.gate_attn.weight", !dense_bf16);
        add_projection(b, ck, e + "attn_rel.weight", p + "attn.wr_du.weight", !dense_bf16);
        add_projection(b, ck, e + "attn_sink_proj.weight", p + "attn.attn_sink_proj.weight", !dense_bf16);
        // Router stays F32 (matches reference GGUF and Basalt: ~1.1 MiB/layer, exact top-k routing).
        add_f32(b, ck, e + "ffn_gate_inp.weight", p + "mlp.gate.weight", false, {(uint64_t) kEmb, (uint64_t) kExperts});
        add_f32(b, ck, e + "attn_q_clip.weight", p + "attn.q_l2_clip.scale", false, {(uint64_t) 128, (uint64_t) 24});
        add_f32(b, ck, e + "attn_rel_clip.weight", p + "attn.rel_l2_clip.scale", false, {(uint64_t) 16, (uint64_t) 24});
        add_f32(b, ck, e + "attn_rel_bias.weight", p + "attn.rel_logits_proj.proj", false, {(uint64_t) 16, (uint64_t) 1024});
        add_f32(b, ck, e + "ffn_norm.weight", p + "mlp_norm.weight", false, {kEmb});
        add_f32(b, ck, e + "exp_probs_b.bias", p + "mlp.gate.bias", false, {kExperts});
        if (swa[(size_t) l]) {
            add_f32(b, ck, e + "attn_norm.weight", p + "attn_norm.weight", false, {kEmb});
            add_conv_static(b, ck, e + "attn_k_conv.weight", p + "attn.k_sconv.weight", false);
            add_conv_static(b, ck, e + "attn_v_conv.weight", p + "attn.v_sconv.weight", false);
            if (l > 0) add_f32(b, ck, e + "attn_res_query.weight", "model.llm.attn_res.attn_queries." + std::to_string(l - 1),
                               false, {kEmb});
        } else {
            add_f32(b, ck, e + "attn_q_inp_norm.weight", p + "q_input_norm.weight", false, {kEmb});
            add_f32(b, ck, e + "attn_k_inp_norm.weight", p + "k_input_norm.weight", false, {kEmb});
            add_f32(b, ck, e + "attn_v_inp_norm.weight", p + "v_input_norm.weight", false, {kEmb});
            add_conv_static(b, ck, e + "attn_k_conv.weight", p + "attn.k_sconv.static_w", true);
            add_conv_static(b, ck, e + "attn_v_conv.weight", p + "attn.v_sconv.static_w", true);
            add_conv_proj(b, ck, e + "attn_k_conv_proj.weight", p + "attn.k_sconv.weight_proj", !dense_bf16);
            add_conv_proj(b, ck, e + "attn_v_conv_proj.weight", p + "attn.v_sconv.weight_proj", !dense_bf16);
            // a FULL block's residual query is the [3, H] mix of the three block-start streams, and
            // `attn_queries.i` feeds block i + 1 (block 0 has no attention mix) - so block l takes queries l - 1
            add_f32(b, ck, e + "attn_res_query.weight",
                    "model.llm.attn_res.attn_queries." + std::to_string(l - 1), false,
                    {(uint64_t) kEmb, (uint64_t) 3});
        }
        add_conv_static(b, ck, e + "attn_post_conv.weight", p + "attn_sconv.weight", false);
        add_conv_static(b, ck, e + "ffn_post_conv.weight", p + "mlp_sconv.weight", false);
        add_f32(b, ck, e + "ffn_res_query.weight", "model.llm.attn_res.mlp_queries." + std::to_string(l), false, {kEmb});
        if (l >= 6 && l < 18) {
            static const char* const streams[4] = {"attn", "k", "v", "mlp"};
            // `control()`: down is [rank][2 * NE] over the concatenated (cur, msg) pair, and gain / forget are
            // [NE][rank] over the low-rank code - the engine's ne0 is the contiguous one, i.e. 2 * NE and rank
            for (int s = 0; s < 4; ++s)
                for (const char* part : {"down", "gain", "forget"})
                    add_f32(b, ck, e + "loop_" + streams[s] + "_" + part + ".weight",
                            p + "controllers." + streams[s] + "." + part + "_weight", false,
                            std::string(part) == "down" ? std::vector<uint64_t>{(uint64_t) (2 * kEmb), (uint64_t) 64}
                                                        : std::vector<uint64_t>{(uint64_t) 64, (uint64_t) kEmb});
        }
        add_experts_any(b, ck, l, mx_layers);
    }
    b.mx_layers = mx_layers;
    return b;
}

}  // namespace

/// Convert the checkpoint at `dir` into the model the engine reads.  `err` gets the sentence on failure.
std::shared_ptr<const strata::GgufModel> open(const std::string& dir, bool dense_bf16, std::string& err) {
    try {
        strata::NativeCheckpoint ck(dir);
        ck.check_geometry(err);
        if (!err.empty()) return nullptr;
        Built built = build(ck, dense_bf16);
        if (!built.mx_layers.empty())
            std::fprintf(stderr,
                         "inkling2: native checkpoint: layers %s carried MXFP8 experts, requantized once at load to "
                         "the same NVFP4 blocks as the rest (one expert path for every layer)\n",
                         built.mx_layers.c_str());
        // the synthetic shard names its payloads positionally: one pointer per tensor, in the same order, into the
        // buffers `keep` owns (so the GgufModel's lifetime and the payloads' are one)
        for (const auto& buf : built.keep) built.shard.data.push_back(buf->data());
        std::vector<strata::GgufFile::Synth> shards;
        shards.push_back(std::move(built.shard));
        auto keep = std::make_shared<std::vector<std::shared_ptr<std::vector<uint8_t>>>>(std::move(built.keep));
        auto model = std::make_shared<strata::GgufModel>(std::move(shards));
        // a deleter that holds the payloads until the model is gone
        struct Holder {
            std::shared_ptr<const strata::GgufModel> model;
            std::shared_ptr<std::vector<std::shared_ptr<std::vector<uint8_t>>>> keep;
        };
        auto h = std::make_shared<Holder>();
        h->model = model;
        h->keep = keep;
        return std::shared_ptr<const strata::GgufModel>(h, model.get());
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

}  // namespace strata::inkling2native
