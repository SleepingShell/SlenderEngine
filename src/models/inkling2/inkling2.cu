// src/models/inkling2/inkling2.cu - Inkling 2 Mini (GGUF architecture inkling2), moved verbatim out of
// src/qwen35/q36_engine.cu by MR-5.
//
// Three parts, in the order the old file had them:
//   * load_inkling2: the family's geometry and tensor check, then (with STRATA_INK2_IDS) the native host forward;
//   * namespace ink2: the verified host forward (INK-6), the oracle every later step is measured against;
//   * InkBackend / InkSession: the runtime contract over that forward (MR-4), whose Session re-runs the whole
//     sequence per call.  MR-6 gives it per-application state; this path then stays as --inkling-replay.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/models/backends.hpp"     // kNeedsLegacyPath
#include "strata/models/inkling2.hpp"     // inkling2_open
#include "strata/runtime/backend.hpp"
#include "strata/runtime/cli.hpp"         // runtime::model_path
#include "memory/detail.hpp"              // CK
#include "models/inkling2/inkling2.hpp"
#include "models/model_types.hpp"

namespace ink2 {
int run_from_env(const strata::GgufModel& gm);   // INK-6, defined below
}

namespace strata::models {

/// Inkling 2 Mini (inkling2): 24 physical blocks; the loop core [loop.core_start, loop.core_end) runs num_loops
/// times, so one token walks 24 + (passes - 1) * core blocks from 24 weight sets. 128 experts, top 8; relative
/// position bias with L2 clips and no RoPE; sliding window on the local blocks, full attention on four.
bool load_inkling2(Model& m, std::string& err) {
    const strata::GgufModel& gm = *m.file;
    const strata::GgufFile& meta = gm.meta();
    const std::string p = "inkling2.";
    auto num = [&](const char* k, double dflt) {
        const strata::MetaValue* v = meta.get(p + k);
        return v && v->is_num() ? v->num() : dflt;
    };
    auto arr = [&](const char* k, int n, std::vector<int>& out) {
        const strata::MetaValue* v = meta.get(p + k);
        if (!v) return false;
        out.assign((size_t) n, 0);
        if (v->type == strata::MetaType::ARRAY) {
            if ((int) v->items.size() < n) return false;
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->items[(size_t) i].u;
        } else
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->u;
        return true;
    };
    auto& g = m.g;
    g = strata::core::ModelGeometry{};
    g.family = strata::ModelFamily::Unknown;

    const int n_blocks = (int) num("block_count", 0);
    m.loop_start  = (int) num("loop.core_start", 0);
    m.loop_end    = (int) num("loop.core_end", 0);
    m.loop_passes = (int) num("num_loops", 1);
    m.loop_rank   = (int) num("loop.gate_rank", 0);
    // the file counts every application of a looped block; the weights exist once
    const int n_phys = n_blocks - (m.loop_passes - 1) * (m.loop_end - m.loop_start);
    if (m.loop_passes < 1 || m.loop_end <= m.loop_start || m.loop_rank <= 0 || n_phys <= 0 || n_phys % 6) {
        err = "inkling2: invalid loop state";
        return false;
    }
    g.n_layers = n_phys;
    g.n_embd   = (int64_t) num("embedding_length", 0);
    g.n_expert = (int64_t) num("expert_count", 0);
    m.top_k    = (int64_t) num("expert_used_count", 0);
    g.n_expert_used = m.top_k;
    g.n_ff     = (int64_t) num("expert_feed_forward_length", 0);
    g.n_ff_shexp = 0;   // no shared expert, no dense FFN beside the experts
    g.head_dim = (int) num("attention.key_length", 0);
    m.eps      = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    m.window   = (int) num("attention.sliding_window", 0);
    m.softcap  = (float) num("final_logit_softcapping", 0);
    m.rope_base = 0.f;   // no RoPE: a relative position bias carries the positions
    m.n_rot = 0;
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens")) g.n_vocab = (int64_t) v->count;
    g.ssm_state_size = g.ssm_k_heads = g.ssm_v_heads = g.ssm_d_conv = g.ssm_conv_channels = g.ssm_value_dim = 0;
    g.idx_q_heads = g.idx_key_dim = g.hc = g.hc_lr = 0;
    g.n_mtp_layers = 0;
    g.qsa_interval = 1;
    std::vector<int> nh, nkv, pat;
    if (!arr("attention.head_count", n_phys, nh) || !arr("attention.head_count_kv", n_phys, nkv) ||
        !arr("attention.sliding_window_pattern", n_phys, pat)) {
        err = "inkling2: per-layer attention arrays missing";
        return false;
    }
    g.n_head = *std::max_element(nh.begin(), nh.end());
    g.n_head_kv = *std::max_element(nkv.begin(), nkv.end());
    g.n_rot = 0;
    if (g.n_layers != 24 || g.n_embd != 2304 || g.n_expert != 128 || m.top_k != 8 || g.n_ff != 1152 ||
        g.head_dim != 128 || g.n_head != 24 || g.n_head_kv != 8 || m.window != 1024 || g.n_vocab <= 0) {
        err = "inkling2: a geometry this engine does not take";
        return false;
    }
    m.arch = Model::Arch::Inkling2;
    m.has_mtp = false;

    // the tensors the definition needs, checked by name and count before INK-2 wires them into the layers
    size_t found = 0, missing = 0, checked = 0;
    auto want = [&](const std::string& name) {
        ++checked;
        size_t sh = 0;
        if (gm.find(name, &sh) != nullptr) { ++found; return; }
        if (missing < 8) std::fprintf(stderr, "strata-q36: inkling2: missing %s\n", name.c_str());
        ++missing;
    };
    want("token_embd.weight");
    want("token_embd_norm.weight");
    want("output.weight");
    want("output_norm.weight");
    want("output_res_query.weight");
    want("loop_res_query.weight");
    want("loop_kv_res_query.weight");
    for (int i = 0; i < n_phys; ++i) {
        const bool swa = pat[(size_t) i] != 0;
        const bool core = i >= m.loop_start && i < m.loop_end;
        const std::string b = "blk." + std::to_string(i) + ".";
        for (const char* k : { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                               "attn_gate.weight", "attn_q_clip.weight", "attn_sink_proj.weight", "attn_rel.weight",
                               "attn_rel_bias.weight", "attn_rel_clip.weight", "attn_k_conv.weight",
                               "attn_v_conv.weight", "attn_post_conv.weight", "ffn_post_conv.weight", "ffn_norm.weight",
                               "ffn_gate_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_inp.weight",
                               "exp_probs_b.bias", "ffn_res_query.weight" })
            want(b + k);
        if (i > 0) want(b + "attn_res_query.weight");
        if (swa) {
            want(b + "attn_norm.weight");
        } else {
            for (const char* k : { "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
                                   "attn_k_conv_proj.weight", "attn_v_conv_proj.weight" })
                want(b + k);
        }
        if (core)
            for (const char* k : { "loop_attn_down.weight", "loop_attn_gain.weight", "loop_attn_forget.weight",
                                   "loop_k_down.weight", "loop_k_gain.weight", "loop_k_forget.weight",
                                   "loop_v_down.weight", "loop_v_gain.weight", "loop_v_forget.weight",
                                   "loop_mlp_down.weight", "loop_mlp_gain.weight", "loop_mlp_forget.weight" })
                want(b + k);
    }
    if (missing) {
        err = "inkling2: " + std::to_string(missing) + " of " + std::to_string(checked) + " tensors not found";
        return false;
    }
    std::fprintf(stderr,
                 "strata-q36: inkling2 load check: %d physical blocks, loop core [%d, %d) x%d = %d applications, "
                 "%lld experts top %lld, n_embd %lld, %lld heads / %lld kv x %d, window %d, %zu tensors checked\n",
                 n_phys, m.loop_start, m.loop_end, m.loop_passes,
                 n_phys + (m.loop_passes - 1) * (m.loop_end - m.loop_start), (long long) g.n_expert,
                 (long long) m.top_k, (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv, g.head_dim,
                 m.window, checked);
    std::fprintf(stderr, "strata-q36: the Inkling 2 forward is not in this build yet (INK-2)\n");
    // INK-6: with STRATA_INK2_IDS set, run the native host forward instead of stopping here.
    ink2::run_from_env(gm);
    std::exit(0);
}

}  // namespace strata::models

// =====================================================================================================
// INK-6: the Inkling 2 forward, host side, correctness first.
//
// Every formula here is the one verified numerically against llama.cpp's graph trace and then against the
// eight non-instrumented INK-0 logit files (memtools/inkling/ink2_forward.py reproduces all eight argmax).
// This is deliberately not a CUDA kernel: the point is a native path that is provably right, reusing the
// GGUF reader and the artifact dequantizers.  Speed work is INK-7.
//
// Layouts.  A weight tensor in the file has shape [ne0 = in, ne1 = out, ...] with ne0 contiguous, so it
// reads as W[out][in].  Activations here are column-per-token, X[in][token].
// =====================================================================================================
namespace ink2 {

constexpr int NE = 2304, NHEADS = 24, NKVH = 8, HD = 128, NCONV = 4;
constexpr int NPHYS = 24, CORE0 = 6, CORE1 = 18, NPASS = 3;
constexpr int NEXP = 128, TOPK = 8, NFF = 1152, RELLEN = 16, RELEXT = 1024;
constexpr int N_VOCAB_UNPADDED = 200058;
constexpr float QKCLIP = 22.627416997969522f, RELCLIP = 8.0f, WSCALE = 8.0f;
constexpr float SITU_BETA = 4.0f, SITU_LB = 25.0f, SOFTCAP = 30.0f, EPS = 1e-6f;

/// block geometry per ggml type, for the types this model carries
bool blk_geom(uint32_t t, int& elems, int& bytes) {
    switch (t) {
    case 0:  elems = 1;   bytes = 4;   return true;   // F32
    case 1:  elems = 1;   bytes = 2;   return true;   // F16
    case 30: elems = 1;   bytes = 2;   return true;   // BF16 (this reader's id; attn_sink_proj uses it)
    case 6:  elems = 32;  bytes = 22;  return true;   // Q5_0
    case 8:  elems = 32;  bytes = 34;  return true;   // Q8_0
    case 12: elems = 256; bytes = 144; return true;   // Q4_K
    case 13: elems = 256; bytes = 176; return true;   // Q5_K
    case 14: elems = 256; bytes = 210; return true;   // Q6_K
    case 20: elems = 32;  bytes = 18;  return true;   // IQ4_NL
    case 23: elems = 256; bytes = 136; return true;   // IQ4_XS
    case 40: elems = 64;  bytes = 36;  return true;   // NVFP4
    default: return false;
    }
}

/// NVFP4: 64 values are 4 UE4M3 sub-block scales then 32 bytes of E2M1 codes; per sub-block the 16 codes
/// are 8 low nibbles then 8 high nibbles, the codes are the doubled MXFP4 table and the scale carries a
/// further 0.5 (the ggml convention; see gguf-py quants.NVFP4).
inline float ue4m3(unsigned x) {
    const unsigned e = (x >> 3) & 0xF, m = x & 0x7;
    if (x == 0 || x == 0x7F) return 0.0f;
    const float raw = (e == 0) ? (float) m * 1.953125e-3f                  // m * 2^-9
                               : (1.0f + (float) m / 8.0f) * std::pow(2.0f, (int) e - 7);
    return raw * 0.5f;
}
inline float e2m1(unsigned c) {
    static const float t[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f,
                                0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    return t[c & 15];
}

void dequant_nvfp4(const uint8_t* src, float* out, long n) {
    for (long b = 0; b < n / 64; ++b) {
        const uint8_t* q = src + b * 36;
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3(q[s]);
            const uint8_t* codes = q + 4 + s * 8;
            for (int j = 0; j < 8; ++j) out[b * 64 + s * 16 + j] = d * e2m1(codes[j] & 0x0F);
            for (int j = 0; j < 8; ++j) out[b * 64 + s * 16 + 8 + j] = d * e2m1(codes[j] >> 4);
        }
    }
}

/// dequantize `n` contiguous values of `type` (`n` a whole number of blocks)
void dequant(uint32_t type, const uint8_t* src, float* out, long n) {
    if (type == 40) { dequant_nvfp4(src, out, n); return; }
    int el = 0, by = 0;
    if (!blk_geom(type, el, by)) {
        std::fprintf(stderr, "ink2: unsupported tensor type %u (%s)\n", type, strata::ggml_type_name(type));
        std::exit(1);
    }
    for (long i = 0; i < n; i += el) {
        const uint8_t* b = src + (i / el) * by;
        switch (type) {
        case 0:  strata::dequantize_f32(b, out + i, (int) el); break;
        case 1:  strata::dequantize_f16(b, out + i, (int) el); break;
        case 30: strata::dequantize_bf16(b, out + i, (int) el); break;
        case 8:  strata::dequantize_q8_0(b, out + i); break;
        case 6:  strata::dequantize_q5_0(b, out + i); break;
        case 12: strata::dequantize_q4_K(b, out + i); break;
        case 13: strata::dequantize_q5_K(b, out + i); break;
        case 14: strata::dequantize_q6_K(b, out + i); break;
        case 20: strata::dequantize_iq4_nl(b, out + i); break;
        case 23: strata::dequantize_iq4_xs(b, out + i); break;
        default: std::exit(1);
        }
    }
}

/// row-major dense matrix, `r` rows and `c` columns
struct M {
    int r = 0, c = 0;
    std::vector<float> a;
    M() = default;
    M(int r_, int c_) : r(r_), c(c_), a((size_t) r_ * c_, 0.0f) {}
    float& operator()(int i, int j) { return a[(size_t) i * c + j]; }
    float operator()(int i, int j) const { return a[(size_t) i * c + j]; }
};

int thread_count() {
    static const int n = (int) std::max(1u, std::thread::hardware_concurrency());
    return n;
}

/// W[rows][k] * X[k][cols] -> [rows][cols], split over rows with plain threads (this build has no OpenMP)
M mul(const M& W, const M& X) {
    M Y(W.r, X.c);
    const int T = std::max(1, std::min(thread_count(), W.r));
    auto work = [&](int t) {
        const int lo = (int) ((long) W.r * t / T), hi = (int) ((long) W.r * (t + 1) / T);
        for (int i = lo; i < hi; ++i) {
            const float* w = &W.a[(size_t) i * W.c];
            float* y = &Y.a[(size_t) i * X.c];
            for (int j = 0; j < X.c; ++j) y[j] = 0.0f;
            for (int k = 0; k < W.c; ++k) {
                const float wv = w[k];
                if (wv == 0.0f) continue;
                const float* x = &X.a[(size_t) k * X.c];
                for (int j = 0; j < X.c; ++j) y[j] += wv * x[j];
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < T; ++t) th.emplace_back(work, t);
    work(0);
    for (auto& x : th) x.join();
    return Y;
}

inline float sig_(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/// weighted rms over the row axis, per token; `w` is [1][r]
M rmsnorm(const M& X, const M& w) {
    M Y(X.r, X.c);
    for (int j = 0; j < X.c; ++j) {
        float ss = 0.0f;
        for (int i = 0; i < X.r; ++i) ss += X(i, j) * X(i, j);
        const float inv = 1.0f / std::sqrt(ss / (float) X.r + EPS);
        for (int i = 0; i < X.r; ++i) Y(i, j) = X(i, j) * inv * w(0, i);
    }
    return Y;
}

/// unweighted rms over the row axis, per token
M rmsplain(const M& X) {
    M Y(X.r, X.c);
    for (int j = 0; j < X.c; ++j) {
        float ss = 0.0f;
        for (int i = 0; i < X.r; ++i) ss += X(i, j) * X(i, j);
        const float inv = 1.0f / std::sqrt(ss / (float) X.r + EPS);
        for (int i = 0; i < X.r; ++i) Y(i, j) = X(i, j) * inv;
    }
    return Y;
}

/// L2 clip each group of `group` rows to at most `threshold`, after the optional per-group scale
void l2clip_rows(M& X, int group, const M* scale, float threshold) {
    for (int j = 0; j < X.c; ++j) {
        for (int g = 0; g < X.r / group; ++g) {
            if (scale)
                for (int i = 0; i < group; ++i) X(g * group + i, j) *= (*scale)(g, i);
            float ss = 0.0f;
            for (int i = 0; i < group; ++i) ss += X(g * group + i, j) * X(g * group + i, j);
            const float f = std::min(1.0f, threshold / (std::sqrt(ss) + 1e-6f));
            if (f < 1.0f)
                for (int i = 0; i < group; ++i) X(g * group + i, j) *= f;
        }
    }
}

/// static short conv with the residual: (x + sum_k w[:,k] x[t-(n_conv-1-k)]) / sqrt(n_conv+1)
M conv_static(const M& X, const M& w) {
    M Y(X.r, X.c);
    for (int j = 0; j < X.c; ++j)
        for (int i = 0; i < X.r; ++i) {
            float acc = X(i, j);
            for (int k = 0; k < NCONV; ++k) {
                const int src = j - (NCONV - 1 - k);
                if (src >= 0) acc += w(i, k) * X(i, src);
            }
            Y(i, j) = acc / std::sqrt((float) NCONV + 1.0f);
        }
    return Y;
}

/// full-attention K/V: static taps plus the input-dependent taps, residual over sqrt(2*n_conv+1).  The tap
/// tensor is [NCONV*NKVH][tokens] with ne0 fastest, so the tap index is lag + NCONV*head, and the dynamic
/// window reads x[t - lag] - the opposite convention to the static taps.
M conv_dynamic(const M& P, const M& w, const M& dyn) {
    M Y(P.r, P.c);
    const int per_head = P.r / NKVH;
    for (int j = 0; j < P.c; ++j)
        for (int i = 0; i < P.r; ++i) {
            float acc = P(i, j);
            for (int k = 0; k < NCONV; ++k) {
                const int src = j - (NCONV - 1 - k);
                if (src >= 0) acc += w(i, k) * P(i, src);
            }
            const int head = i / per_head;
            for (int lag = 0; lag < NCONV; ++lag) {
                const int src = j - lag;
                if (src >= 0) acc += dyn(lag + NCONV * head, j) * P(i, src);
            }
            Y(i, j) = acc / std::sqrt(2.0f * NCONV + 1.0f);
        }
    return Y;
}

/// depth mix over the bank plus the current stream: rms over ne0 per token, a learned query softmaxed over
/// the depth axis, and the result mixed.  Returns [nq*NE][tokens].
M mix_states(const std::vector<M>& bank, const M& cur, const M& query, int nq) {
    const int depth = (int) bank.size() + 1, e = cur.r, n = cur.c;
    std::vector<M> st;
    st.reserve((size_t) depth);
    for (size_t i = bank.size(); i-- > 0;) st.push_back(rmsplain(bank[i]));   // reversed bank
    st.push_back(rmsplain(cur));
    M res(nq * e, n);
    for (int k = 0; k < nq; ++k)
        for (int j = 0; j < n; ++j) {
            std::vector<double> sc((size_t) depth);
            double mx = 0.0;
            for (int d = 0; d < depth; ++d) {
                double acc = 0.0;
                for (int i = 0; i < e; ++i) acc += (double) st[(size_t) d](i, j) * (double) query(k, i);
                sc[(size_t) d] = acc / std::sqrt((double) e);
                mx = std::max(mx, sc[(size_t) d]);
            }
            double den = 0.0;                                              // no virtual zero sink on the depth axis
            for (double v : sc) den += std::exp(v - mx);
            for (int i = 0; i < e; ++i) {
                double acc = 0.0;
                for (int d = 0; d < depth; ++d) acc += std::exp(sc[(size_t) d] - mx) * (double) st[(size_t) d](i, j);
                res(k * e + i, j) = (float) (acc / den);
            }
        }
    return res;
}

/// (1 - forget) * cur + gain * message, both gates tanh of a rank-64 projection of the two rms norms
M control(const M& cur, const M& msg, const M& down, const M& gainw, const M& forgetw) {
    M cat(2 * cur.r, cur.c);
    const M rc = rmsplain(cur), rm = rmsplain(msg);
    for (int i = 0; i < cur.r; ++i)
        for (int j = 0; j < cur.c; ++j) { cat(i, j) = rc(i, j); cat(cur.r + i, j) = rm(i, j); }
    const M g = mul(down, cat);
    const M gain = mul(gainw, g), forget = mul(forgetw, g);
    M out(cur.r, cur.c);
    for (int i = 0; i < cur.r; ++i)
        for (int j = 0; j < cur.c; ++j)
            out(i, j) = (1.0f - std::tanh(forget(i, j))) * cur(i, j) + std::tanh(gain(i, j)) * msg(i, j);
    return out;
}

/// file access: whole tensors cached as f32, expert slices dequantized on demand
struct Src {
    const strata::GgufModel& gm;
    std::unordered_map<std::string, M> w;
    std::unordered_map<std::string, std::vector<float>> v;
    std::unordered_map<std::string, M> experts;

    explicit Src(const strata::GgufModel& g) : gm(g) {}

    bool has(const std::string& n) const { return gm.find(n, nullptr) != nullptr; }

    const strata::TensorInfo& info(const std::string& n, size_t* sh) const {
        const auto* t = gm.find(n, sh);
        if (!t) {
            std::fprintf(stderr, "ink2: missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return *t;
    }

    /// a 2-D weight as [ne1][ne0]; a 1-D tensor becomes a single row
    const M& W(const std::string& n) {
        const auto it = w.find(n);
        if (it != w.end()) return it->second;
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const long elems = (long) t.elements();
        const int cols = (int) t.shape[0];
        M m((int) (elems / cols), cols);
        dequant(t.type, gm.shard(sh).tensor_data(t), m.a.data(), elems);
        return w.emplace(n, std::move(m)).first->second;
    }

    const std::vector<float>& V(const std::string& n) {
        const auto it = v.find(n);
        if (it != v.end()) return it->second;
        const M& m = W(n);
        return v.emplace(n, m.a).first->second;
    }

    /// expert `e` of a 3-D expert tensor, as [ne1][ne0]
    const M& E(const std::string& n, int e) {
        const std::string key = n + "#" + std::to_string(e);
        const auto it = experts.find(key);
        if (it != experts.end()) return it->second;
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const int nin = (int) t.shape[0], nout = (int) t.shape[1];
        int el = 0, by = 0;
        if (!blk_geom(t.type, el, by)) {
            std::fprintf(stderr, "ink2: bad expert quant type %u\n", t.type);
            std::exit(1);
        }
        const size_t row_bytes = (size_t) (nin / el) * by;
        const uint8_t* base = gm.shard(sh).tensor_data(t) + (size_t) e * (size_t) nout * row_bytes;
        M m(nout, nin);
        for (int r = 0; r < nout; ++r) dequant(t.type, base + (size_t) r * row_bytes, &m.a[(size_t) r * nin], nin);
        return experts.emplace(key, std::move(m)).first->second;
    }

    /// one row of a weight tensor dotted with `vec`, without materializing the whole tensor (the 201k-row head)
    float row_dot(const std::string& n, int row, const float* vec) {
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const int nin = (int) t.shape[0];
        int el = 0, by = 0;
        blk_geom(t.type, el, by);
        const size_t row_bytes = (size_t) (nin / el) * by;
        const uint8_t* src = gm.shard(sh).tensor_data(t) + (size_t) row * row_bytes;
        std::vector<float> tmp((size_t) nin);
        dequant(t.type, src, tmp.data(), nin);
        double acc = 0.0;
        for (int i = 0; i < nin; ++i) acc += (double) tmp[(size_t) i] * (double) vec[i];
        return (float) acc;
    }

    /// one row of a quantized embedding table
    void emb_row(const std::string& n, int row, float* out) {
        size_t sh = 0;
        const auto& t = info(n, &sh);
        const int nin = (int) t.shape[0];
        int el = 0, by = 0;
        blk_geom(t.type, el, by);
        const size_t row_bytes = (size_t) (nin / el) * by;
        dequant(t.type, gm.shard(sh).tensor_data(t) + (size_t) row * row_bytes, out, nin);
    }

    void clear_experts() { experts.clear(); }
};

struct Block {
    M q, k, v, out, gate, qclip, sink, rel, relbias, relclip;
    M kconv, vconv, postconv, ffnpostconv, ffnnorm, router, resq, ffnresq, attn_norm;
    M qn, kn, vn, kconvp, vconvp;
    M ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    bool swa = true;

    void load(Src& s, int phys) {
        const std::string p = "blk." + std::to_string(phys) + ".";
        q = s.W(p + "attn_q.weight");
        k = s.W(p + "attn_k.weight");
        v = s.W(p + "attn_v.weight");
        out = s.W(p + "attn_output.weight");
        gate = s.W(p + "attn_gate.weight");
        qclip = s.W(p + "attn_q_clip.weight");
        sink = s.W(p + "attn_sink_proj.weight");
        rel = s.W(p + "attn_rel.weight");
        relbias = s.W(p + "attn_rel_bias.weight");
        relclip = s.W(p + "attn_rel_clip.weight");
        kconv = s.W(p + "attn_k_conv.weight");
        vconv = s.W(p + "attn_v_conv.weight");
        postconv = s.W(p + "attn_post_conv.weight");
        ffnpostconv = s.W(p + "ffn_post_conv.weight");
        ffnnorm = s.W(p + "ffn_norm.weight");
        router = s.W(p + "ffn_gate_inp.weight");
        ffnresq = s.W(p + "ffn_res_query.weight");
        swa = !(phys == 5 || phys == 11 || phys == 17 || phys == 23);
        if (swa) {
            attn_norm = s.W(p + "attn_norm.weight");
        } else {
            qn = s.W(p + "attn_q_inp_norm.weight");
            kn = s.W(p + "attn_k_inp_norm.weight");
            vn = s.W(p + "attn_v_inp_norm.weight");
            kconvp = s.W(p + "attn_k_conv_proj.weight");
            vconvp = s.W(p + "attn_v_conv_proj.weight");
        }
        if (phys > 0) resq = s.W(p + "attn_res_query.weight");
        // the cross-pass control exists on the loop core only
        if (phys >= CORE0 && phys < CORE1) {
            static const char* names[4] = {"attn_", "k_", "v_", "mlp_"};
            for (int c = 0; c < 4; ++c) {
                const std::string pre = p + "loop_" + names[c];
                ctrl_down[c] = s.W(pre + "down.weight");
                ctrl_gain[c] = s.W(pre + "gain.weight");
                ctrl_forget[c] = s.W(pre + "forget.weight");
            }
        }
    }
};

struct Ctx {
    Src src;
    std::vector<Block> blocks;
    M res_q, res_kv, out_res_q, out_norm, tok_norm;
    std::string path_emb, path_head;

    explicit Ctx(const strata::GgufModel& g) : src(g) {}

    void load() {
        blocks.resize(NPHYS);
        for (int i = 0; i < NPHYS; ++i) blocks[(size_t) i].load(src, i);
        res_q = src.W("loop_res_query.weight");
        res_kv = src.W("loop_kv_res_query.weight");
        out_res_q = src.W("output_res_query.weight");
        out_norm = src.W("output_norm.weight");
        tok_norm = src.W("token_embd_norm.weight");
        path_emb = "token_embd.weight";
        path_head = "output.weight";
    }

    /// the four message queries of a core layer: [res_q[2i], res_kv[2i], res_kv[2i+1], res_q[2i+1]]
    M msg_query(int ip) const {
        const int i = ip - CORE0;
        M q(4, NE);
        for (int k = 0; k < NE; ++k) {
            q(0, k) = res_q(2 * i, k);
            q(1, k) = res_kv(2 * i, k);
            q(2, k) = res_kv(2 * i + 1, k);
            q(3, k) = res_q(2 * i + 1, k);
        }
        return q;
    }
};

/// one application of a layer; `il` is the cache slot (weights from layer_phys), `ip` the logical index
M run_layer(Ctx& c, int il, int ip, const M& cur, std::vector<M>& bank, const M* messages) {
    const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
    const Block& b = c.blocks[(size_t) phys];
    const int nt = cur.c;
    const M inpSA = cur;
    c.src.clear_experts();

    M inputs[3] = {cur, cur, cur};
    if (ip > 0) {
        const int nq = b.swa ? 1 : 3;
        const M mixed = mix_states(bank, cur, b.resq, nq);
        for (int j = 0; j < 3; ++j) {
            M part(NE, nt);
            const int row = b.swa ? 0 : j;
            for (int i = 0; i < NE; ++i)
                for (int t = 0; t < nt; ++t) part(i, t) = mixed(row * NE + i, t);
            inputs[j] = std::move(part);
        }
    }
    if (messages) {
        static const char* names[4] = {"attn_", "k_", "v_", "mlp_"};
        (void) names;
        for (int j = 0; j < 3; ++j) {
            M msg(NE, nt);
            for (int i = 0; i < NE; ++i)
                for (int t = 0; t < nt; ++t) msg(i, t) = (*messages)(j * NE + i, t);
            inputs[j] = control(inputs[j], msg, b.ctrl_down[j], b.ctrl_gain[j], b.ctrl_forget[j]);
        }
    }

    M xi[3];
    if (b.swa) {
        if (messages) {
            for (int j = 0; j < 3; ++j) xi[j] = rmsnorm(inputs[j], b.attn_norm);
        } else {
            xi[0] = rmsnorm(inputs[0], b.attn_norm);
            xi[1] = xi[0];
            xi[2] = xi[0];
        }
    } else {
        xi[0] = rmsnorm(inputs[0], b.qn);
        xi[1] = rmsnorm(inputs[1], b.kn);
        xi[2] = rmsnorm(inputs[2], b.vn);
    }

    M Q = mul(b.q, xi[0]);
    l2clip_rows(Q, HD, &b.qclip, QKCLIP);
    const M Pk = mul(b.k, xi[1]), Pv = mul(b.v, xi[2]);
    M K, V;
    if (b.swa) {
        K = conv_static(Pk, b.kconv);
        V = conv_static(Pv, b.vconv);
    } else {
        const M dk = mul(b.kconvp, xi[1]), dv = mul(b.vconvp, xi[2]);
        K = conv_dynamic(Pk, b.kconv, dk);
        V = conv_dynamic(Pv, b.vconv, dv);
    }
    l2clip_rows(K, HD, nullptr, QKCLIP);
    for (int t = 0; t < nt; ++t)
        for (int h = 0; h < NKVH; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < HD; ++d) ss += V(h * HD + d, t) * V(h * HD + d, t);
            const float inv = 1.0f / std::sqrt(ss / (float) HD + EPS);
            for (int d = 0; d < HD; ++d) V(h * HD + d, t) *= inv;
        }
    M R = mul(b.rel, xi[0]);
    l2clip_rows(R, RELLEN, &b.relclip, RELCLIP);

    const M sink = mul(b.sink, xi[0]);
    M attn(NHEADS * HD, nt);
    for (int t = 0; t < nt; ++t)
        for (int h = 0; h < NHEADS; ++h) {
            const int kvh = h / (NHEADS / NKVH);
            const int lo = b.swa ? std::max(0, t - RELEXT + 1) : 0;
            const int n_k = t - lo + 1;
            std::vector<double> sc((size_t) n_k);
            double mx = 0.0;
            for (int j = lo; j <= t; ++j) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += (double) Q(h * HD + d, t) * (double) K(kvh * HD + d, j);
                const int dist = t - j;
                const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
                double bias = 0.0;
                for (int r = 0; r < RELLEN; ++r) bias += (double) b.relbias(row, r) * (double) R(h * RELLEN + r, t);
                sc[(size_t) (j - lo)] = dot / std::sqrt((double) HD) + bias - (double) sink(h, t);
                mx = std::max(mx, sc[(size_t) (j - lo)]);
            }
            double den = std::exp(-mx);                       // the virtual zero-logit sink
            for (double v : sc) den += std::exp(v - mx);
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int j = lo; j <= t; ++j)
                    acc += std::exp(sc[(size_t) (j - lo)] - mx) * (double) V(kvh * HD + d, j);
                attn(h * HD + d, t) = (float) (acc / den);
            }
        }

    const M ag = mul(b.gate, xi[0]);
    for (int i = 0; i < attn.r; ++i)
        for (int t = 0; t < nt; ++t) attn(i, t) *= sig_(ag(i, t));
    M post = conv_static(mul(b.out, attn), b.postconv);
    const bool group_start = (ip % 6 == 0);
    if (group_start) {
        bank.push_back(inpSA);                               // the bank records each block-start stream
    } else {
        for (int i = 0; i < NE; ++i)
            for (int t = 0; t < nt; ++t) post(i, t) += inpSA(i, t);
    }
    const M ffn_inp = post;

    M cur2 = mix_states(bank, ffn_inp, b.ffnresq, 1);
    if (messages) {
        M msg(NE, nt);
        for (int i = 0; i < NE; ++i)
            for (int t = 0; t < nt; ++t) msg(i, t) = (*messages)(3 * NE + i, t);
        cur2 = control(cur2, msg, b.ctrl_down[3], b.ctrl_gain[3], b.ctrl_forget[3]);
    }
    cur2 = rmsnorm(cur2, b.ffnnorm);

    const std::string p = "blk." + std::to_string(phys) + ".";
    const M logits = mul(b.router, cur2);
    const std::vector<float>& bias = c.src.V(p + "exp_probs_b.bias");
    const bool has_gu_s = c.src.has(p + "ffn_gate_up_exps.scale");
    const bool has_dn_s = c.src.has(p + "ffn_down_exps.scale");
    const M* gu_s = has_gu_s ? &c.src.W(p + "ffn_gate_up_exps.scale") : nullptr;
    const M* dn_s = has_dn_s ? &c.src.W(p + "ffn_down_exps.scale") : nullptr;

    M moe(NE, nt);
    std::vector<int> order((size_t) NEXP);
    for (int t = 0; t < nt; ++t) {
        std::vector<float> pr((size_t) NEXP), pb((size_t) NEXP);
        for (int e = 0; e < NEXP; ++e) {
            pr[(size_t) e] = sig_(logits(e, t));
            pb[(size_t) e] = pr[(size_t) e] + bias[(size_t) e];
        }
        for (int e = 0; e < NEXP; ++e) order[(size_t) e] = e;
        std::partial_sort(order.begin(), order.begin() + TOPK, order.end(),
                          [&](int x, int y) { return pb[(size_t) x] > pb[(size_t) y]; });
        float sum = 0.0f;
        for (int r = 0; r < TOPK; ++r) sum += pr[(size_t) order[(size_t) r]];
        const float denom = std::max(sum, 1e-20f);

        std::vector<double> acc((size_t) NE, 0.0);
        for (int r = 0; r < TOPK; ++r) {
            const int e = order[(size_t) r];
            const float w = pr[(size_t) e] / denom * WSCALE;
            const M& gu = c.src.E(p + "ffn_gate_up_exps.weight", e);
            std::vector<float> g((size_t) gu.r, 0.0f);
            for (int o = 0; o < gu.r; ++o) {
                double d2 = 0.0;
                const float* row = &gu.a[(size_t) o * gu.c];
                for (int k = 0; k < gu.c; ++k) d2 += (double) row[k] * (double) cur2(k, t);
                g[(size_t) o] = (float) d2;
            }
            if (gu_s) for (int o = 0; o < gu.r; ++o) g[(size_t) o] *= (*gu_s)(0, e);
            std::vector<float> act((size_t) NFF);
            for (int o = 0; o < NFF; ++o) {
                const float gv = g[(size_t) o], uv = g[(size_t) (NFF + o)];
                act[(size_t) o] = SITU_BETA * std::tanh(gv / SITU_BETA) * sig_(gv)
                                * (SITU_LB * std::tanh(uv / SITU_LB));
            }
            const M& dn = c.src.E(p + "ffn_down_exps.weight", e);
            for (int o = 0; o < dn.r; ++o) {
                double d2 = 0.0;
                const float* row = &dn.a[(size_t) o * dn.c];
                for (int k = 0; k < dn.c; ++k) d2 += (double) row[k] * (double) act[(size_t) k];
                float v = (float) d2;
                if (dn_s) v *= (*dn_s)(0, e);
                acc[(size_t) o] += (double) v * (double) w;
            }
        }
        for (int i = 0; i < NE; ++i) moe(i, t) = (float) acc[(size_t) i];
    }

    const M ffn_out = conv_static(moe, b.ffnpostconv);
    M res(NE, nt);
    for (int i = 0; i < NE; ++i)
        for (int t = 0; t < nt; ++t) res(i, t) = ffn_inp(i, t) + ffn_out(i, t);
    return res;
}

/// the whole model for one prompt: prelude 0..5, core pass 0 (6..17), passes 1-2 (slots 24..47), then
/// blocks 18..23, then the output mix, the norm, the head and the softcap.  Returns the last token's logits.
std::vector<float> forward_ctx(Ctx& c, const std::vector<int>& ids) {
    const int nt = (int) ids.size();

    M cur(NE, nt);
    std::vector<float> row((size_t) NE);
    for (int t = 0; t < nt; ++t) {
        c.src.emb_row(c.path_emb, ids[(size_t) t], row.data());
        for (int i = 0; i < NE; ++i) cur(i, t) = row[(size_t) i];
    }
    cur = rmsnorm(cur, c.tok_norm);

    std::vector<M> bank;
    for (int il = 0; il < CORE0; ++il) cur = run_layer(c, il, il, cur, bank, nullptr);

    const M prelude = cur;
    const std::vector<M> prelude_bank = bank;
    M bank_out;
    std::vector<M> bank_prev;
    for (int pass = 0; pass < NPASS; ++pass) {
        if (pass > 0) {
            bank_prev.assign(bank.begin() + (long) prelude_bank.size() + 1, bank.end());
            bank_out = cur;
            cur = prelude;
            bank = prelude_bank;
        }
        for (int ip = CORE0; ip < CORE1; ++ip) {
            const int il = pass == 0 ? ip : NPHYS + (pass - 1) * (CORE1 - CORE0) + (ip - CORE0);
            M messages;
            const M* msg = nullptr;
            if (pass > 0) {
                messages = mix_states(bank_prev, bank_out, c.msg_query(ip), 4);
                msg = &messages;
            }
            cur = run_layer(c, il, ip, cur, bank, msg);
        }
    }
    for (int il = CORE1; il < NPHYS; ++il) cur = run_layer(c, il, il, cur, bank, nullptr);

    const M mixed = mix_states(bank, cur, c.out_res_q, 1);
    const M normed = rmsnorm(mixed, c.out_norm);

    std::vector<float> logits((size_t) N_VOCAB_UNPADDED);
    std::vector<float> col((size_t) NE);
    for (int i = 0; i < NE; ++i) col[(size_t) i] = normed(i, nt - 1);
    for (int o = 0; o < N_VOCAB_UNPADDED; ++o) {
        const float x = c.src.row_dot(c.path_head, o, col.data());
        logits[(size_t) o] = SOFTCAP * std::tanh(x / SOFTCAP);
    }
    return logits;
}

std::vector<float> forward(const strata::GgufModel& gm, const std::vector<int>& ids) {
    Ctx c(gm);
    c.load();
    return forward_ctx(c, ids);
}

void dump_bin(const std::string& path, const std::vector<float>& v) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "ink2: cannot open %s for writing (%s)\n", path.c_str(), std::strerror(errno));
        return;
    }
    const size_t n = std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "ink2: wrote %zu of %zu floats to %s\n", n, v.size(), path.c_str());
}

/// reads `STRATA_INK2_IDS` (comma separated token ids) and runs the forward; `STRATA_INK2_DUMP` writes the
/// logits as f32, `STRATA_INK2_STEPS` also generates that many greedy tokens by re-running the sequence
int run_from_env(const strata::GgufModel& gm) {
    const char* ids_s = std::getenv("STRATA_INK2_IDS");
    if (!ids_s || !*ids_s) return 0;
    std::vector<int> ids;
    for (const char* p = ids_s; *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        ids.push_back((int) v);
        p = (*end == ',') ? end + 1 : end;
    }
    if (ids.empty()) return 0;
    if (const char* d = std::getenv("STRATA_INK2_DUMP")) {
        const std::vector<float> lg = forward(gm, ids);
        dump_bin(d, lg);
        int best = 0;
        for (int i = 1; i < (int) lg.size(); ++i) if (lg[(size_t) i] > lg[(size_t) best]) best = i;
        std::fprintf(stderr, "ink2: %d tokens, argmax %d, written to %s\n", (int) ids.size(), best, d);
        return 0;
    }
    const char* steps_env = std::getenv("STRATA_INK2_STEPS");
    const int steps = steps_env ? std::atoi(steps_env) : 0;
    Ctx c(gm);
    c.load();                                            // once, so each decode step does not reload the model
    std::printf("ink2: prompt %d tokens", (int) ids.size());
    for (int step = 0; step <= steps; ++step) {
        const std::vector<float> lg = forward_ctx(c, ids);
        int best = 0;
        for (int i = 1; i < (int) lg.size(); ++i) if (lg[(size_t) i] > lg[(size_t) best]) best = i;
        std::printf(" | step %d argmax %d", step, best);
        std::fflush(stdout);
        if (step < steps) ids.push_back(best);
    }
    std::printf("\n");
    std::printf("ink2: tokens");
    for (int v : ids) std::printf(" %d", v);
    std::printf("\n");
    return 0;
}

}  // namespace ink2

// ---- the Inkling 2 backend (MR-4): the host forward behind the runtime contract --------------------------------
// A Session holds the token sequence and re-runs the whole forward per call - the same shape as STRATA_INK2_STEPS, so
// the logits are the reference's by construction.  MR-6 gives it per-application state; this path then stays as
// --inkling-replay.  The INK-0 harness (STRATA_INK2_IDS) keeps the direct path: kNeedsLegacyPath.
namespace strata::models {
namespace {

class InkSink final : public strata::runtime::ChunkSink {
public:
    bool on_chunk(int64_t) override { return true; }
};

class InkSession final : public strata::runtime::Session {
public:
    explicit InkSession(std::shared_ptr<const strata::GgufModel> gm) : gm_(std::move(gm)), c_(*gm_) { c_.load(); }

    int slot() const override { return 0; }
    int64_t position() const override { return (int64_t) ids_.size(); }
    std::vector<int32_t>& held() override { return held_; }
    std::vector<strata::runtime::PictureRef>& held_pictures() override { return imgs_; }
    /// The replay holds a whole token sequence and nothing cached: what a further token costs is the sequence's own
    /// maximum, which the host forward takes as its input length.
    int64_t capacity() const override { return kMaxTokens; }
    bool busy() const override { return false; }
    uint64_t stamp() const override { return ++stamp_; }

    bool prefill(const int32_t* ids, int64_t n, strata::runtime::ChunkSink& sink) override {
        ids_.reserve(ids_.size() + (size_t) n);
        for (int64_t i = 0; i < n; ++i) ids_.push_back((int) ids[i]);
        return run() && sink.on_chunk(n);
    }

    bool step(const strata::runtime::Row* rows, int n_rows) override {
        if (n_rows != 1 || rows[0].n < 1) return false;
        for (int k = 0; k < rows[0].n; ++k) ids_.push_back((int) rows[0].tok[k]);
        return run();
    }

    int32_t pick(int) const override {
        int best = 0;
        for (int i = 1; i < (int) logits_.size(); ++i)
            if (logits_[(size_t) i] > logits_[(size_t) best]) best = i;
        return best;
    }

    bool logits(int, float* dst, int64_t n) const override {
        const int64_t m = std::min<int64_t>(n, (int64_t) logits_.size());
        std::memcpy(dst, logits_.data(), (size_t) m * sizeof(float));
        return m == n;
    }

    void reset() override {
        ids_.clear();
        logits_.clear();
        held_.clear();
        imgs_.clear();
    }

private:
    static constexpr int64_t kMaxTokens = 1 << 20;   // (the replay's ceiling; MR-6 gives the session real state)

    bool run() {
        logits_ = ink2::forward_ctx(c_, ids_);
        return !logits_.empty();
    }

    std::shared_ptr<const strata::GgufModel> gm_;
    ink2::Ctx c_;
    std::vector<int> ids_;
    std::vector<float> logits_;
    std::vector<int32_t> held_;
    std::vector<strata::runtime::PictureRef> imgs_;
    mutable uint64_t stamp_ = 0;
};

class InkBackend final : public strata::runtime::ModelBackend {
public:
    explicit InkBackend(std::shared_ptr<const strata::GgufModel> gm) : gm_(std::move(gm)) {}

    const strata::runtime::BackendInfo& info() const override {
        static const strata::runtime::BackendInfo i{"inkling2", "Inkling 2 Mini"};
        return i;
    }
    strata::runtime::BackendCaps caps() const override { return strata::runtime::BackendCaps{}; }
    int64_t vocab() const override { return (int64_t) ink2::N_VOCAB_UNPADDED; }
    int slots() const override { return 1; }

    strata::runtime::Session* session(int slot) override {
        if (slot != 0) return nullptr;
        if (!s_) s_ = std::make_unique<InkSession>(gm_);
        return s_.get();
    }
    void reset_all() override {
        if (s_) s_->reset();
    }

private:
    std::shared_ptr<const strata::GgufModel> gm_;
    std::unique_ptr<InkSession> s_;
};

}  // namespace

std::unique_ptr<strata::runtime::ModelBackend> inkling2_open(const strata::runtime::OpenRequest& req, std::string& err) {
    if (std::getenv("STRATA_INK2_IDS") != nullptr) {   // the INK-0 reference harness keeps the model's own path
        err = kNeedsLegacyPath;
        return nullptr;
    }
    const std::string path = strata::runtime::model_path(req.argc, req.argv);
    if (path.empty()) {
        err = "bad arguments";
        return nullptr;
    }
    try {
        auto gm = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
        const strata::MetaValue* a = gm->meta().get("general.architecture");
        if (!a || a->s != "inkling2") {
            err = "not an inkling2 file";
            return nullptr;
        }
        return std::make_unique<InkBackend>(std::move(gm));
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}
}  // namespace strata::models
