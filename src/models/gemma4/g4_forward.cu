// src/models/gemma4/g4_forward.cu - Gemma 4 26B-A4B (GGUF `gemma4`): the loader, the weights, the KV cache, the 30-layer
// forward and the runtime backend (MM2b-3, G1a).
//
// The forward is a port of src/gemma4/g4ref.cu, line for line: the same per-head RMS norms, the same NEOX RoPE with the
// global layers' 1e30 divisors, the same unscaled attention, the same tanh-GELU, the same router (softmax over 128,
// top-8, renormalised, times the per-expert down scale), the same three post-norms around the dense MLP's and the
// experts' sums, the layer output scale and the 30-tanh softcap.  That is G1a's whole point: gate E2 compares this
// path's logits with g4ref's and expects byte-identical, so nothing here is "the fast one" - G1b is where the tier, the
// doorbell and the graphs go, and each of those is measured as its own lane.
//
// Placement is g4ref's rule, unchanged, because the addressed expert is part of the arithmetic being compared: the dense
// weights and the KV cache first, then layer by layer the routed experts into VRAM while `reserve` stays free, the rest
// into pinned host memory (device-mapped) under a host cap.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

#include "strata/artifact/gguf_reader.hpp"
#include "strata/models/backends.hpp"
#include "strata/runtime/backend.hpp"
#include "strata/runtime/cli.hpp"
#include "strata/runtime/driver.hpp"

#include "g4_api.hpp"
#include "g4_common.hpp"
#include "g4_fast.hpp"
#include "g4_gemv_fast.hpp"
#include "g4_kernels.hpp"
#include "g4_step.hpp"
#include "g4_profile.hpp"
#include "g4_tier.hpp"

namespace strata::models::gemma4 {

namespace {

using gpu::W;

void ck(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "g4: %s failed: %s (%s:%d)\n", what, cudaGetErrorString(e), __FILE__, line);
        std::exit(1);
    }
}
#define G4CK(x) ck((x), #x, __LINE__)

/// One dense projection in the lane the run chose: the module's exact GEMV, the G1b-3a fast exact-tree Q8_0 GEMV, or
/// the dp4a one on the q8_1 image of `x`.
/// `xq` is `x`'s image, quantized once by the caller so a layer's seven projections share one conversion.  `act` /
/// `act_cap` are the exact lane's own q8 rounding scratch and must be the state's (the GEMV refuses a short one).
///
/// G1b-3a: `gemv_fast` hands the fast kernel the SAME q8_1 image `gemv()` builds internally (`act_q8_exact` is the
/// one-column form of the same `k_act_q8`), so the only thing that differs from `k_gemv` is the launch geometry - and
/// that keeps the tree, and therefore the output bits, identical.  `--exact` never takes it: E2 asserts the module's
/// own kernel byte for byte and the oracle lane has to stay the thing that gate is about.
void proj(bool fast, bool gemv_fast, bool gemv_turbo, const gpu::W& w, const float* x, const void* xq, float* y,
          float* act, size_t act_cap) {
    if (fast) {
        gpu::mmvq(w.type, w.d, xq, y, w.n_in, w.n_out, nullptr);
        return;
    }
    if (gemv_fast && w.type == gpu::T_Q8_0) {
        gpu::act_q8_exact(x, act, w.n_in);
        if (gemv_turbo) gpu::gemv_q8_0_fp32act_turbo(w.d, act, y, w.n_in, w.n_out, nullptr);
        else gpu::gemv_q8_0_fp32act(w.d, act, y, w.n_in, w.n_out, nullptr);
        return;
    }
    gpu::gemv(w, x, y, nullptr, 1, 0, true, act, act_cap);
}

size_t row_bytes_of(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

/// The file's pages of [p, p + n) out of the working set after their copy (read-only mapping: nothing is written).
void trim(const uint8_t* p, size_t n) {
#if defined(_WIN32)
    const uintptr_t pg = 4096, a = ((uintptr_t) p + pg - 1) & ~(pg - 1), b = ((uintptr_t) p + n) & ~(pg - 1);
    if (b > a) (void) VirtualUnlock((LPVOID) a, (SIZE_T) (b - a));
#else
    (void) p;
    (void) n;
#endif
}

std::string LN(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

float* dalloc(size_t n) {
    float* p = nullptr;
    G4CK(cudaMalloc(&p, n * 4));
    G4CK(cudaMemset(p, 0, n * 4));
    return p;
}

}  // namespace

// --------------------------------------------------------------------------------------------------------------- model

struct G4State;   // defined below (the cache, the buffers and the derived-key scratch)
struct G4Model;
/// Creates and sizes the state; defined after G4State, so the loader can hold a pointer while the type is incomplete.
G4State* new_state(const G4Model& m, const G4Opts& o, std::string& err);

struct G4Model {
    int n_layers = 0, N = 0, n_head = 0, n_expert = 0, top_k = 0, n_ff = 0, n_ff_exp = 0, n_vocab = 0;
    int window = 0, hd_full = 0, hd_swa = 0, rot_full = 0, rot_swa = 0, n_swa = 0;
    float eps = kRmsEps, base_full = 1e6f, base_swa = 1e4f, softcap = 0.f;
    std::vector<int> n_kv;
    std::vector<uint8_t> swa;
    std::vector<W> wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down, gate_up, down, gate_inp;
    std::vector<const float *> attn_norm, post_attn_norm, q_norm, k_norm, ffn_norm, post_ffw_norm, post_ffw_norm_1,
        post_ffw_norm_2, pre_ffw_norm_2, gate_inp_scale, down_scale, out_scale;
    const float* rope_freqs = nullptr;
    const float* out_norm = nullptr;
    W embd, head;
    std::map<std::string, W> t;
    std::map<std::string, const float*> f32;
    std::shared_ptr<strata::GgufModel> file;
    std::vector<void*> owned;   // device blocks this model allocated (freed with it)
    double gpu_gib = 0, host_gib = 0;
    int gpu_exp_layers = 0;
    /// G1b-2: the per-expert tier, when `--tier` (the default) is on.  Its arena and pinned cold set replace the
    /// whole-layer placement in `gate_up` / `down` above, so only one of the two is ever live.
    std::unique_ptr<class G4Tier> tier;
    std::vector<int> gu_type, d_type;
    std::vector<size_t> exp_bytes;

    int hd(int l) const { return swa[(size_t) l] ? hd_swa : hd_full; }
    G4Rope rope(int l) const {
        G4Rope r;
        const bool s = swa[(size_t) l] != 0;
        r.n_rot = s ? rot_swa : rot_full;
        r.base = s ? base_swa : base_full;
        r.factor = s ? nullptr : rope_freqs;
        r.n_factor = s ? 0 : rot_full / 2;
        return r;
    }
    const W& Wt(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            std::fprintf(stderr, "g4: missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    const W* Wopt(const std::string& n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }
    const float* F(const std::string& n) const {
        auto it = f32.find(n);
        if (it == f32.end()) {
            std::fprintf(stderr, "g4: missing vector %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    bool load(const std::string& path, const G4Opts& o, std::string& err, G4State** out_state);
    ~G4Model() {
        for (void* p : owned) cudaFree(p);
    }
};

bool G4Model::load(const std::string& path, const G4Opts& o, std::string& err, G4State** out_state) {
    const auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "g4: opening %s\n", path.c_str());
    file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    std::fprintf(stderr, "g4: metadata parsed\n");
    const strata::GgufModel& gm = *file;
    const strata::GgufFile& meta = gm.meta();
    const strata::MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->s != "gemma4") {
        err = "this path is for Gemma 4 (gemma4) files only";
        return false;
    }
    const std::string p = "gemma4.";
    auto num = [&](const char* k, double dflt) {
        const strata::MetaValue* v = meta.get(p + k);
        return v && v->is_num() ? v->num() : dflt;
    };
    n_layers = (int) num("block_count", 0);
    N = (int) num("embedding_length", 0);
    n_head = (int) num("attention.head_count", 0);
    n_expert = (int) num("expert_count", 0);
    top_k = (int) num("expert_used_count", 0);
    n_ff = (int) num("feed_forward_length", 0);
    n_ff_exp = (int) num("expert_feed_forward_length", 0);
    window = (int) num("attention.sliding_window", 0);
    hd_full = (int) num("attention.key_length", 0);
    hd_swa = (int) num("attention.key_length_swa", 0);
    rot_full = (int) num("rope.dimension_count", hd_full);
    rot_swa = (int) num("rope.dimension_count_swa", hd_swa);
    base_full = (float) num("rope.freq_base", 1e6);
    base_swa = (float) num("rope.freq_base_swa", 1e4);
    eps = (float) num("attention.layer_norm_rms_epsilon", kRmsEps);
    softcap = (float) num("final_logit_softcapping", 0);
    if (num("embedding_length_per_layer_input", 0) != 0 || num("attention.shared_kv_layers", 0) != 0) {
        err = "per-layer embeddings or shared-KV layers (the E2B / E4B models) are not in this path";
        return false;
    }
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens")) n_vocab = (int) v->count;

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
    std::vector<int> pat;
    if (!arr("attention.head_count_kv", n_layers, n_kv) || !arr("attention.sliding_window_pattern", n_layers, pat)) {
        err = "gemma4: attention.head_count_kv / sliding_window_pattern missing";
        return false;
    }
    swa.assign((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        swa[(size_t) l] = pat[(size_t) l] != 0;
        n_swa += swa[(size_t) l] ? 1 : 0;
    }
    if (n_layers <= 0 || N <= 0 || N % 256 || hd_full > kMaxHead || hd_swa > kMaxHead || n_expert <= 0 ||
        n_expert > kMaxExperts || top_k <= 0 || top_k > kMaxTopK || n_vocab <= 0 || window <= 0) {
        err = "a geometry this path does not take";
        return false;
    }

    std::fprintf(stderr, "g4: geometry ok (N %d, layers %d, experts %d)\n", N, n_layers, n_expert);
    // pass 1: everything but the routed experts, on the GPU
    uint64_t bytes = 0;
    auto is_exp = [](const strata::TensorInfo& ti) { return ti.shape.size() == 3; };
    for (size_t sh = 0; sh < gm.size(); ++sh) {
        const strata::GgufFile& f = gm.shard(sh);
        for (const strata::TensorInfo& ti : f.tensors()) {
            if (is_exp(ti)) continue;
            const uint64_t nb = strata::tensor_payload_bytes(ti);
            const uint8_t* src = f.tensor_data(ti);
            if (ti.shape.size() == 1) {
                if (ti.type != gpu::T_F32) {
                    err = ti.name + ": a 1-D tensor of type " + ti.type_name();
                    return false;
                }
                float* d = nullptr;
                G4CK(cudaMalloc(&d, nb));
                G4CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
                f32[ti.name] = d;
                owned.push_back(d);
            } else {
                W w;
                w.type = (int) ti.type;
                w.n_in = (int) ti.shape[0];
                w.n_out = (int) ti.shape[1];
                w.row_bytes = row_bytes_of(w.type, w.n_in);
                uint8_t* d = nullptr;
                G4CK(cudaMalloc(&d, nb));
                G4CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
                w.d = d;
                t[ti.name] = w;
                owned.push_back(d);
            }
            trim(src, nb);
            bytes += nb;
        }
    }
    // the per-layer views the forward reads
    auto resize_all = [&](auto& v) { v.resize((size_t) n_layers); };
    resize_all(wq); resize_all(wk); resize_all(wv); resize_all(wo);
    resize_all(ffn_gate); resize_all(ffn_up); resize_all(ffn_down); resize_all(gate_up); resize_all(down);
    resize_all(gate_inp);
    resize_all(attn_norm); resize_all(post_attn_norm); resize_all(q_norm); resize_all(k_norm); resize_all(ffn_norm);
    resize_all(post_ffw_norm); resize_all(post_ffw_norm_1); resize_all(post_ffw_norm_2); resize_all(pre_ffw_norm_2);
    resize_all(gate_inp_scale); resize_all(down_scale); resize_all(out_scale);
    std::vector<const uint8_t*> blob((size_t) n_layers, nullptr);
    std::vector<size_t> stride((size_t) n_layers, 0), gu_pad_v((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        wq[(size_t) l] = Wt(LN(l, "attn_q.weight"));
        wk[(size_t) l] = Wt(LN(l, "attn_k.weight"));
        const W* v = Wopt(LN(l, "attn_v.weight"));
        wv[(size_t) l] = v ? *v : W{};
        wo[(size_t) l] = Wt(LN(l, "attn_output.weight"));
        ffn_gate[(size_t) l] = Wt(LN(l, "ffn_gate.weight"));
        ffn_up[(size_t) l] = Wt(LN(l, "ffn_up.weight"));
        ffn_down[(size_t) l] = Wt(LN(l, "ffn_down.weight"));
        gate_inp[(size_t) l] = Wt(LN(l, "ffn_gate_inp.weight"));
        attn_norm[(size_t) l] = F(LN(l, "attn_norm.weight"));
        post_attn_norm[(size_t) l] = F(LN(l, "post_attention_norm.weight"));
        q_norm[(size_t) l] = F(LN(l, "attn_q_norm.weight"));
        k_norm[(size_t) l] = F(LN(l, "attn_k_norm.weight"));
        ffn_norm[(size_t) l] = F(LN(l, "ffn_norm.weight"));
        post_ffw_norm[(size_t) l] = F(LN(l, "post_ffw_norm.weight"));
        post_ffw_norm_1[(size_t) l] = F(LN(l, "post_ffw_norm_1.weight"));
        post_ffw_norm_2[(size_t) l] = F(LN(l, "post_ffw_norm_2.weight"));
        pre_ffw_norm_2[(size_t) l] = F(LN(l, "pre_ffw_norm_2.weight"));
        gate_inp_scale[(size_t) l] = F(LN(l, "ffn_gate_inp.scale"));
        down_scale[(size_t) l] = F(LN(l, "ffn_down_exps.scale"));
        out_scale[(size_t) l] = F(LN(l, "layer_output_scale.weight"));
    }
    rope_freqs = F("rope_freqs.weight");
    out_norm = F("output_norm.weight");
    embd = Wt("token_embd.weight");
    head = Wopt("output.weight") ? *Wopt("output.weight") : embd;   // tied

    std::fprintf(stderr, "g4: dense set on the GPU, %.2f GiB\n", (double) bytes / (1 << 30));
    // The state first: the KV cache is sized by the context and is the largest single allocation after the dense set, so
    // placing experts before it would spend the reserve the placement rule is supposed to keep.  (The state's type is
    // complete only below, so this is a function call.)
    G4State* state = new_state(*this, o, err);
    if (!state) return false;
    std::unique_ptr<G4State, void (*)(G4State*)> state_guard(state, [](G4State* p) { delete p; });

    // pass 2: the routed experts.  Two placements, and only one of them is ever live:
    //
    //  * `--tier` (default, G1b-2): one arena slot per RESIDENT expert and one pinned, device-mapped copy of every COLD
    //    expert - a partition, not a cache.  `h` comes from both budgets (g4_profile.hpp); a decode step then reads
    //    8 picks a layer instead of a whole layer's worth.
    //  * the older whole-layer rule (g1b): a layer's experts into VRAM while `reserve` stays free, else the whole layer
    //    to pinned host memory.  Kept because it is the exact lane's placement and the tier is measured against it.
    std::vector<size_t> gu_pad_v2((size_t) n_layers, 0);
    gu_type.assign((size_t) n_layers, -1);
    d_type.assign((size_t) n_layers, -1);
    exp_bytes.assign((size_t) n_layers, 0);
    {
        // The per-layer geometry first, because the tier's budgets need every layer's expert size before it can size h.
        std::vector<size_t> gu_row((size_t) n_layers, 0), d_row((size_t) n_layers, 0);
        for (int l = 0; l < n_layers; ++l) {
            const strata::TensorInfo* tgu_ti = nullptr;
            const strata::TensorInfo* tdn_ti = nullptr;
            for (size_t sh = 0; sh < gm.size(); ++sh)
                for (const strata::TensorInfo& ti : gm.shard(sh).tensors()) {
                    if (ti.name == LN(l, "ffn_gate_up_exps.weight")) tgu_ti = &ti;
                    if (ti.name == LN(l, "ffn_down_exps.weight")) tdn_ti = &ti;
                }
            if (!tgu_ti || !tdn_ti) {
                err = LN(l, "ffn_gate_up_exps / ffn_down_exps missing");
                return false;
            }
            gu_type[(size_t) l] = (int) tgu_ti->type;
            d_type[(size_t) l] = (int) tdn_ti->type;
            gu_row[(size_t) l] = row_bytes_of((int) tgu_ti->type, N);
            d_row[(size_t) l] = row_bytes_of((int) tdn_ti->type, n_ff_exp);
            const size_t align = 256;
            // The gate_up tensor is the FUSED [gate | up] matrix: 2 * n_ff_exp rows, so one expert's slice is
            // 2 * n_ff_exp rows of `gu_row` bytes - the `n_ff_exp` rows of each half.  (Using n_ff_exp here halves the
            // slot, and `down.d` then lands inside the gate rows.)
            const size_t gu_pad = (gu_row[(size_t) l] * (size_t) (2 * n_ff_exp) + align - 1) / align * align;
            const size_t st = (gu_pad + d_row[(size_t) l] * (size_t) N + align - 1) / align * align;
            gu_pad_v2[(size_t) l] = gu_pad;
            exp_bytes[(size_t) l] = st;
        }
    }
    // The plan's `h`, from VRAM free right now (dense set + state + cache are already allocated) and the pinned cap.
    size_t fr0 = 0, tot0 = 0;
    G4CK(cudaMemGetInfo(&fr0, &tot0));
    // The staging the tier must leave room for: enough for one layer's cold picks, which is what a step ever stages.
    // `bench_staging_bytes` is the plan's prompt-staging figure; the OPEN's own buffer is sized by g4_tier.
    // G1b-3b: the graph lane adds its own margin to this figure, so `h` is planned with the capture already accounted
    // for - the alternative is a tier that fills the reserve and a bench that then reports < 1,024 MiB free.
    size_t staging = o.bench_staging_bytes;
    if (o.graph && !o.fast) staging += o.graph_margin_bytes;
    if (o.tier) {
        // The plan sizes h from both budgets, but the allocator's real charge moves with the exact allocation, so the tier
        // MEASURES the free VRAM after it is up and asks to be re-opened smaller if the 1,024 MiB floor was missed.  Each
        // attempt is a full load of the experts, so this is a load-time cost, not a per-token one.
        int want_h = o.tier_h;
        for (int attempt = 0; attempt < 8; ++attempt) {
            auto t = std::make_unique<G4Tier>();
            if (!t->open(n_layers, n_expert, n_ff_exp, gu_type, d_type, exp_bytes, fr0, o.reserve_bytes, staging,
                         o.host_cap_gib, want_h, o.profile, err)) {
                err = "g4: the expert tier did not open: " + err;
                return false;
            }
            if (t->shortfall_mib() == 0) {
                tier = std::move(t);
                break;
            }
            // Give back a whole number of experts' worth: the arena shrinks by at least the shortfall, and the pinned set
            // grows by the same experts (which the host cap already allows for, since it sized the cold set).
            const size_t per = std::max<size_t>(exp_bytes.empty() ? 4 : exp_bytes[0] >> 20, 1);
            const int drop = (int) ((t->shrink_mib() + per - 1) / per);
            const int before = t->h();
            const int next = before - drop;
            std::fprintf(stderr,
                         "g4: tier: %zu MiB short of the %zu MiB reserve at h %d; re-opening at h %d (%d fewer "
                         "experts)\n",
                         t->shortfall_mib(), o.reserve_bytes >> 20, before, next, before - next);
            if (next <= 0) {
                err = "g4: the tier could not fit the 1,024 MiB reserve even at h = 1";
                return false;
            }
            want_h = next;
            tier.reset();   // frees the arena and the pinned set before the next attempt
        }
        if (!tier) {
            err = "g4: the tier did not converge on a placement that keeps the reserve";
            return false;
        }
        std::fprintf(stderr, "g4: %s\n", tier->line().c_str());
    }
    for (int l = 0; l < n_layers; ++l) {
        std::vector<std::pair<const strata::TensorInfo*, size_t>> ex;
        for (size_t sh = 0; sh < gm.size(); ++sh)
            for (const strata::TensorInfo& ti : gm.shard(sh).tensors())
                if (is_exp(ti) && ti.name.rfind(LN(l, ""), 0) == 0) ex.emplace_back(&ti, sh);
        size_t fr = 0, tot = 0;
        G4CK(cudaMemGetInfo(&fr, &tot));
        const strata::TensorInfo* tgu_ti = nullptr;
        const strata::TensorInfo* tdn_ti = nullptr;
        size_t sgu = 0, sdn = 0;
        for (const auto& [ti, sh] : ex) {
            if (ti->name == LN(l, "ffn_gate_up_exps.weight")) { tgu_ti = ti; sgu = sh; }
            if (ti->name == LN(l, "ffn_down_exps.weight")) { tdn_ti = ti; sdn = sh; }
        }
        const size_t gu_e = strata::tensor_payload_bytes(*tgu_ti) / (size_t) n_expert;
        const size_t dn_e = strata::tensor_payload_bytes(*tdn_ti) / (size_t) n_expert;
        const size_t align = 256;
        const size_t gu_pad = gu_pad_v2[(size_t) l];
        const size_t st = exp_bytes[(size_t) l];
        const size_t total = st * (size_t) n_expert + 4096;
        const int tgu = (int) tgu_ti->type, tdn = (int) tdn_ti->type;
        const uint8_t* src_gu = gm.shard(sgu).tensor_data(*tgu_ti);
        const uint8_t* src_dn = gm.shard(sdn).tensor_data(*tdn_ti);
        if (tier) {
            // ---- the tier's placement: every expert to its own home, one copy, its slot's exact bytes.
            //
            // The byte layout is the one `native_expert_layout` describes (gate rows, then up rows, then down rows), which
            // is what the grouped kernel reads: `gu_pad` here must be `n_ff_exp` Q4_K rows' worth (the GATE half only),
            // and `up` starts there.  The blob's allocated stride `st` is that padded pair plus the down rows.
            std::vector<uint8_t> b(st * (size_t) n_expert, 0);
            for (int e = 0; e < n_expert; ++e) {
                // The file stores gate and up FUSED: one row block of 2*n_ff_exp rows is NOT what the file has, it has
                // `ffn_gate_up_exps` as a fused [gate | up] matrix of 2*n_ff_exp rows?  No: it has n_ff_exp rows of gate
                // and n_ff_exp of up, interleaved as gate rows then up rows within one expert.  The grouped kernel's
                // `up_off` is `n_ff_exp * gu_row`, so the file's slice maps straight across.
                std::memcpy(b.data() + (size_t) e * st, src_gu + (size_t) e * gu_e, gu_e);
                std::memcpy(b.data() + (size_t) e * st + gu_pad, src_dn + (size_t) e * dn_e, dn_e);
            }
            trim(src_gu, gu_e * (size_t) n_expert);
            trim(src_dn, dn_e * (size_t) n_expert);
            for (int e = 0; e < n_expert; ++e) {
                const G4TierSlot& s = tier->slot(l, e);
                if (s.dev) {
                    // resident: the arena slot, its own layer's size (layer 29 is 4.14 MiB, the rest 3.55)
                    G4CK(cudaMemcpy((void*) s.dev, b.data() + (size_t) e * st, st, cudaMemcpyHostToDevice));
                    bytes += st;
                } else {
                    // cold: the pinned, device-mapped copy the step DMAs from
                    std::memcpy((void*) s.host, b.data() + (size_t) e * st, st);
                    host_gib += (double) st / (1 << 30);
                }
            }
            // The whole-layer views below are NOT what a tier run uses (a tier always goes through the grouped expert
            // path with each entry's own blob), but they must still point somewhere valid for the non-tier code that
            // reads them.  `slot(l, 0)` may be COLD, whose `dev` is null: use the layer's first RESIDENT slot instead,
            // and fall back to the pinned host mapping when the layer has none.
            const uint8_t* any_dev = nullptr;
            for (int e = 0; e < n_expert && !any_dev; ++e)
                if (tier->slot(l, e).dev) any_dev = tier->slot(l, e).dev;
            if (!any_dev) {
                // no resident expert of this layer: the whole-layer views have no VRAM home.  Point them at the pinned
                // copy's DEVICE mapping - g4_tier keeps the host block mapped, but not its device address, so use the
                // layer's own pinned block start.
                any_dev = tier->pinned_dev(l);
            }
            blob[(size_t) l] = any_dev;
            stride[(size_t) l] = st;
            gu_pad_v[(size_t) l] = gu_pad;
            gate_up[(size_t) l] = W{any_dev, tgu, N, 2 * n_ff_exp, row_bytes_of(tgu, N), st};
            down[(size_t) l] = W{any_dev + gu_pad, tdn, n_ff_exp, N, row_bytes_of(tdn, n_ff_exp), st};
            continue;
        }
        // `reserve` bytes must still be free AFTER this layer's blob lands, so a layer is only taken while the free
        // number minus its allocated blob keeps the floor.
        const bool on_card = o.gpu_exp_layers >= 0 ? l < o.gpu_exp_layers
                                                   : fr > total + o.reserve_bytes && fr - total > o.reserve_bytes;
        if (!on_card && host_gib + (double) total / (1 << 30) > o.host_cap_gib) {
            char b[256];
            std::snprintf(b, sizeof b,
                          "layer %d's experts would take the pinned host copy past --host-cap %.1f GiB (%.2f GiB used)",
                          l, o.host_cap_gib, host_gib);
            err = b;
            return false;
        }
        std::vector<uint8_t> b(total, 0);
        for (int e = 0; e < n_expert; ++e) {
            std::memcpy(b.data() + (size_t) e * st, src_gu + (size_t) e * gu_e, gu_e);
            std::memcpy(b.data() + (size_t) e * st + gu_pad, src_dn + (size_t) e * dn_e, dn_e);
        }
        trim(src_gu, gu_e * (size_t) n_expert);
        trim(src_dn, dn_e * (size_t) n_expert);
        uint8_t* d = nullptr;
        if (on_card) {
            G4CK(cudaMalloc(&d, total));
            G4CK(cudaMemcpy(d, b.data(), total, cudaMemcpyHostToDevice));
            bytes += total;
            ++gpu_exp_layers;
        } else {
            uint8_t* hp = nullptr;
            G4CK(cudaHostAlloc((void**) &hp, total, cudaHostAllocMapped));
            std::memcpy(hp, b.data(), total);
            G4CK(cudaHostGetDevicePointer((void**) &d, hp, 0));
            host_gib += (double) total / (1 << 30);
        }
        blob[(size_t) l] = d;
        stride[(size_t) l] = st;
        gu_pad_v[(size_t) l] = gu_pad;
        gate_up[(size_t) l] = W{d, tgu, N, 2 * n_ff_exp, row_bytes_of(tgu, N), st};
        down[(size_t) l] = W{d + gu_pad, tdn, n_ff_exp, N, row_bytes_of(tdn, n_ff_exp), st};
    }
    if (tier) gpu_exp_layers = -1;   // a tier is not "layers on the card": the slot count is what bounds it
    gpu_gib = (double) bytes / (1 << 30);
    // G1b-3b: the tier is up now, so the residency table the device router reads can be built.  Load-time only.
    *out_state = state_guard.release();
    std::fprintf(stderr,
                 "g4: %s: Gemma 4 26B-A4B, %d layers (%d sliding, window %d; %d global), %d experts top %d, width %d, "
                 "%.2f GiB on the GPU (experts of %d layers), %.2f GiB of experts in pinned host memory, %.1f s\n",
                 path.c_str(), n_layers, n_swa, window, n_layers - n_swa, n_expert, top_k, N, gpu_gib, gpu_exp_layers,
                 host_gib, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    return true;
}

// ---------------------------------------------------------------------------------------------------------- the state

struct G4State {
    const G4Model* m = nullptr;
    int ctx = 4096, pos = 0;
    int attn = 0;   // 0 the exact lane (g4ref's kernel), 1 the row-invariant split lane, 2 the tensor-core lane
    bool keqv_cells = false;   // the global layers: one cell per position (V stored, K derived per read)
    bool fast = false;         // the dp4a lane (dense GEMV, the head, the experts)
    bool fast_exp = false;     // the dp4a expert pass only, the dense GEMV exact (a lane between the two)
    bool gemv_fast = false;    // G1b-3a: the exact-tree Q8_0 fast GEMV on the dense set + head (bit-identical to k_gemv)
    bool gemv_turbo = false;   // G1b-3a: its butterfly tree instead - faster, NOT bit-exact, opt-in only
    bool dev_router = false;   // the router's top-k on the device
    float* kderived = nullptr; // [n_kv][ctx][max head] when keqv_cells
    int kderived_stride = 0;
    float *x = nullptr, *x1 = nullptr, *h = nullptr, *y = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
          *att = nullptr, *dg = nullptr, *du = nullptr, *dh = nullptr, *dy = nullptr, *rt = nullptr, *rl = nullptr,
          *he = nullptr, *egu = nullptr, *eh = nullptr, *ey = nullptr, *my = nullptr, *wts = nullptr, *logits = nullptr,
          *act = nullptr;
    // ---- the fast lane's own buffers
    void* xq = nullptr;        // the q8_1 image of the sublayer's input (one quantize a sublayer, shared by its GEMVs)
    void* hq = nullptr;        // the q8_1 image of the experts' hidden state
    void* escr = nullptr;      // native_expert_grouped's gate/up/h scratch
    size_t escr_bytes = 0;
    uint64_t* grp = nullptr;   // native_expert_grouped's group pointers (device)
    uint64_t* eptr = nullptr;  // the per-selection expert blob pointers (device)
    int32_t* ent_dst = nullptr;
    int32_t* ent_tok = nullptr;
    int32_t* grp_start = nullptr;
    int32_t* n_groups = nullptr;
    uint64_t eptr_host[64] = {};   // the host staging of the pointer array
    std::FILE* picks = nullptr;    // --dump-picks: one record an expert pick (layer, expert), for the routing profile
    int* ids = nullptr;
    float* layers = nullptr;   // optional per-layer capture (g4_copy_layer_states)
    size_t act_cap = 0;
    std::vector<G4KvLayer> kv;
    size_t kv_bytes = 0;
    // ---- G1b-3b: the capturable decode step
    float* attn_part = nullptr;    // attn_split's reusable scratch (no per-layer malloc once this exists)
    size_t attn_part_bytes = 0;
    cudaStream_t step_stream = nullptr;   // the non-default stream every launch and capture uses
    G4StepArgs* args = nullptr;           // the step's mutable state, in DEVICE memory
    G4StepArgs* h_args = nullptr;         // its pinned host mirror (1 async H2D + 1 async D2H a step)
    int32_t* ent_sel = nullptr;           // device pick grouping by the G1b-3b kernel
    uint64_t* d_tier_dev = nullptr;       // [n_layers][n_expert]: arena address of a resident expert, 0 when cold
    uint64_t* d_fallback = nullptr;       // [n_layers]: a resident expert to read instead of a null pointer
    std::vector<uint64_t> h_fallback;     // the HOST copy of the same row: the launch argument, never dereferenced on device
    std::vector<uint64_t> h_tier;         // the host staging of the residency table (uploaded once)
    uint64_t* eptr_dev = nullptr;         // [n_layers][K]: this layer's blob pointers, built on device
    void* graph_exec = nullptr;           // cudaGraphExec_t of the captured 30-layer decode step
    int graph_pos0 = -1;                  // the pos the graph was captured at
    int graph_nodes = 0;                  // how many nodes one replay covers (the honest measure of the capture)
    long long graph_replays = 0;          // steps served by one graph launch (rho = 1.000)
    long long cold_fallbacks = 0;         // steps the device pass flagged cold and the eager path redid
    bool graph_tried = false;
    int32_t last_argmax = -1;             // the device argmax of the last step

    bool init(const G4Model& model, const G4Opts& o, std::string& err);
    void forward(int tok);
    /// G1b-3b: the 30-layer body with every per-step scalar read from `args` (device).  `forward` runs it directly, and
    /// the captured graph runs the very same sequence, so a graphed step and an eager step cannot drift apart.
    /// Returns false when the step must be redone eagerly (a cold expert was picked).
    void step_body();
    void step_layer(int l);
    /// Build the residency table the device router reads, once, after the tier opens.
    void upload_tier_table();
    /// Capture (or re-capture) `step_body` into `graph_exec`.
    bool capture_graph(std::string& err);
    bool no_graph = false;   ///< `--no-graph`: force the eager path (the A/B reference)
    bool graph_capturable = false;
    bool dump_layers_wanted = false;   ///< `--dump-layers`: the per-layer capture needs the eager path
    /// The tier's expert pass for one layer: pick the 8 blobs (a resident arena slot, or a cold expert staged into the
    /// staging buffer), DMA what is cold, and run the grouped gate/up + GeGLU + down.  `hq` holds the experts' quantized
    /// input; the result lands in `ey` ([top_k][N]).
    void experts(int l);
    /// --dump-picks: one 2-byte record (layer i8, expert u8) per pick, so a profile can be fitted from a real run.
    void write_picks(int layer, const std::vector<int>& e);
    ~G4State();
};

G4State::~G4State() {
    float** ps[] = {&x, &x1, &h, &y, &q, &k, &v, &att, &dg, &du, &dh, &dy, &rt, &rl, &he, &egu, &eh, &ey, &my, &wts,
                    &logits, &act};
    for (auto* p : ps)
        if (*p) cudaFree(*p);
    if (ids) cudaFree(ids);
    if (layers) cudaFree(layers);
    if (kderived) cudaFree(kderived);
    if (xq) cudaFree(xq);
    if (hq) cudaFree(hq);
    if (escr) cudaFree(escr);
    if (grp) cudaFree(grp);
    if (eptr) cudaFree(eptr);
    if (ent_dst) cudaFree(ent_dst);
    if (ent_tok) cudaFree(ent_tok);
    if (grp_start) cudaFree(grp_start);
    if (n_groups) cudaFree(n_groups);
    if (picks) std::fclose(picks);
    // ---- G1b-3b
    if (graph_exec) cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(graph_exec));
    if (attn_part) cudaFree(attn_part);
    if (args) cudaFree(args);
    if (h_args) cudaFreeHost(h_args);
    if (ent_sel) cudaFree(ent_sel);
    if (eptr_dev) cudaFree(eptr_dev);
    if (d_tier_dev) cudaFree(d_tier_dev);
    if (d_fallback) cudaFree(d_fallback);
    if (step_stream) cudaStreamDestroy(step_stream);
    for (G4KvLayer& l : kv) {
        if (l.k) cudaFree(l.k);
        if (l.v) cudaFree(l.v);
    }
}

bool G4State::init(const G4Model& model, const G4Opts& o, std::string& err) {
    m = &model;
    ctx = o.ctx;
    attn = o.attn;
    keqv_cells = o.kv_derive;
    fast = o.fast || o.fast_experts_only;   // the dp4a expert pass
    fast_exp = o.fast;                      // ... and the dp4a dense GEMV + head on top of it
    // G1b-3a: the fast Q8_0 GEMV belongs to every lane that is not the `--exact` oracle.  `--exact` clears both
    // `fast` and `fast_experts_only` (g4_run.cpp / g4_backend.cpp), so gating on the same pair keeps the oracle on
    // `k_gemv` - which is what g4_test_parity's E2 asserts, byte for byte - without a second switch to forget.
    gemv_fast = o.gemv_fast && (o.fast || o.fast_experts_only);
    gemv_turbo = o.gemv_turbo;
    dev_router = o.dev_router;
    // G1b-3b: the graph lane's prerequisites.  The capture is only possible where every per-step scalar lives in device
    // memory and the expert pointers can be built on the device - a tier with a device router and the exact attention
    // lane.  Any other lane (no tier, host router, split attention, --dump-layers) keeps the eager path, which is also
    // the reference the graph is compared against.
    no_graph = !o.graph;
    graph_capturable = o.graph;
    const int N = model.N, K = model.top_k, FE = model.n_ff_exp;
    // A tier ALWAYS runs its experts through the grouped dp4a path (a tier's arena has per-layer slot sizes, which the
    // whole-layer `gate_up` / `down` views cannot express), so the grouped buffers are allocated whenever either is on.
    // The tier is built by the loader AFTER the state, so the switch is `o.tier` (the request), not `model.tier`.
    const bool grp_bufs = fast || o.tier || model.tier != nullptr;
    fast = grp_bufs;
    const int HDQ = model.n_head * std::max(model.hd_full, model.hd_swa);
    x = dalloc(N);
    x1 = dalloc(N);
    h = dalloc(N);
    y = dalloc(N);
    q = dalloc(HDQ);
    k = dalloc(HDQ);
    v = dalloc(HDQ);
    att = dalloc(HDQ);
    dg = dalloc(model.n_ff);
    du = dalloc(model.n_ff);
    dh = dalloc(model.n_ff);
    dy = dalloc(N);
    rt = dalloc(N);
    rl = dalloc(model.n_expert);
    he = dalloc(N);
    egu = dalloc((size_t) K * 2 * FE);
    eh = dalloc((size_t) K * FE);
    ey = dalloc((size_t) K * N);
    my = dalloc(N);
    wts = dalloc(K);
    logits = dalloc(model.n_vocab);
    act_cap = (size_t) K * (size_t) N + (size_t) N;
    act = dalloc(act_cap);
    G4CK(cudaMalloc(&ids, (size_t) K * sizeof(int)));
    G4CK(cudaMalloc(&layers, (size_t) model.n_layers * (size_t) N * 4));
    for (int l = 0; l < model.n_layers; ++l) {
        G4KvLayer c;
        c.n_kv = model.n_kv[(size_t) l];
        c.hd = model.hd(l);
        c.ring = model.swa[(size_t) l] != 0;
        c.cap = c.ring ? std::min(ctx, model.window) : ctx;
        c.type = o.kv;
        // The footprint comes from kv_row_bytes, the one rule the allocator and any budget line share: q8_0 is a whole
        // number of 34-byte blocks a row, everything else is `hd` elements.
        const size_t nb = (size_t) c.n_kv * (size_t) c.cap * kv_row_bytes(o.kv, c.hd);
        // The 5 global layers are `attention_k_eq_v`: one cell per position, holding the normed k projection (the
        // value).  With --kv-derive the key half is not allocated at all and K is derived per read, which is the
        // single-cell footprint the plan budgets; without it, the derived keys are kept in a per-row scratch instead
        // (never a second cache), so the footprint is the same and only the arithmetic differs - not at all: the
        // derivation is the same float expression either way.
        const bool kv_global = !c.ring;
        G4CK(cudaMalloc(&c.v, nb));
        G4CK(cudaMemset(c.v, 0, nb));
        if (!kv_global) {
            G4CK(cudaMalloc(&c.k, nb));
            G4CK(cudaMemset(c.k, 0, nb));
            kv_bytes += nb * 2;
        } else {
            c.k = nullptr;
            kv_bytes += nb;
        }
        kv.push_back(c);
    }
    // the k_eq_v layers' derived key range: one row's worth, [n_kv][ctx][max head]
    int max_kv = 0, max_hd = 0;
    for (int l = 0; l < model.n_layers; ++l)
        if (!model.swa[(size_t) l]) {
            max_kv = std::max(max_kv, model.n_kv[(size_t) l]);
            max_hd = std::max(max_hd, model.hd(l));
        }
    kderived_stride = ctx;
    if (max_kv > 0) {
        const size_t n = (size_t) max_kv * (size_t) ctx * (size_t) max_hd;
        G4CK(cudaMalloc(&kderived, n * 4));
        G4CK(cudaMemset(kderived, 0, n * 4));
    }
    if (fast) {
        // The q8_1 images and the grouped expert path's own buffers.  `xq` holds the widest sublayer input (N values);
        // `hq` the experts' hidden state (n_ff_exp); `escr` native_expert_grouped's gate/up/h scratch for one layer's
        // picks; the pointer/group arrays are top_k entries because that is how many selections a step makes.
        // `xq` holds the widest sublayer input: the residual (N), the dense FFN's hidden (n_ff) and the ATTENTION OUTPUT
        // (n_head * hd, up to 8,192 on this model - wider than N).  Sizing it by N alone let the `wo` quantize write past
        // the end of the buffer.
        const size_t xq_b = gpu::q8_1_bytes(std::max(std::max(N, model.n_ff), HDQ));
        G4CK(cudaMalloc(&xq, xq_b));
        G4CK(cudaMemset(xq, 0, xq_b));
        // `hq` is the experts' INPUT (the normed residual, N wide) - native_expert_grouped quantizes the hidden state
        // itself between gate/up and down.  Sizing it by n_ff_exp would be an overflow of N's q8_1 image.
        const size_t hq_b = gpu::q8_1_bytes(N);
        G4CK(cudaMalloc(&hq, hq_b));
        G4CK(cudaMemset(hq, 0, hq_b));
        escr_bytes = gpu::experts_scratch_bytes(K, FE);
        G4CK(cudaMalloc(&escr, escr_bytes));
        G4CK(cudaMemset(escr, 0, escr_bytes));
        G4CK(cudaMalloc(&grp, (size_t) K * sizeof(uint64_t)));
        G4CK(cudaMalloc(&eptr, (size_t) K * sizeof(uint64_t)));
        G4CK(cudaMalloc(&ent_dst, (size_t) K * sizeof(int32_t)));
        G4CK(cudaMalloc(&ent_tok, (size_t) K * sizeof(int32_t)));
        G4CK(cudaMalloc(&grp_start, (size_t) (K + 1) * sizeof(int32_t)));
        G4CK(cudaMalloc(&n_groups, sizeof(int32_t)));
    }
    // ---- G1b-3b: everything a captured decode step needs, allocated HERE and not lazily, because the tier's `h` is
    // planned from the free VRAM this function leaves behind (g4_profile.cpp).  A buffer allocated after the plan would
    // eat the reserve the plan just promised.
    //
    // `attn_part` replaces attn_split's per-layer cudaMalloc: the widest head this model has, x kMaxChunks chunks.
    attn_part_bytes = gpu::attn_split_scratch_bytes(model.n_head, std::max(model.hd_full, model.hd_swa));
    G4CK(cudaMalloc(reinterpret_cast<void**>(&attn_part), attn_part_bytes));
    G4CK(cudaMemset(attn_part, 0, attn_part_bytes));
    // The step-args struct: one device copy the kernels read, one pinned mirror for the two tiny async copies a step.
    G4CK(cudaMalloc(reinterpret_cast<void**>(&args), sizeof(G4StepArgs)));
    G4CK(cudaMemset(args, 0, sizeof(G4StepArgs)));
    G4CK(cudaHostAlloc(reinterpret_cast<void**>(&h_args), sizeof(G4StepArgs), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(h_args, 0, sizeof(G4StepArgs));
    if (grp_bufs) {
        G4CK(cudaMalloc(reinterpret_cast<void**>(&ent_sel), (size_t) K * sizeof(int32_t)));
        G4CK(cudaMalloc(reinterpret_cast<void**>(&eptr_dev),
                        (size_t) model.n_layers * (size_t) K * sizeof(uint64_t)));
        G4CK(cudaMalloc(reinterpret_cast<void**>(&d_tier_dev),
                        (size_t) model.n_layers * (size_t) model.n_expert * sizeof(uint64_t)));
        G4CK(cudaMalloc(reinterpret_cast<void**>(&d_fallback), (size_t) model.n_layers * sizeof(uint64_t)));
    }
    // ---- G1b-3b: the one non-default stream.  A capture cannot target the legacy default stream, and every launch in
    // this module reads `gpu::g4_stream_c()` at launch time, so installing it here routes the whole forward - dense,
    // attention, router, expert pass, head - onto it with no per-call changes.
    G4CK(cudaStreamCreateWithFlags(&step_stream, cudaStreamNonBlocking));
    gpu::g4_set_stream((void*) step_stream);
    size_t fr = 0, tot = 0;
    G4CK(cudaMemGetInfo(&fr, &tot));
    std::fprintf(stderr,
                 "g4: state: context %d, KV %s %.2f GiB; the 5 global layers are k_eq_v (one cell a position: "
                 "%.1f KiB each at this context), %.2f GiB of VRAM free after the state\n",
                 ctx, kv_name(o.kv), (double) kv_bytes / (1 << 30),
                 (double) (max_kv * max_hd * kv_elem_bytes(o.kv)) / 1024.0, (double) fr / (1 << 30));
    return true;
}

/// --dump-picks: two bytes a pick (layer in [0,30), expert in [0,128)), so a profile can be fitted from a real run.
void G4State::write_picks(int layer, const std::vector<int>& e) {
    if (!picks) return;
    for (int x : e) {
        const uint8_t r[2] = {(uint8_t) layer, (uint8_t) x};
        std::fwrite(r, 1, 2, picks);
    }
}

/// The tier's expert pass: the 8 picks' own blobs, the cold ones DMA-staged into a DEDICATED buffer (never the arena's
/// tail: g1b's prompt stage did that and overwrote live slots), then one grouped gate/up + GeGLU + down.
void G4State::experts(int l) {
    const G4Model& mm = *m;
    const int K = mm.top_k;
    // The picks' ids -> host, ONCE a layer: which experts to stage is still a host decision (what to DMA is a host call),
    // but everything else about the placement stays on the card.
    static thread_local std::vector<int> hids;
    hids.resize((size_t) K);
    G4CK(cudaMemcpyAsync(hids.data(), ids, (size_t) K * sizeof(int), cudaMemcpyDeviceToHost, step_stream));
    G4CK(cudaStreamSynchronize(step_stream));
    if (picks) write_picks(l, hids);
    // The permutation k_group would produce, and the grouping itself: 8 sorted ints, so doing it here is cheaper than a
    // launch plus its readback.
    int perm[16];
    for (int i = 0; i < K; ++i) perm[i] = i;
    for (int i = 0; i < K; ++i)
        for (int j = i + 1; j < K; ++j)
            if (hids[(size_t) perm[j]] < hids[(size_t) perm[i]]) {
                const int t = perm[i];
                perm[i] = perm[j];
                perm[j] = t;
            }
    int32_t gs[17], ed[16], et[16];
    int ngroups = 0;
    for (int i = 0; i < K;) {
        const int e = hids[(size_t) perm[i]];
        gs[ngroups] = i;
        ++ngroups;
        while (i < K && hids[(size_t) perm[i]] == e) {
            ed[i] = perm[i];
            et[i] = 0;
            ++i;
        }
    }
    gs[ngroups] = K;
    G4CK(cudaMemcpyAsync(grp_start, gs, (size_t) (ngroups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, step_stream));
    G4CK(cudaMemcpyAsync(ent_dst, ed, (size_t) K * sizeof(int32_t), cudaMemcpyHostToDevice, step_stream));
    G4CK(cudaMemcpyAsync(ent_tok, et, (size_t) K * sizeof(int32_t), cudaMemcpyHostToDevice, step_stream));
    G4CK(cudaMemcpyAsync(n_groups, &ngroups, sizeof(int32_t), cudaMemcpyHostToDevice, step_stream));
    // The experts' input (`he`, the pre-expert norm) -> its q8_1 image in `xq`, the buffer the grouped kernel reads.
    gpu::act_q8(he, xq, mm.N, nullptr);
    // Stage the cold picks FIRST, each into its OWN slab (`e` = the entry, so two entries never share), and build every
    // entry's blob pointer in entry order.  The host does this because the pointer array is the one thing
    // `native_expert_grouped` takes from the host; everything else about the step stays on the card.
    const size_t blob = mm.exp_bytes[(size_t) l];
    for (int e = 0; e < K; ++e) {
        const int sel = perm[e];
        const int id = hids[(size_t) sel];
        const G4TierSlot& sl = mm.tier->slot(l, id);
        if (sl.dev) {
            eptr_host[e] = (uint64_t) sl.dev;
        } else {
            const uint64_t slab = mm.tier->cold_slabs_host()[(size_t) e];
            G4CK(cudaMemcpyAsync((void*) slab, sl.host, blob, cudaMemcpyHostToDevice, step_stream));
            eptr_host[e] = slab;
            mm.tier->note_cold(l, id, blob);
        }
        mm.tier->note(l, id);
    }
    G4CK(cudaMemcpyAsync(eptr, eptr_host, (size_t) K * sizeof(uint64_t), cudaMemcpyHostToDevice, step_stream));
    gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok, K,
                         mm.n_ff_exp, mm.N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey, nullptr);
}

/// G1b-3b: the greedy token, on the device.  Replaces the 1 MiB full-vocab D2H `g4_argmax` did per token with a 4-byte
/// read inside the captured graph.  The tie rule is the host loop's: the FIRST index wins (`>`, not `>=`), scanning
/// ascending, which is what the reference's argmax does.
__global__ void k_argmax(const float* __restrict__ logits, int n, int32_t* __restrict__ out) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    float bv = -INFINITY;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    s_v[threadIdx.x] = bv;
    s_i[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = s_v[threadIdx.x + s];
            const int oi = s_i[threadIdx.x + s];
            // the lower index wins a tie, so compare the index when the values are equal
            if (ov > s_v[threadIdx.x] || (ov == s_v[threadIdx.x] && oi < s_i[threadIdx.x])) {
                s_v[threadIdx.x] = ov;
                s_i[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = s_i[0];
}

void g4_argmax_dev(const float* logits, int n_vocab, int32_t* out, void* stream) {
    k_argmax<<<1, 256, 0, (cudaStream_t) (stream ? stream : gpu::g4_stream_c())>>>(logits, n_vocab, out);
    G4CK(cudaGetLastError());
}

/// G1b-3b: the tier's residency table, uploaded once after the tier opens.  Row `l` holds the arena address of every
/// RESIDENT expert of layer `l` and 0 for a cold one; `d_fallback[l]` is any resident expert of that layer, so a cold
/// pick still has a readable blob while the step is flagged for the eager redo.  This is load-time data: a captured step
/// reads it, never rewrites it.
void G4State::upload_tier_table() {
    const G4Model& mm = *m;
    if (!mm.tier || !d_tier_dev) return;
    const int L = mm.n_layers, NE = mm.n_expert;
    std::vector<uint64_t>& host = h_tier;
    std::vector<uint64_t>& fb = h_fallback;
    host.assign((size_t) L * (size_t) NE, 0);
    fb.assign((size_t) L, 0);
    size_t resident_total = 0;
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < NE; ++e) {
            const G4TierSlot& sl = mm.tier->slot(l, e);
            const uint64_t p = (uint64_t) sl.dev;
            host[(size_t) l * (size_t) NE + (size_t) e] = p;
            if (p) {
                ++resident_total;
                if (!fb[(size_t) l]) fb[(size_t) l] = p;   // the layer's first resident expert is its fallback
            }
        }
        if (!fb[(size_t) l]) {
            // A layer with nothing resident has no safe substitute; the tier never plans that (h >= 1 puts at least one
            // expert of every layer in the arena), but a silent 0 here would be a null read at run time.
            std::fprintf(stderr, "g4: tier: layer %d has no resident expert; the graph path is unavailable\n", l);
            graph_capturable = false;
            return;
        }
    }
    G4CK(cudaMemcpyAsync(d_tier_dev, host.data(), host.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, step_stream));
    G4CK(cudaMemcpyAsync(d_fallback, fb.data(), fb.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, step_stream));
    G4CK(cudaStreamSynchronize(step_stream));
    // Read the table back once: a table that uploaded as zeros makes every pick look cold, and the step would then
    // always take the eager path - a silent no-op that still produces the right tokens.  Verifying here is cheaper than
    // debugging it from a bench line.
    {
        std::vector<uint64_t> back(host.size(), 0);
        G4CK(cudaMemcpy(back.data(), d_tier_dev, back.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        size_t nonzero = 0, mismatch = 0;
        for (size_t i = 0; i < back.size(); ++i) {
            if (back[i]) ++nonzero;
            if (back[i] != host[i]) ++mismatch;
        }
        if (mismatch || nonzero != resident_total) {
            std::fprintf(stderr, "g4: graph: residency table READBACK MISMATCH (%zu nonzero, %zu expected, %zu differ)\n",
                         nonzero, resident_total, mismatch);
            graph_capturable = false;
        }
    }
    std::fprintf(stderr, "g4: graph: residency table %d layers x %d experts, %zu resident, uploaded\n", L, NE,
                 resident_total);
}

/// The 30-layer body, with every per-step scalar read from the DEVICE `args`.  Nothing in here may launch with a
/// `pos`-derived host scalar or contain a host round trip: that is exactly what makes it capturable, and what makes a
/// captured step byte-identical to the eager one (it is the same sequence).
///
/// The one host decision left is the cold-expert policy: `expert_ptrs` substitutes the layer's fallback for a cold pick
/// and sets `miss_flag`, and the caller redoes the step eagerly.  Doing it any other way would either need a host sync
/// per layer (which is the cost this removes) or DMA a cold expert inside the graph (whose source address changes with
/// the pick, so it cannot be a captured memcpy).
void G4State::step_body() {
    const G4Model& mm = *m;
    const int N = mm.N;
    for (int l = 0; l < m->n_layers; ++l) step_layer(l);
    gpu::rms(x, mm.out_norm, h, N, 1, mm.eps);
    if (gemv_fast && mm.head.type == gpu::T_Q8_0) {
        gpu::act_q8_exact(h, act, mm.head.n_in);
        if (gemv_turbo) gpu::gemv_q8_0_fp32act_turbo(mm.head.d, act, logits, mm.head.n_in, mm.head.n_out, nullptr);
        else gpu::gemv_q8_0_fp32act(mm.head.d, act, logits, mm.head.n_in, mm.head.n_out, nullptr);
    } else {
        gpu::gemv(mm.head, h, logits, nullptr, 1, 0, true, act, act_cap);
    }
    if (mm.softcap > 0) gpu::softcap(logits, mm.softcap, mm.n_vocab);
    g4_argmax_dev(logits, mm.n_vocab, &args->argmax_id, step_stream);
}

/// One layer of the capturable step.  `step_body` and the captured graph both call THIS, so the sequence a
/// capture records and the sequence an eager step runs cannot drift apart.
void G4State::step_layer(int l) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    {
        const bool sw = mm.swa[(size_t) l] != 0;
        const int H = mm.n_head, HKV = mm.n_kv[(size_t) l], D = mm.hd(l);
        const G4Rope rope = mm.rope(l);
        const G4KvLayer& c = kv[(size_t) l];
        const size_t sz_kv = (size_t) HKV * (size_t) D;
        // ---- attention
        gpu::rms(x, mm.attn_norm[(size_t) l], h, N, 1, mm.eps);
        if (fast_exp) gpu::act_q8(h, xq, N, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.wq[(size_t) l], h, xq, q, act, act_cap);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.wk[(size_t) l], h, xq, k, act, act_cap);
        if (mm.wv[(size_t) l].d) {
            proj(fast_exp, gemv_fast, gemv_turbo, mm.wv[(size_t) l], h, xq, v, act, act_cap);
        } else {
            G4CK(cudaMemcpyAsync(v, k, sz_kv * 4, cudaMemcpyDeviceToDevice, step_stream));   // k_eq_v: V = K
        }
        gpu::rms(q, mm.q_norm[(size_t) l], q, D, H, mm.eps);
        gpu::rms(k, mm.k_norm[(size_t) l], k, D, HKV, mm.eps);
        gpu::rms(v, nullptr, v, D, HKV, mm.eps);
        gpu::rope_apply_a(q, H, D, rope, &args->pos);
        if (mm.wv[(size_t) l].d) {
            gpu::rope_apply_a(k, HKV, D, rope, &args->pos);
            gpu::kv_store_a(c, &args->pos, k, v);
        } else {
            gpu::kv_store_k_eq_v_a(c, &args->pos, v);
        }
        const float* kd = nullptr;
        int kd_stride = 0;
        if (!mm.wv[(size_t) l].d) {
            gpu::kv_derive_range_a(c, mm.k_norm[(size_t) l], rope, kderived, kderived_stride, ctx, &args->pos);
            kd = kderived;
            kd_stride = kderived_stride;
        }
        if (attn == 0)
            gpu::attn_exact_a(c, q, att, H, D, sw, mm.window, kd, kd_stride, ctx, &args->pos);
        else {
            // Lane 1 has no device-position form yet (its launch geometry depends on `n`), so the graph lane is lane 0
            // only - which the gate already enforces.  Kept explicit rather than silently wrong.
            std::fprintf(stderr, "g4: graph: attention lane %d has no capturable form\n", attn);
            std::exit(1);
        }
        if (fast_exp) gpu::act_q8(att, xq, H * D, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.wo[(size_t) l], att, xq, y, act, act_cap);
        gpu::rms(y, mm.post_attn_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::add2(x, y, x1, N);
        // ---- dense FFN
        gpu::rms(x1, mm.ffn_norm[(size_t) l], h, N, 1, mm.eps);
        if (fast_exp) gpu::act_q8(h, xq, N, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.ffn_gate[(size_t) l], h, xq, dg, act, act_cap);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.ffn_up[(size_t) l], h, xq, du, act, act_cap);
        gpu::gelu_mul(dg, du, dh, mm.n_ff);
        if (fast_exp) gpu::act_q8(dh, xq, mm.n_ff, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.ffn_down[(size_t) l], dh, xq, dy, act, act_cap);
        gpu::rms(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, 1, mm.eps);
        // ---- router (device) and the routed expert pass (device pointers)
        gpu::rms(x1, nullptr, rt, N, 1, mm.eps);
        gpu::scale_mul(rt, 1.0f / std::sqrt((float) N), mm.gate_inp_scale[(size_t) l], N);
        gpu::gemv(mm.gate_inp[(size_t) l], rt, rl, nullptr, 1, 0, false, act, act_cap);
        gpu::router(mm.n_expert, K, rl, mm.down_scale[(size_t) l], reinterpret_cast<int32_t*>(ids), wts);
        gpu::rms(x1, mm.pre_ffw_norm_2[(size_t) l], he, N, 1, mm.eps);
        gpu::act_q8(he, xq, N, nullptr);
        gpu::group_picks(reinterpret_cast<int32_t*>(ids), K, grp_start, n_groups, ent_dst, ent_tok, ent_sel, nullptr);
        gpu::expert_ptrs(reinterpret_cast<int32_t*>(ids), K, ent_sel,
                         d_tier_dev + (size_t) l * (size_t) mm.n_expert, h_fallback[(size_t) l],
                         eptr_dev, &args->miss_flag, nullptr);
        gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr_dev), grp_start, n_groups, ent_dst, ent_tok, K,
                             mm.n_ff_exp, mm.N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey, nullptr);
        gpu::moe_sum(ey, wts, K, my, N);
        gpu::rms(my, mm.post_ffw_norm_2[(size_t) l], my, N, 1, mm.eps);
        // ---- combine
        gpu::add2(dy, my, y, N);
        gpu::rms(y, mm.post_ffw_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::resid_scale(x1, y, mm.out_scale[(size_t) l], x, N);
    }
}

/// Capture `step_body` once.  The graph is position-independent only for the slots it baked in at capture time, so the
/// KV write is what really decides reusability: for a RING layer the slot is `pos % cap`, which cycles, and for a global
/// layer it is `pos` itself.  A captured graph is therefore valid for ONE pos, and the forward re-captures whenever the
/// step it is about to run differs - which, for ring layers at least, is exactly the KV-window cycle.
bool G4State::capture_graph(std::string& err) {
    (void) err;
    if (graph_exec) return true;   // captured once, replayed at every position
    cudaGraph_t g = nullptr;
    std::fprintf(stderr, "g4: graph: begin capture (stream %p)\n", (void*) step_stream);
    const cudaError_t b = cudaStreamBeginCapture(step_stream, cudaStreamCaptureModeThreadLocal);
    if (b != cudaSuccess) {
        std::fprintf(stderr, "g4: graph: begin capture failed: %s\n", cudaGetErrorString(b));
        return false;
    }
    std::fprintf(stderr, "g4: graph: capture armed, running the step body\n");
    // G1b-3b: capture ONLY the layer stack.  The embedding read and the argmax sit outside it because they are the two
    // points the host actually talks to, and a capture that swallowed them would have nothing left to read back.
    for (int l = 0; l < m->n_layers; ++l) {
        step_layer(l);
    }
    std::fprintf(stderr, "g4: graph: step body done, ending capture\n");
    const cudaError_t e = cudaStreamEndCapture(step_stream, &g);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "g4: graph: end capture failed: %s\n", cudaGetErrorString(e));
        if (g) cudaGraphDestroy(g);
        return false;
    }
    if (!g) return false;
    cudaGraphExec_t ex = nullptr;
    const cudaError_t i = cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
    // The node count is the honest measure of what one launch now covers.
    size_t nodes = 0;
    cudaGraphGetNodes(g, nullptr, &nodes);
    cudaGraphDestroy(g);
    if (i != cudaSuccess) {
        std::fprintf(stderr, "g4: graph: instantiate failed: %s\n", cudaGetErrorString(i));
        return false;
    }
    graph_exec = (void*) ex;
    graph_nodes = (int) nodes;
    graph_pos0 = 0;
    std::fprintf(stderr, "g4: graph: captured the 30-layer decode step (%zu nodes); it replays at every position\n",
                 nodes);
    return true;
}

/// One position, all 30 layers, exactly as src/gemma4/g4ref.cu's forward().  One row at a time, so a decode step and a
/// prompt token take the identical path.
///
/// G1b-3b: when the lane allows it (tier + device router + not `--no-graph` + attention lane 0), the step runs as one
/// graph launch with a single 4-byte readback.  A cold expert makes the device pass set `miss_flag`; the host then
/// reruns the same (tok, pos) through the eager path, which stages the real expert and overwrites the same KV cell, so the
/// result is the ungraphed one rather than an approximation of it.
/// How many wholly-cold steps the graph may run before it is given up: enough to prove the tier cannot reach rho = 1.
static constexpr long long kGraphGiveUpAfter = 16;

void G4State::forward(int tok) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    // The step's arguments go to the device ONCE; from here on nothing reads them from the host.
    h_args->tok = tok;
    h_args->pos = pos;
    h_args->miss_flag = 0;
    G4CK(cudaMemcpyAsync(args, h_args, sizeof(G4StepArgs), cudaMemcpyHostToDevice, step_stream));

    // G1b-3b: the graph reproduces the decode step; `--dump-layers` is a debug capture of the same buffers and reads
    // them from the host, so it keeps the eager path.  Everything else is a per-step scalar the device args carry.
    const bool want_graph = graph_capturable && !no_graph && attn == 0 && mm.tier && dev_router && dump_layers_wanted == false;
    static bool once = false;
    if (!once) {
        once = true;
        std::fprintf(stderr, "g4: graph: gate capturable=%d no_graph=%d attn=%d tier=%d dev_router=%d layerdump=%d -> %s\n",
                     (int) graph_capturable, (int) no_graph, attn, mm.tier ? 1 : 0, (int) dev_router,
                     (int) dump_layers_wanted, want_graph ? "ON" : "off");
    }
    if (want_graph) {
        // Every per-step scalar is in device memory and every launch shape is fixed, so ONE capture replays at every
        // position - that is the whole point of the device-args design.
        if (!graph_exec) {
            std::string gerr;
            if (!capture_graph(gerr)) no_graph = true;   // fall back rather than fail: the eager path is the reference
        }
        if (graph_exec) {
            G4CK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph_exec), step_stream));
            G4CK(cudaMemcpyAsync(&h_args->argmax_id, &args->argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                 step_stream));
            G4CK(cudaMemcpyAsync(&h_args->miss_flag, &args->miss_flag, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                 step_stream));
            G4CK(cudaStreamSynchronize(step_stream));
            last_argmax = h_args->argmax_id;
            if (h_args->miss_flag == 0) {
                ++graph_replays;
                ++pos;   // rho = 1.000: one launch, one 8-byte readback, no per-layer host sync
                return;
            }
            // A cold pick: redo THIS position eagerly (the eager path overwrites the same KV cell and stages the real
            // expert), then keep the graph for the next step.  Disabling it for the rest of the run would throw the
            // capture away on the first prompt token that missed, which is what an earlier draft did - and it is not
            // what the fallback is for: rho < 1 costs the eager path for one step, not for the run.
            ++cold_fallbacks;
            h_args->miss_flag = 0;
            G4CK(cudaMemcpyAsync(args, h_args, sizeof(G4StepArgs), cudaMemcpyHostToDevice, step_stream));
            G4CK(cudaStreamSynchronize(step_stream));
            // A step is 240 picks (8 x 30), so a rho of even 0.99 still misses in roughly 9 of 10 steps: the graph then
            // costs one launch AND the whole eager redo, which is strictly worse than the eager path alone.  Measured at
            // rho 0.984: 18.6 tok/s graphed against 29.4 eager.  Rather than pay that for a whole run, give the graph up
            // once it has had a fair chance and never once served a step - and say so, instead of reporting a slow lane
            // as if it were the fast one.
            if (graph_replays == 0 && cold_fallbacks >= kGraphGiveUpAfter) {
                no_graph = true;
                std::fprintf(stderr,
                             "g4: graph: %lld cold steps and not one clean step (rho %.3f) - the eager redo costs more "
                             "than the launch saves, so the graph is off for the rest of this run\n",
                             cold_fallbacks, mm.tier ? mm.tier->stats().rho() : 0.0);
            }
        }
    }
    // ---- the eager path: the reference, and the fallback
    gpu::embed_row(mm.embd, tok, std::sqrt((float) N), x);
    for (int l = 0; l < mm.n_layers; ++l) {
        const bool sw = mm.swa[(size_t) l] != 0;
        const int H = mm.n_head, HKV = mm.n_kv[(size_t) l], D = mm.hd(l);
        const G4Rope rope = mm.rope(l);
        const G4KvLayer& c = kv[(size_t) l];
        const size_t sz_kv = (size_t) HKV * (size_t) D;
        // ---- attention
        gpu::rms(x, mm.attn_norm[(size_t) l], h, N, 1, mm.eps);
        if (fast_exp) gpu::act_q8(h, xq, N, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.wq[(size_t) l], h, xq, q, act, act_cap);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.wk[(size_t) l], h, xq, k, act, act_cap);
        if (mm.wv[(size_t) l].d)
            proj(fast_exp, gemv_fast, gemv_turbo, mm.wv[(size_t) l], h, xq, v, act, act_cap);
        else
            G4CK(cudaMemcpyAsync(v, k, sz_kv * 4, cudaMemcpyDeviceToDevice, step_stream));   // k_eq_v: V = K
        gpu::rms(q, mm.q_norm[(size_t) l], q, D, H, mm.eps);
        gpu::rms(k, mm.k_norm[(size_t) l], k, D, HKV, mm.eps);
        gpu::rms(v, nullptr, v, D, HKV, mm.eps);
        gpu::rope_apply(q, H, D, rope, pos);
        if (mm.wv[(size_t) l].d) {
            gpu::rope_apply(k, HKV, D, rope, pos);
            gpu::kv_store(c, pos, k, v);
        } else {
            gpu::kv_store_k_eq_v(c, pos, v, rope);
        }
        const int p0 = sw ? std::max(0, pos - mm.window + 1) : 0;
        const int n = pos - p0 + 1;
        const float* kd = nullptr;
        int kd_stride = 0, kd_off = 0;
        if (!mm.wv[(size_t) l].d) {
            gpu::kv_derive_range(c, 0, n, mm.k_norm[(size_t) l], rope, kderived, kderived_stride);
            kd = kderived;
            kd_stride = kderived_stride;
            kd_off = 0;
        }
        if (attn == 0)
            gpu::attn_exact(c, q, att, H, D, p0, n, kd, kd_stride, kd_off);
        else
            gpu::attn_split(c, q, att, pos, n, H, D, kd, kd_stride, kd_off, attn_part);
        if (fast_exp) gpu::act_q8(att, xq, H * D, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.wo[(size_t) l], att, xq, y, act, act_cap);
        gpu::rms(y, mm.post_attn_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::add2(x, y, x1, N);
        // ---- dense FFN
        gpu::rms(x1, mm.ffn_norm[(size_t) l], h, N, 1, mm.eps);
        if (fast_exp) gpu::act_q8(h, xq, N, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.ffn_gate[(size_t) l], h, xq, dg, act, act_cap);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.ffn_up[(size_t) l], h, xq, du, act, act_cap);
        gpu::gelu_mul(dg, du, dh, mm.n_ff);
        if (fast_exp) gpu::act_q8(dh, xq, mm.n_ff, nullptr);
        proj(fast_exp, gemv_fast, gemv_turbo, mm.ffn_down[(size_t) l], dh, xq, dy, act, act_cap);
        gpu::rms(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, 1, mm.eps);
        // ---- router: the softmax over 128, top-8 (order part of the result), renormalised, times the down scale
        gpu::rms(x1, nullptr, rt, N, 1, mm.eps);
        gpu::scale_mul(rt, 1.0f / std::sqrt((float) N), mm.gate_inp_scale[(size_t) l], N);
        gpu::gemv(mm.gate_inp[(size_t) l], rt, rl, nullptr, 1, 0, false, act, act_cap);
        if (dev_router) {
        gpu::router(mm.n_expert, K, rl, mm.down_scale[(size_t) l], reinterpret_cast<int32_t*>(ids), wts);
        } else {
            std::vector<float> r((size_t) mm.n_expert), dsc((size_t) mm.n_expert);
            G4CK(cudaMemcpyAsync(r.data(), rl, r.size() * 4, cudaMemcpyDeviceToHost, step_stream));
            G4CK(cudaStreamSynchronize(step_stream));
            G4CK(cudaMemcpyAsync(dsc.data(), mm.down_scale[(size_t) l], dsc.size() * 4, cudaMemcpyDeviceToHost, step_stream));
            const float mx = *std::max_element(r.begin(), r.end());
            double sum = 0;
            for (float& val : r) {
                val = (float) std::exp((double) (val - mx));
                sum += (double) val;
            }
            for (float& val : r) val = (float) ((double) val / sum);
            std::vector<int> idx((size_t) mm.n_expert);
            for (int i = 0; i < (int) idx.size(); ++i) idx[(size_t) i] = i;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                return r[(size_t) a] > r[(size_t) b] || (r[(size_t) a] == r[(size_t) b] && a < b);
            });
            std::vector<float> w((size_t) K);
            float ws = 0;
            for (int i = 0; i < K; ++i) ws += (w[(size_t) i] = r[(size_t) idx[(size_t) i]]);
            for (int i = 0; i < K; ++i) w[(size_t) i] = w[(size_t) i] / ws * dsc[(size_t) idx[(size_t) i]];
            G4CK(cudaMemcpyAsync(ids, idx.data(), (size_t) K * sizeof(int), cudaMemcpyHostToDevice, step_stream));
            G4CK(cudaMemcpyAsync(wts, w.data(), (size_t) K * 4, cudaMemcpyHostToDevice, step_stream));
        }
        // ---- routed experts
        gpu::rms(x1, mm.pre_ffw_norm_2[(size_t) l], he, N, 1, mm.eps);
        if (mm.tier) {
            experts(l);
        } else {
            gpu::gemv(mm.gate_up[(size_t) l], he, egu, ids, K, 0, true, act, act_cap);
            gpu::geglu(egu, (size_t) 2 * mm.n_ff_exp, (size_t) mm.n_ff_exp, eh, mm.n_ff_exp, K);
            gpu::gemv(mm.down[(size_t) l], eh, ey, ids, K, (size_t) mm.n_ff_exp, true, act, act_cap);
        }
        gpu::moe_sum(ey, wts, K, my, N);
        gpu::rms(my, mm.post_ffw_norm_2[(size_t) l], my, N, 1, mm.eps);
        // ---- combine
        gpu::add2(dy, my, y, N);
        gpu::rms(y, mm.post_ffw_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::resid_scale(x1, y, mm.out_scale[(size_t) l], x, N);
        if (layers) G4CK(cudaMemcpyAsync(layers + (size_t) l * N, x, (size_t) N * 4, cudaMemcpyDeviceToDevice, step_stream));
    }
    gpu::rms(x, mm.out_norm, h, N, 1, mm.eps);
    if (fast_exp) {
        gpu::act_q8(h, xq, N, nullptr);
        gpu::mmvq(mm.head.type, mm.head.d, xq, logits, mm.head.n_in, mm.head.n_out, nullptr);
    } else if (gemv_fast && mm.head.type == gpu::T_Q8_0) {
        gpu::act_q8_exact(h, act, mm.head.n_in);
        if (gemv_turbo) gpu::gemv_q8_0_fp32act_turbo(mm.head.d, act, logits, mm.head.n_in, mm.head.n_out, nullptr);
        else gpu::gemv_q8_0_fp32act(mm.head.d, act, logits, mm.head.n_in, mm.head.n_out, nullptr);
    } else {
        gpu::gemv(mm.head, h, logits, nullptr, 1, 0, true, act, act_cap);
    }
    if (mm.softcap > 0) gpu::softcap(logits, mm.softcap, mm.n_vocab);
    // G1b-3b: the greedy token on the device, 4 bytes instead of the whole 1 MiB vocabulary.
    g4_argmax_dev(logits, mm.n_vocab, &args->argmax_id, step_stream);
    G4CK(cudaMemcpyAsync(&h_args->argmax_id, &args->argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, step_stream));
    G4CK(cudaStreamSynchronize(step_stream));
    last_argmax = h_args->argmax_id;
    ++pos;   // one position per call, after all 30 layers (g4ref's forward() increments once at the end)
}

G4State* new_state(const G4Model& m, const G4Opts& o, std::string& err) {
    auto* st = new G4State();
    if (!st->init(m, o, err)) {
        delete st;
        return nullptr;
    }
    return st;
}
// ----------------------------------------------------------------------------------------------------------- the API

struct G4Engine {
    G4Model model;
    std::unique_ptr<G4State> state;
    G4Opts o;
};

G4Engine* g4_open(const std::string& path, const G4Opts& o, std::string& err) {
    auto* e = new G4Engine();
    e->o = o;
    // The loader sizes the cache before it places the experts (so the reserve survives both), and hands the state over.
    G4State* st = nullptr;
    if (!e->model.load(path, o, err, &st)) {
        delete e;
        return nullptr;
    }
    e->state.reset(st);
    // G1b-3b: the tier is open now, so build the residency table the device router reads (a load-time upload, never a
    // per-step one).  Done here because the tier lives in the model and the state is complete by this point.
    e->state->upload_tier_table();
    return e;
}

void g4_close(G4Engine* e) { delete e; }
int g4_vocab(const G4Engine* e) { return e->model.n_vocab; }
int g4_n_layers(const G4Engine* e) { return e->model.n_layers; }
int64_t g4_position(const G4Engine* e) { return e->state->pos; }
void g4_reset(G4Engine* e) {
    e->state->pos = 0;
    e->state->last_argmax = -1;   // G1b-3b: a stale device argmax must not survive a reset
}
const float* g4_logits(const G4Engine* e) { return e->state->logits; }

void g4_step(G4Engine* e, int tok) { e->state->forward(tok); }

void g4_set_picks_file(G4Engine* e, const char* path) {
    if (!path || !*path) return;
    std::FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "g4: cannot write the picks to %s\n", path);
        return;
    }
    e->state->picks = f;
}

int g4_argmax(const G4Engine* e) {
    // G1b-3b: the forward already computed the greedy token on the device (`args->argmax_id`), so this is a cached read
    // and not a 1 MiB copy.  `--dump-full-logits` goes through g4_copy_logits, so it is unaffected.
    if (e->state->last_argmax >= 0) return e->state->last_argmax;
    static thread_local std::vector<float> lg;
    lg.resize((size_t) e->model.n_vocab);
    G4CK(cudaMemcpy(lg.data(), e->state->logits, lg.size() * 4, cudaMemcpyDeviceToHost));
    int best = 0;
    for (int i = 1; i < (int) lg.size(); ++i)
        if (lg[(size_t) i] > lg[(size_t) best]) best = i;
    return best;
}

bool g4_copy_logits(const G4Engine* e, float* dst, int64_t n) {
    if (n < (int64_t) e->model.n_vocab) return false;
    G4CK(cudaMemcpy(dst, e->state->logits, (size_t) e->model.n_vocab * 4, cudaMemcpyDeviceToHost));
    return true;
}

bool g4_copy_layer_states(const G4Engine* e, float* dst) {
    const size_t n = (size_t) e->model.n_layers * (size_t) e->model.N;
    G4CK(cudaMemcpy(dst, e->state->layers, n * 4, cudaMemcpyDeviceToHost));
    return true;
}

int g4_n_embd(const G4Engine* e) { return e->model.N; }

void g4_memory(const G4Engine* e, size_t* free_bytes, size_t* total_bytes, double* pinned_gib) {
    if (free_bytes) G4CK(cudaMemGetInfo(free_bytes, total_bytes));
    if (pinned_gib) *pinned_gib = e->model.host_gib;
}

bool g4_tier_stats(const G4Engine* e, double* rho, long long* picks, long long* cold, double* wire_gib) {
    if (!e->model.tier) return false;
    const G4TierStats& s = e->model.tier->stats();
    if (rho) *rho = s.rho();
    if (picks) *picks = s.picks;
    if (cold) *cold = s.cold;
    if (wire_gib) *wire_gib = (double) s.dma_bytes / (double) (1 << 30);
    return true;
}

bool g4_graph_stats(const G4Engine* e, int* nodes, long long* replays, long long* cold_fallbacks) {
    if (!e->state->graph_exec) return false;
    if (nodes) *nodes = e->state->graph_nodes;
    if (replays) *replays = e->state->graph_replays;
    if (cold_fallbacks) *cold_fallbacks = e->state->cold_fallbacks;
    return true;
}

/// The tier, when one is open: h, the resident / cold counts, both footprints and the ranking it used.
const char* g4_tier_line(const G4Engine* e) {
    static std::string s;
    s = e->model.tier ? e->model.tier->line() : std::string();
    return s.c_str();
}

}  // namespace strata::models::gemma4
