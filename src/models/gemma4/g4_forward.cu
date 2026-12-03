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
#include "g4_kernels.hpp"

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

    // pass 2: the routed experts, layer by layer: VRAM while `reserve` stays free, else pinned host memory.
    for (int l = 0; l < n_layers; ++l) {
        std::vector<std::pair<const strata::TensorInfo*, size_t>> ex;
        for (size_t sh = 0; sh < gm.size(); ++sh)
            for (const strata::TensorInfo& ti : gm.shard(sh).tensors())
                if (is_exp(ti) && ti.name.rfind(LN(l, ""), 0) == 0) ex.emplace_back(&ti, sh);
        size_t fr = 0, tot = 0;
        G4CK(cudaMemGetInfo(&fr, &tot));
        // The blob's real allocation is padded (every expert row is 256-byte aligned and the gate_up / down halves are
        // packed into one stride), so the placement has to compare against THAT number: deciding on the unpacked payload
        // (what g4ref did) let the padding spend the reserve, and one measured pp512 run ended 1000 MiB free with the
        // 1024 MiB floor claimed kept.
        const strata::TensorInfo* tgu_ti = nullptr;
        const strata::TensorInfo* tdn_ti = nullptr;
        size_t sgu = 0, sdn = 0;
        for (const auto& [ti, sh] : ex) {
            if (ti->name == LN(l, "ffn_gate_up_exps.weight")) { tgu_ti = ti; sgu = sh; }
            if (ti->name == LN(l, "ffn_down_exps.weight")) { tdn_ti = ti; sdn = sh; }
        }
        if (!tgu_ti || !tdn_ti) {
            err = LN(l, "ffn_gate_up_exps / ffn_down_exps missing");
            return false;
        }
        const size_t gu_e = strata::tensor_payload_bytes(*tgu_ti) / (size_t) n_expert;
        const size_t dn_e = strata::tensor_payload_bytes(*tdn_ti) / (size_t) n_expert;
        const size_t align = 256;
        const size_t gu_pad = (gu_e + align - 1) / align * align;
        const size_t st = (gu_pad + dn_e + align - 1) / align * align;
        const size_t total = st * (size_t) n_expert + 4096;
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
        const int tgu = (int) tgu_ti->type, tdn = (int) tdn_ti->type;
        const uint8_t* src_gu = gm.shard(sgu).tensor_data(*tgu_ti);
        const uint8_t* src_dn = gm.shard(sdn).tensor_data(*tdn_ti);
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
    gpu_gib = (double) bytes / (1 << 30);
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
    float* kderived = nullptr; // [n_kv][ctx][max head] when keqv_cells
    int kderived_stride = 0;
    float *x = nullptr, *x1 = nullptr, *h = nullptr, *y = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
          *att = nullptr, *dg = nullptr, *du = nullptr, *dh = nullptr, *dy = nullptr, *rt = nullptr, *rl = nullptr,
          *he = nullptr, *egu = nullptr, *eh = nullptr, *ey = nullptr, *my = nullptr, *wts = nullptr, *logits = nullptr,
          *act = nullptr;
    int* ids = nullptr;
    float* layers = nullptr;   // optional per-layer capture (g4_copy_layer_states)
    size_t act_cap = 0;
    std::vector<G4KvLayer> kv;
    size_t kv_bytes = 0;

    bool init(const G4Model& model, const G4Opts& o, std::string& err);
    void forward(int tok);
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
    const int N = model.N, K = model.top_k, FE = model.n_ff_exp;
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
    size_t fr = 0, tot = 0;
    G4CK(cudaMemGetInfo(&fr, &tot));
    std::fprintf(stderr,
                 "g4: state: context %d, KV %s %.2f GiB; the 5 global layers are k_eq_v (one cell a position: "
                 "%.1f KiB each at this context), %.2f GiB of VRAM free after the state\n",
                 ctx, kv_name(o.kv), (double) kv_bytes / (1 << 30),
                 (double) (max_kv * max_hd * kv_elem_bytes(o.kv)) / 1024.0, (double) fr / (1 << 30));
    return true;
}

/// One position, all 30 layers, exactly as src/gemma4/g4ref.cu's forward().  One row at a time, so a decode step and a
/// prompt token take the identical path.
void G4State::forward(int tok) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    gpu::embed_row(mm.embd, tok, std::sqrt((float) N), x);
    for (int l = 0; l < mm.n_layers; ++l) {
        const bool sw = mm.swa[(size_t) l] != 0;
        const int H = mm.n_head, HKV = mm.n_kv[(size_t) l], D = mm.hd(l);
        const G4Rope rope = mm.rope(l);
        const G4KvLayer& c = kv[(size_t) l];
        const size_t sz_kv = (size_t) HKV * (size_t) D;
        // ---- attention
        gpu::rms(x, mm.attn_norm[(size_t) l], h, N, 1, mm.eps);
        gpu::gemv(mm.wq[(size_t) l], h, q, nullptr, 1, 0, true, act, act_cap);
        gpu::gemv(mm.wk[(size_t) l], h, k, nullptr, 1, 0, true, act, act_cap);
        if (mm.wv[(size_t) l].d)
            gpu::gemv(mm.wv[(size_t) l], h, v, nullptr, 1, 0, true, act, act_cap);
        else
            G4CK(cudaMemcpy(v, k, sz_kv * 4, cudaMemcpyDeviceToDevice));   // k_eq_v: V = K (before its norm)
        gpu::rms(q, mm.q_norm[(size_t) l], q, D, H, mm.eps);
        gpu::rms(k, mm.k_norm[(size_t) l], k, D, HKV, mm.eps);
        gpu::rms(v, nullptr, v, D, HKV, mm.eps);
        gpu::rope_apply(q, H, D, rope, pos);
        if (mm.wv[(size_t) l].d) {
            gpu::rope_apply(k, HKV, D, rope, pos);
            gpu::kv_store(c, pos, k, v);
        } else {
            // k_eq_v: the cell IS the normed k projection (the value); the key of every position this row reads is
            // derived from those cells once, in float, as K = rope(V * k_norm) - the same two floats llama.cpp's graph
            // multiplies (normed, then the k_norm weights), so this agrees with g4ref exactly.
            gpu::kv_store_k_eq_v(c, pos, v, rope);
        }
        const int p0 = sw ? std::max(0, pos - mm.window + 1) : 0;
        const int n = pos - p0 + 1;
        const float* kd = nullptr;
        int kd_stride = 0, kd_off = 0;
        if (!mm.wv[(size_t) l].d) {
            // the scratch holds the whole row range [0, n), and `kd_off` is where this row's first key starts in it
            gpu::kv_derive_range(c, 0, n, mm.k_norm[(size_t) l], rope, kderived, kderived_stride);
            kd = kderived;
            kd_stride = kderived_stride;
            kd_off = 0;
        }
        if (attn == 0)
            gpu::attn_exact(c, q, att, H, D, p0, n, kd, kd_stride, kd_off);
        else
            gpu::attn_split(c, q, att, pos, n, H, D, kd, kd_stride, kd_off);
        gpu::gemv(mm.wo[(size_t) l], att, y, nullptr, 1, 0, true, act, act_cap);
        gpu::rms(y, mm.post_attn_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::add2(x, y, x1, N);
        // ---- dense FFN
        gpu::rms(x1, mm.ffn_norm[(size_t) l], h, N, 1, mm.eps);
        gpu::gemv(mm.ffn_gate[(size_t) l], h, dg, nullptr, 1, 0, true, act, act_cap);
        gpu::gemv(mm.ffn_up[(size_t) l], h, du, nullptr, 1, 0, true, act, act_cap);
        gpu::gelu_mul(dg, du, dh, mm.n_ff);
        gpu::gemv(mm.ffn_down[(size_t) l], dh, dy, nullptr, 1, 0, true, act, act_cap);
        gpu::rms(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, 1, mm.eps);
        // ---- router (the host pass of g4ref: exact, and the top-8 order is part of the result)
        gpu::rms(x1, nullptr, rt, N, 1, mm.eps);
        gpu::scale_mul(rt, 1.0f / std::sqrt((float) N), mm.gate_inp_scale[(size_t) l], N);
        gpu::gemv(mm.gate_inp[(size_t) l], rt, rl, nullptr, 1, 0, false, act, act_cap);
        std::vector<float> r((size_t) mm.n_expert), dsc((size_t) mm.n_expert);
        G4CK(cudaMemcpy(r.data(), rl, r.size() * 4, cudaMemcpyDeviceToHost));
        G4CK(cudaMemcpy(dsc.data(), mm.down_scale[(size_t) l], dsc.size() * 4, cudaMemcpyDeviceToHost));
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
        G4CK(cudaMemcpy(ids, idx.data(), (size_t) K * sizeof(int), cudaMemcpyHostToDevice));
        G4CK(cudaMemcpy(wts, w.data(), (size_t) K * 4, cudaMemcpyHostToDevice));
        // ---- routed experts: [gate | up] fused, GeGLU, down, the weighted sum
        gpu::rms(x1, mm.pre_ffw_norm_2[(size_t) l], he, N, 1, mm.eps);
        gpu::gemv(mm.gate_up[(size_t) l], he, egu, ids, K, 0, true, act, act_cap);
        gpu::geglu(egu, (size_t) 2 * mm.n_ff_exp, (size_t) mm.n_ff_exp, eh, mm.n_ff_exp, K);
        gpu::gemv(mm.down[(size_t) l], eh, ey, ids, K, (size_t) mm.n_ff_exp, true, act, act_cap);
        gpu::moe_sum(ey, wts, K, my, N);
        gpu::rms(my, mm.post_ffw_norm_2[(size_t) l], my, N, 1, mm.eps);
        // ---- combine
        gpu::add2(dy, my, y, N);
        gpu::rms(y, mm.post_ffw_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::resid_scale(x1, y, mm.out_scale[(size_t) l], x, N);
        if (layers) G4CK(cudaMemcpy(layers + (size_t) l * N, x, (size_t) N * 4, cudaMemcpyDeviceToDevice));
    }
    gpu::rms(x, mm.out_norm, h, N, 1, mm.eps);
    gpu::gemv(mm.head, h, logits, nullptr, 1, 0, true, act, act_cap);
    if (mm.softcap > 0) gpu::softcap(logits, mm.softcap, mm.n_vocab);
    G4CK(cudaDeviceSynchronize());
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
    return e;
}

void g4_close(G4Engine* e) { delete e; }
int g4_vocab(const G4Engine* e) { return e->model.n_vocab; }
int g4_n_layers(const G4Engine* e) { return e->model.n_layers; }
int64_t g4_position(const G4Engine* e) { return e->state->pos; }
void g4_reset(G4Engine* e) { e->state->pos = 0; }
const float* g4_logits(const G4Engine* e) { return e->state->logits; }

void g4_step(G4Engine* e, int tok) { e->state->forward(tok); }

int g4_argmax(const G4Engine* e) {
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

}  // namespace strata::models::gemma4
