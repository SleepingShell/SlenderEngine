// src/models/inkling2/inkling2_gpu.cu - the Inkling 2 Mini forward on the GPU (MR-7a).
//
// This is the host forward (`namespace ink2` in inkling2.cu) on the device: the same 48 logical applications, the same
// prelude / loop-pass / post-loop order, the same convs, the same depth mix and cross-pass control, the same attention
// with the relative bias and the virtual zero sink, the same Situ MoE.  Two decisions make that fit in 12 GB:
//
//   * **Placement.**  The dense weights (1.57 GiB of F32 / Q8_0 / Q6_K / BF16 and the two 201k-row tables) and the
//     per-expert scale tensors live in VRAM.  The expert tensors stay in the file and are staged one layer at a time,
//     never dequantized: 10.94 GiB of raw NVFP4 / Q5_K / Q4_K / IQ4_XS / Q5_0 / IQ4_NL blocks would not fit beside the
//     dense weights, but one layer's pair is 0.32-0.61 GiB, so a layer uploads its own slices and drops them when it
//     is done.  The kernels decode the blocks where they are, which keeps a layer's expert cost a read of the file
//     rather than a dequantization of it.
//   * **State.**  What a token needs from the past is per-application: the K/V still in reach (a 1,024-position ring on
//     the 40 sliding-window slots, an append-only cache on the 8 full-attention ones) and the last NCONV-1 columns of
//     the four short convs.  That is 48 slots' worth, and it fits in VRAM.
//
// Prefill runs the same 48 applications over the prompt's columns in chunks of up to `kCols`, writing every position's
// K/V on the way, so the session comes out ready to step one token at a time.  Every intermediate is column-per-token
// ([rows][cols], columns contiguous), exactly the host's `M`, so a chunk of n columns is the same code as one token.
//
// What this file is NOT: no CUDA graph capture and no micro-tuning (that is MR-7b), no residency manager beyond the
// per-layer expert window, and no Q-STD panel (INK-8's row).
#include "inkling2_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include <strata/artifact/gguf_reader.hpp>

#include "ink2_dump.hpp"
#include "ink2_kernels.hpp"
#include "memory/detail.hpp"

namespace strata::ink2gpu {
namespace {

constexpr int kCols = 8;      ///< the widest activation batch (prefill chunks); 1 for a decode step
constexpr int kMaxBank = 6;   ///< the largest depth bank (the block-start streams of one pass)
/// The capacity a full-attention slot is allocated with.  A slot that is not `swa` is append-only, so `cap` only has to
/// cover the positions the run actually reaches; 256 is the floor `ensure_cap` grew from, kept so the wrap and the
/// long prompts still take the same doubling path.
constexpr int kFullCap = 256;

/// The engine's stream, for the free functions that have to name it (the dump helpers).  One engine, one stream.
cudaStream_t g_stream = nullptr;

/// a device buffer that grows to the largest request and is never shrunk
///
/// **The free before the regrow must wait for the engine's stream.**  Every reader of these buffers is a kernel on a
/// `cudaStreamNonBlocking` stream, and `cudaFree` is only implicitly synchronous for allocations on the same device -
/// it does not drain a non-blocking stream.  Without the wait a recycled address can be handed to the new buffer while
/// a queued kernel still reads the old one, which is a wrong answer rather than a crash.  There is one stream per
/// engine, so every `Dev` may use it.
struct Dev {
    void* p = nullptr;
    size_t n = 0;
    cudaStream_t stream = nullptr;

    void* raw(size_t bytes) {
        if (bytes > n) {
            if (p) {
                if (stream) CK(cudaStreamSynchronize(stream));
                cudaFree(p);
            }
            if (cudaMalloc(&p, bytes) != cudaSuccess) {
                std::fprintf(stderr, "ink2gpu: device allocation of %.1f MiB failed\n", bytes / 1048576.0);
                std::exit(1);
            }
            n = bytes;
        }
        return p;
    }
    float* f(size_t floats) { return (float*) raw(floats * sizeof(float)); }
    void release() {
        if (p) {
            if (stream) cudaStreamSynchronize(stream);
            cudaFree(p);
        }
        p = nullptr;
        n = 0;
    }
};

/// one weight tensor on the device: the file's bytes as they are, plus the geometry the GEMV needs
struct W {
    void* p = nullptr;
    size_t bytes = 0;
    int type = 0;
    int n_in = 0;    ///< ne0, the contiguous reduction dimension
    int n_out = 0;   ///< ne1 (rows), or 1 for a 1-D tensor

    void free_dev() {
        if (p) cudaFree(p);
        p = nullptr;
        bytes = 0;
    }
    bool present() const { return p != nullptr; }
    const float* f() const { return (const float*) p; }
    float* m() const { return (float*) p; }
};

/// one logical slot's decode state (the host's `SlotState`)
struct Slot {
    bool swa = true;
    int cap = 0;                 ///< WINDOW on a local slot; grows on a full one
    float* ck = nullptr;
    float* cv = nullptr;
    float* hk = nullptr;         ///< [NCONV-1][KVROW] the K pre-conv history, most recent first
    float* hv = nullptr;
    float* hp = nullptr;         ///< [NCONV-1][NE] the attention output before attn_post_conv
    float* hm = nullptr;         ///< [NCONV-1][NE] the MoE output before ffn_post_conv
    int* filled_k = nullptr;
    int* filled_v = nullptr;
    int* filled_p = nullptr;
    int* filled_m = nullptr;
};

/// one physical block's weights
struct Block {
    int phys = -1;
    bool swa = true;
    W q, k, v, out, gate, rel;
    W qclip, relclip, relbias, sink, kconv, vconv;
    W postconv, ffnpostconv, ffnnorm, router, resq, ffnresq, attn_norm;
    W qn, kn, vn, kconvp, vconvp;
    W ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    bool has_ctrl = false;
    W gu_scale, dn_scale, bias;
    bool has_gu_scale = false, has_dn_scale = false;
};

/// the working set of one application, all column-per-token
struct Work {
    float* cur;
    float* inp_sa;
    float* inputs;      ///< [3][NE][c]
    float* msg;         ///< [4][NE][c]
    float* msg_in;      ///< [NE][c]
    float* xi;          ///< [3][NE][c]
    float* proj;        ///< [3072][c]
    float* proj2;       ///< [3072][c]
    float* attn;        ///< [NHEADS*HD][c]
    float* gate;        ///< [NHEADS*HD][c]
    float* k;           ///< [KVROW][c] post-conv K
    float* v;           ///< [KVROW][c] post-conv V
    float* xk;          ///< [KVROW][c] the K projection (conv history)
    float* xv;          ///< [KVROW][c] the V projection (conv history)
    float* r;           ///< [NHEADS*RELLEN][c]
    float* dyn;         ///< [NCONV*NKVH][c]
    float* sink;        ///< [NHEADS][c]
    float* wo;
    float* post;
    float* ffn_inp;
    float* cur2;
    float* router;      ///< [NEXP][c]
    float* moe;
    float* ffn_out;
    float* res;
    float* cat;         ///< [2*NE][c]
    float* g64;         ///< [64][c]
    float* gain;
    float* forget;
    float* tmp;         ///< [NE][c]
    float* q4;          ///< [4][NE] the message query rows
    float* parts;       ///< [TOPK][NE]
    int32_t* ids;       ///< [TOPK][c]
    float* weights;     ///< [TOPK][c]
    float* logits;      ///< [N_VOCAB_UNPADDED]
};

int work_floats(int c) {
    return 4 * NE * c                 // cur, inp_sa, msg_in, tmp
           + 3 * NE * c               // inputs
           + 4 * NE * c               // msg
           + 3 * NE * c               // xi
           + 2 * 3072 * c             // proj, proj2
           + 2 * (NHEADS * HD) * c    // attn, gate
           + 4 * KVROW * c            // k, v, xk, xv
           + (NHEADS * RELLEN) * c + (NCONV * NKVH) * c + NHEADS * c
           + 4 * NE * c               // wo, post, ffn_inp, cur2
           + NEXP * c + NE * c + NE * c + NE * c   // router, moe, ffn_out, res
           + 2 * NE * c + 64 * c + 2 * NE * c      // cat, g64, gain, forget  (== 2*NE*c + 64*c + 2*NE*c)
           + 4 * NE + TOPK * NE + 2 * TOPK * c + N_VOCAB_UNPADDED + 256;
}

Work split_work(float* base, int c) {
    Work w{};
    auto take = [&](int count) {
        float* p = base;
        base += count;
        return p;
    };
    w.cur = take(NE * c);
    w.inp_sa = take(NE * c);
    w.inputs = take(3 * NE * c);
    w.msg = take(4 * NE * c);
    w.msg_in = take(NE * c);
    w.xi = take(3 * NE * c);
    w.proj = take(3072 * c);
    w.proj2 = take(3072 * c);
    w.attn = take(NHEADS * HD * c);
    w.gate = take(NHEADS * HD * c);
    w.k = take(KVROW * c);
    w.v = take(KVROW * c);
    w.xk = take(KVROW * c);
    w.xv = take(KVROW * c);
    w.r = take(NHEADS * RELLEN * c);
    w.dyn = take(NCONV * NKVH * c);
    w.sink = take(NHEADS * c);
    w.wo = take(NE * c);
    w.post = take(NE * c);
    w.ffn_inp = take(NE * c);
    w.cur2 = take(NE * c);
    w.router = take(NEXP * c);
    w.moe = take(NE * c);
    w.ffn_out = take(NE * c);
    w.res = take(NE * c);
    w.cat = take(2 * NE * c);
    w.g64 = take(64 * c);
    w.gain = take(NE * c);
    w.forget = take(NE * c);
    w.tmp = take(NE * c);
    w.q4 = take(4 * NE);
    w.parts = take(TOPK * NE);
    w.ids = (int32_t*) take(TOPK * c);
    w.weights = take(TOPK * c);
    w.logits = take(N_VOCAB_UNPADDED);
    return w;
}

/// the host-side job description (the kernel's ExpertJob, kept here so the header stays clean)
struct JobHost {
    int expert;
    int dst;
    float weight;
};

/// Read `bytes` back to the host, ordered against the engine's own stream.
///
/// **`cudaMemcpy` is not enough here.**  The engine runs on a NON-BLOCKING stream, and a plain `cudaMemcpy` only
/// interleaves with the legacy default stream - it does not wait for a non-blocking one.  Every host read of the
/// device (a slot's conv history depth, the router's ids) went through that path first, which made the "value" it read
/// whatever the GPU had got to.  Routing every read through this helper is what makes the engine's stream the only
/// ordering that matters.
void read_back(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
}

/// Copy one device tensor out and store it as the dump's column `col` under "<ll>_<what>".
///
/// The device forward runs one token at a time, so a tensor is produced one column per call; `dump_put_col` buffers
/// the columns and the forward's end writes each tensor once with all `nt` of them, which is exactly the layout the
/// comparator and the NumPy reference read.  (`ncols` is the chunk width - 1 here - and is only used to size the copy.)
void dump_tensor_col(const char* what, int il, const float* p, int rows, int ncols, int col, cudaStream_t s) {
    static std::vector<float> host;
    host.resize((size_t) rows * (size_t) ncols);
    read_back(host.data(), p, sizeof(float) * host.size(), s);
    char name[48];
    std::snprintf(name, sizeof name, "%02d_%s", il, what);
    for (int c = 0; c < ncols; ++c)
        ink2::dump_put_col(name, rows, col + c, host.data() + (size_t) c * (size_t) rows);
}

/// the same for an int32 tensor (the router's top-k ids)
void dump_tensor_i32_col(const char* what, int il, const int32_t* p, int rows, int ncols, int col, cudaStream_t s) {
    static std::vector<int32_t> host;
    host.resize((size_t) rows * (size_t) ncols);
    read_back(host.data(), p, sizeof(int32_t) * host.size(), s);
    char name[48];
    std::snprintf(name, sizeof name, "%02d_%s", il, what);
    for (int c = 0; c < ncols; ++c)
        ink2::dump_puti_col(name, rows, col + c, host.data() + (size_t) c * (size_t) rows);
}

/// the same for a tensor whose name carries no slot prefix (`emb`, `tok_norm`, `out_mixed`, `out_normed`)
void dump_tensor_plain(const char* what, const float* p, int rows, int ncols, int col, cudaStream_t s) {
    static std::vector<float> host;
    host.resize((size_t) rows * (size_t) ncols);
    read_back(host.data(), p, sizeof(float) * host.size(), s);
    for (int c = 0; c < ncols; ++c)
        ink2::dump_put_col(what, rows, col + c, host.data() + (size_t) c * (size_t) rows);
}

/// where this forward's columns start, and how many it writes
int g_dump_base = 0;
int g_dump_nt = 0;

}  // namespace

// =================================================================================================================
// The device model
// =================================================================================================================
struct GpuModel::Impl {
    const strata::GgufModel* gm = nullptr;
    std::vector<Block> blocks;
    W emb, head, tok_norm, out_res_q, out_norm, res_q, res_kv;
    std::vector<Slot> slots;

    Dev d_work, d_bank, d_jobs, d_keep;
    Work work;
    int work_cols = 0;
    size_t bank_cols = 0;
    /// the depth bank's state columns: per block-start stream, a [c][NE] buffer
    float* bank_buf[kMaxBank] = {};
    float** bank_ptrs = nullptr;       ///< device array of the above (kMaxBank pointers)
    int bank_n = 0;

    cudaStream_t stream = nullptr;
    size_t dense_bytes = 0, expert_window_bytes = 0, state_bytes = 0;
    int64_t pos = 0;
    bool msg_on = false;

    int staged_layer = -1;
    W st_gu, st_dn;
    JobHost jobs_host[TOPK];
    int n_jobs = 0;
    float** bank_prev_ptrs = nullptr;
    float* prev_bank_cols[kMaxBank] = {};

    ~Impl() { release_all(); }

    void release_all();
    W upload(const std::string& name);
    W upload_opt(const std::string& name, bool* ok);
    W upload_padded_relbias(const std::string& name);
    void load_dense();
    void init_slots();
    void ensure_work(int ncols);
    void ensure_bank(int ncols);
    void ensure_cap(Slot& s, int need);
    void stage_experts(int phys);
    void unstage_experts();
    void reset_state();

    void forward(const std::vector<int>& ids, float* logits_host);
    void apply(int il, int ip, int ncols, int base);
    void control_into(float* dst, const float* cur, const float* msg, const Block& b, int j, int ncols);
    void head_row(int ncols, float* logits_host);
};

// ---------------------------------------------------------------------------------------------------------------
// Buffers and loading
// ---------------------------------------------------------------------------------------------------------------

void GpuModel::Impl::release_all() {
    // A forward's kernels may still be queued when the model is destroyed; drain the engine's stream before any of the
    // buffers they read are handed back to the allocator.
    if (stream) cudaStreamSynchronize(stream);
    for (auto& b : blocks) {
        for (W* w : {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.rel, &b.qclip, &b.relclip, &b.relbias, &b.sink, &b.kconv,
                     &b.vconv, &b.postconv, &b.ffnpostconv, &b.ffnnorm, &b.router, &b.resq, &b.ffnresq, &b.attn_norm,
                     &b.qn, &b.kn, &b.vn, &b.kconvp, &b.vconvp, &b.gu_scale, &b.dn_scale, &b.bias})
            w->free_dev();
        for (int c = 0; c < 4; ++c) {
            b.ctrl_down[c].free_dev();
            b.ctrl_gain[c].free_dev();
            b.ctrl_forget[c].free_dev();
        }
    }
    blocks.clear();
    for (W* w : {&emb, &head, &tok_norm, &out_res_q, &out_norm, &res_q, &res_kv}) w->free_dev();
    for (auto& s : slots) {
        for (float** p : {&s.ck, &s.cv, &s.hk, &s.hv, &s.hp, &s.hm})
            if (*p) cudaFree(*p);
        for (int** p : {&s.filled_k, &s.filled_v, &s.filled_p, &s.filled_m})
            if (*p) cudaFree(*p);
    }
    slots.clear();
    d_work.release();
    d_bank.release();
    d_jobs.release();
    d_keep.release();
    if (bank_prev_ptrs) cudaFree(bank_prev_ptrs);
    bank_prev_ptrs = nullptr;
    if (bank_ptrs) cudaFree(bank_ptrs);
    bank_ptrs = nullptr;
    if (stream) cudaStreamDestroy(stream);
    stream = nullptr;
}

W GpuModel::Impl::upload(const std::string& name) {
    size_t sh = 0;
    const strata::TensorInfo* t = gm->find(name, &sh);
    if (!t) {
        std::fprintf(stderr, "ink2gpu: missing tensor %s\n", name.c_str());
        std::exit(1);
    }
    W w;
    w.type = (int) t->type;
    w.n_in = (int) t->shape[0];
    w.n_out = t->shape.size() > 1 ? (int) t->shape[1] : 1;
    const size_t rb = row_bytes(w.type, w.n_in);
    if (!rb) {
        std::fprintf(stderr, "ink2gpu: %s has type %u, which the kernels do not decode\n", name.c_str(), t->type);
        std::exit(1);
    }
    w.bytes = rb * (size_t) (t->elements() / (uint64_t) w.n_in);
    CK(cudaMalloc(&w.p, w.bytes));
    CK(cudaMemcpyAsync(w.p, gm->shard(sh).tensor_data(*t), w.bytes, cudaMemcpyHostToDevice, stream));
    dense_bytes += w.bytes;
    return w;
}

W GpuModel::Impl::upload_opt(const std::string& name, bool* ok) {
    *ok = gm->find(name, nullptr) != nullptr;
    if (!*ok) return W{};
    return upload(name);
}

/// `attn_rel_bias.weight` is [RELLEN][RELEXT]; the attention clamps a distance of RELEXT or more to row RELEXT, which
/// llama.cpp provides by padding the table with one zero row (`ggml_pad(..., 0, 1)`).  The host path does the same.
W GpuModel::Impl::upload_padded_relbias(const std::string& name) {
    W w = upload(name);
    std::vector<float> host((size_t) (RELEXT + 1) * RELLEN, 0.0f);
    // the read has to be ordered against the engine's stream, which the synchronous form does not do
    CK(cudaMemcpyAsync(host.data(), w.p, w.bytes, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    W p;
    p.type = 0;
    p.n_in = RELLEN;
    p.n_out = RELEXT + 1;
    p.bytes = host.size() * sizeof(float);
    CK(cudaMalloc(&p.p, p.bytes));
    CK(cudaMemcpyAsync(p.p, host.data(), p.bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaStreamSynchronize(stream));   // `host` must not be reused under an in-flight copy
    w.free_dev();
    dense_bytes += p.bytes;
    return p;
}

void GpuModel::Impl::load_dense() {
    blocks.resize((size_t) NPHYS);
    for (int i = 0; i < NPHYS; ++i) {
        Block& b = blocks[(size_t) i];
        b.phys = i;
        b.swa = !(i == 5 || i == 11 || i == 17 || i == 23);
        const std::string p = "blk." + std::to_string(i) + ".";
        b.q = upload(p + "attn_q.weight");
        b.k = upload(p + "attn_k.weight");
        b.v = upload(p + "attn_v.weight");
        b.out = upload(p + "attn_output.weight");
        b.gate = upload(p + "attn_gate.weight");
        b.qclip = upload(p + "attn_q_clip.weight");
        b.sink = upload(p + "attn_sink_proj.weight");
        b.rel = upload(p + "attn_rel.weight");
        b.relbias = upload_padded_relbias(p + "attn_rel_bias.weight");
        b.relclip = upload(p + "attn_rel_clip.weight");
        b.kconv = upload(p + "attn_k_conv.weight");
        b.vconv = upload(p + "attn_v_conv.weight");
        b.postconv = upload(p + "attn_post_conv.weight");
        b.ffnpostconv = upload(p + "ffn_post_conv.weight");
        b.ffnnorm = upload(p + "ffn_norm.weight");
        b.router = upload(p + "ffn_gate_inp.weight");
        b.bias = upload(p + "exp_probs_b.bias");
        b.ffnresq = upload(p + "ffn_res_query.weight");
        if (b.swa) {
            b.attn_norm = upload(p + "attn_norm.weight");
        } else {
            b.qn = upload(p + "attn_q_inp_norm.weight");
            b.kn = upload(p + "attn_k_inp_norm.weight");
            b.vn = upload(p + "attn_v_inp_norm.weight");
            b.kconvp = upload(p + "attn_k_conv_proj.weight");
            b.vconvp = upload(p + "attn_v_conv_proj.weight");
        }
        if (i > 0) b.resq = upload(p + "attn_res_query.weight");
        if (i >= CORE0 && i < CORE1) {
            b.has_ctrl = true;
            static const char* names[4] = {"attn_", "k_", "v_", "mlp_"};
            for (int c = 0; c < 4; ++c) {
                const std::string pre = p + "loop_" + names[c];
                b.ctrl_down[c] = upload(pre + "down.weight");
                b.ctrl_gain[c] = upload(pre + "gain.weight");
                b.ctrl_forget[c] = upload(pre + "forget.weight");
            }
        }
        bool ok = false;
        b.gu_scale = upload_opt(p + "ffn_gate_up_exps.scale", &ok);
        b.has_gu_scale = ok;
        b.dn_scale = upload_opt(p + "ffn_down_exps.scale", &ok);
        b.has_dn_scale = ok;
    }
    emb = upload("token_embd.weight");
    head = upload("output.weight");
    tok_norm = upload("token_embd_norm.weight");
    out_res_q = upload("output_res_query.weight");
    out_norm = upload("output_norm.weight");
    res_q = upload("loop_res_query.weight");
    res_kv = upload("loop_kv_res_query.weight");
    // The uploads are asynchronous on the engine's stream and read the GGUF's mapped bytes directly; the weights have
    // to be resident before any forward launches against them, and a dump of a weight must not follow a stale read.
    CK(cudaStreamSynchronize(stream));
}

void GpuModel::Impl::init_slots() {
    slots.resize((size_t) NLOG);
    for (int il = 0; il < NLOG; ++il) {
        Slot& s = slots[(size_t) il];
        const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
        s.swa = !(phys == 5 || phys == 11 || phys == 17 || phys == 23);
        // A full-attention slot is allocated here too, at the same `kFullCap` floor `ensure_cap` used to reach lazily.
        // Allocating on first touch left the first token of slots 11/17/47 racing a legacy-default-stream memset
        // against the cache's first `kv_store` on the engine's non-blocking stream.  With the floor in place the
        // allocation and its zeroing happen once, in `encode`, ordered on that stream before any kernel can read it.
        s.cap = s.swa ? WINDOW : kFullCap;
        CK(cudaMalloc(&s.ck, (size_t) s.cap * KVROW * sizeof(float)));
        CK(cudaMalloc(&s.cv, (size_t) s.cap * KVROW * sizeof(float)));
        state_bytes += 2 * (size_t) s.cap * KVROW * sizeof(float);
        const size_t hkv = (size_t) (NCONV - 1) * KVROW * sizeof(float);
        const size_t hne = (size_t) (NCONV - 1) * NE * sizeof(float);
        CK(cudaMalloc(&s.hk, hkv));
        CK(cudaMalloc(&s.hv, hkv));
        CK(cudaMalloc(&s.hp, hne));
        CK(cudaMalloc(&s.hm, hne));
        CK(cudaMalloc(&s.filled_k, sizeof(int)));
        CK(cudaMalloc(&s.filled_v, sizeof(int)));
        CK(cudaMalloc(&s.filled_p, sizeof(int)));
        CK(cudaMalloc(&s.filled_m, sizeof(int)));
        state_bytes += 2 * hkv + 2 * hne;
    }
    CK(cudaMalloc(&bank_ptrs, sizeof(float*) * kMaxBank));
    reset_state();
}

void GpuModel::Impl::reset_state() {
    // **Ordered on the engine's stream, and sized by `cap`.**  Two defects lived here:
    //  - the zeroing used the synchronous `cudaMemset`, which orders only against the legacy default stream and so
    //    never against this model's `cudaStreamNonBlocking` one: a `reset()` could zero a cache that a queued
    //    `kv_store` was still writing, or be overwritten by it, and the answer depended on the interleaving;
    //  - it zeroed `WINDOW * KVROW` floats on every slot, including the append-only ones whose allocation is only
    //    `s.cap` positions.  For a 256-position full-attention cache that is a 3 MiB write past the end of the
    //    allocation, straight into whatever `cudaMalloc` placed next to it.
    CK(cudaStreamSynchronize(stream));
    pos = 0;
    msg_on = false;
    for (auto& s : slots) {
        if (s.ck && s.cap > 0) {
            const size_t ck_bytes = (size_t) s.cap * KVROW * sizeof(float);
            CK(cudaMemsetAsync(s.ck, 0, ck_bytes, stream));
            CK(cudaMemsetAsync(s.cv, 0, ck_bytes, stream));
        }
        for (float* h : {s.hk, s.hv})
            CK(cudaMemsetAsync(h, 0, (size_t) (NCONV - 1) * KVROW * sizeof(float), stream));
        for (float* h : {s.hp, s.hm})
            CK(cudaMemsetAsync(h, 0, (size_t) (NCONV - 1) * NE * sizeof(float), stream));
        for (int* f : {s.filled_k, s.filled_v, s.filled_p, s.filled_m})
            CK(cudaMemsetAsync(f, 0, sizeof(int), stream));
    }
    // the caller expects a cleared state to be in place when this returns, exactly as the synchronous form did
    CK(cudaStreamSynchronize(stream));
}

void GpuModel::Impl::ensure_work(int ncols) {
    // The work set is laid out for exactly one column count: `work`'s pointers are column-strided, so a set built for
    // 8 columns and then used with c == 1 would leave every slice 8x too far apart.  Rebuild whenever the count
    // changes, not only when it grows.
    if (work_cols == ncols) return;
    const size_t n = (size_t) work_floats(ncols);
    float* base = d_work.f(n);
    // zeroed: every buffer the forward reads before writing it (the depth-bank entries' padding, a slot's first
    // conv history, the head's staging) must be a defined value, or two runs of the same input can differ.
    // Asynchronous and on the engine's stream: the synchronous form orders only against the legacy default stream.
    CK(cudaMemsetAsync(base, 0, n * sizeof(float), stream));
    work = split_work(base, ncols);
    work_cols = ncols;
}

void GpuModel::Impl::ensure_bank(int ncols) {
    if ((int) bank_cols >= ncols) return;
    const size_t per = (size_t) ncols * NE;
    float* base = d_bank.f(per * (size_t) kMaxBank);
    CK(cudaMemsetAsync(base, 0, per * (size_t) kMaxBank * sizeof(float), stream));
    bank_cols = (size_t) ncols;
    for (int i = 0; i < kMaxBank; ++i) bank_buf[i] = base + per * (size_t) i;
    CK(cudaMemcpyAsync(bank_ptrs, bank_buf, sizeof(float*) * kMaxBank, cudaMemcpyHostToDevice, stream));
    // `bank_buf` is the host array the copy reads; it must not be reused while the copy is in flight
    CK(cudaStreamSynchronize(stream));
}

void GpuModel::Impl::ensure_cap(Slot& s, int need) {
    if (s.swa || need < s.cap) return;
    // `kv_store` refuses a position at or past `cap`, so a chunk that reaches past the current capacity has to make
    // room before it runs.  `init_slots` already holds `kFullCap`, so this doubles from there for the long prompts.
    int want = s.cap > 0 ? s.cap : kFullCap;
    while (want <= need) want *= 2;
    {
        float* ck = nullptr;
        float* cv = nullptr;
        CK(cudaMalloc(&ck, (size_t) want * KVROW * sizeof(float)));
        CK(cudaMalloc(&cv, (size_t) want * KVROW * sizeof(float)));
        // the zeroing, the copy of the live positions and the first `kv_store` all have to happen in this order on the
        // stream that reads the cache, which the synchronous forms do not give
        CK(cudaMemsetAsync(ck, 0, (size_t) want * KVROW * sizeof(float), stream));
        CK(cudaMemsetAsync(cv, 0, (size_t) want * KVROW * sizeof(float), stream));
        if (s.ck) {
            CK(cudaMemcpyAsync(ck, s.ck, (size_t) s.cap * KVROW * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CK(cudaMemcpyAsync(cv, s.cv, (size_t) s.cap * KVROW * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            // the old cache may be read by a queued attention launch: free only after the stream is idle, so the
            // recycled address cannot be handed to the new cache while a kernel still reads the old one
            CK(cudaStreamSynchronize(stream));
            cudaFree(s.ck);
            cudaFree(s.cv);
        }
        s.ck = ck;
        s.cv = cv;
        state_bytes += (size_t) (want - s.cap) * KVROW * 2 * sizeof(float);
        s.cap = want;
    }
}

void GpuModel::Impl::stage_experts(int phys) {
    if (staged_layer == phys) return;
    unstage_experts();
    const std::string p = "blk." + std::to_string(phys) + ".";
    size_t sh_gu = 0, sh_dn = 0;
    const strata::TensorInfo* tgu = gm->find(p + "ffn_gate_up_exps.weight", &sh_gu);
    const strata::TensorInfo* tdn = gm->find(p + "ffn_down_exps.weight", &sh_dn);
    if (!tgu || !tdn) {
        std::fprintf(stderr, "ink2gpu: layer %d has no expert tensors\n", phys);
        std::exit(1);
    }
    // the weight tensors' own bytes are the whole tensor (all experts); the row geometry is what the kernels index
    const size_t gu_row = row_bytes((int) tgu->type, (int) tgu->shape[0]);
    const size_t dn_row = row_bytes((int) tdn->type, (int) tdn->shape[0]);
    const size_t gu_rows = (size_t) (tgu->elements() / (uint64_t) tgu->shape[0]);
    const size_t dn_rows = (size_t) (tdn->elements() / (uint64_t) tdn->shape[0]);
    const size_t gu_total = gu_rows * gu_row;
    const size_t dn_total = dn_rows * dn_row;
    std::fprintf(stderr, "ink2gpu: layer %d experts: gu %zu bytes (%zu rows x %zu), dn %zu bytes\n", phys, gu_total,
                 gu_rows, gu_row, dn_total);
    if (gu_total == 0 || dn_total == 0) {
        std::fprintf(stderr, "ink2gpu: layer %d's expert geometry is unusable\n", phys);
        std::exit(1);
    }
    st_gu = W{};
    st_dn = W{};
    st_gu.type = (int) tgu->type;
    st_gu.n_in = (int) tgu->shape[0];
    st_gu.n_out = (int) tgu->shape[1];
    st_gu.bytes = gu_total;
    st_dn.type = (int) tdn->type;
    st_dn.n_in = (int) tdn->shape[0];
    st_dn.n_out = (int) tdn->shape[1];
    st_dn.bytes = dn_total;
    CK(cudaMalloc(&st_gu.p, gu_total));
    CK(cudaMalloc(&st_dn.p, dn_total));
    const cudaError_t pre = cudaGetLastError();
    if (pre != cudaSuccess) {
        std::fprintf(stderr, "ink2gpu: a CUDA call before the layer %d expert upload failed: %s\n", phys,
                     cudaGetErrorString(pre));
        std::exit(1);
    }
    CK(cudaMemcpyAsync(st_gu.p, gm->shard(sh_gu).tensor_data(*tgu), gu_total, cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(st_dn.p, gm->shard(sh_dn).tensor_data(*tdn), dn_total, cudaMemcpyHostToDevice, stream));
    // the staging copies read the GGUF's mapped bytes straight from the host; the MoE kernels that consume them are on
    // the engine's stream, so the copies have to be ordered there and finished before this function returns
    CK(cudaStreamSynchronize(stream));
    expert_window_bytes = std::max(expert_window_bytes, gu_total + dn_total);
    staged_layer = phys;
}

void GpuModel::Impl::unstage_experts() {
    // The previous layer's MoE launches read these buffers and may still be queued when the next layer stages its own.
    // `cudaFree` is only implicitly synchronous for allocations on the same device, and a recycled address can then be
    // handed to the new staging copy while an old kernel is still reading it - which is a wrong answer, not a crash.
    // Waiting on the engine's stream first is what makes the window sound.
    if (st_gu.p || st_dn.p) {
        CK(cudaStreamSynchronize(stream));
        if (st_gu.p) cudaFree(st_gu.p);
        if (st_dn.p) cudaFree(st_dn.p);
    }
    st_gu.p = st_dn.p = nullptr;
    staged_layer = -1;
}

// ---------------------------------------------------------------------------------------------------------------
// The expert bytes: one expert's gate/up rows and down rows, uploaded from the file for the experts a token routes.
//
// A whole layer's pair is 0.32-0.61 GiB, and staging it every layer would push ~5 GiB a token over PCIe for weights
// that are 1/16 used (top-8 of 128).  So the upload is per (layer, expert, matrix): the kernel reads a contiguous
// [n_out][row_bytes] slice, and the slot it lands in is indexed by the expert's position in the plan below, not by its
// id.  Two slots (gate/up and down) are reused for every expert of every layer, which also keeps the VRAM window at a
// single expert's size.
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// the routed experts of one layer, as the source sees them
struct ExpertSlice {
    const uint8_t* gu = nullptr;   ///< the layer's gate/up tensor base (expert 0)
    const uint8_t* dn = nullptr;
    size_t gu_expert_bytes = 0;
    size_t dn_expert_bytes = 0;
    int gu_type = 0, dn_type = 0;
    int gu_out = 0, dn_out = 0;
};

}  // namespace

void GpuModel::Impl::control_into(float* dst, const float* cur, const float* msg, const Block& b, int j, int ncols) {
    rmsplain(cur, work.cat, NE, ncols, stream);
    rmsplain(msg, work.cat + (size_t) NE * ncols, NE, ncols, stream);
    gemv_f32(b.ctrl_down[j].type, b.ctrl_down[j].p, work.cat, work.g64, 2 * NE, 64, ncols, stream);
    gemv_f32(b.ctrl_gain[j].type, b.ctrl_gain[j].p, work.g64, work.gain, 64, NE, ncols, stream);
    gemv_f32(b.ctrl_forget[j].type, b.ctrl_forget[j].p, work.g64, work.forget, 64, NE, ncols, stream);
    control_apply(dst, cur, msg, work.gain, work.forget, NE * ncols, stream);
}

// ---------------------------------------------------------------------------------------------------------------
// One application (the host's `run_layer`, over `ncols` columns at positions base..base+ncols-1)
// ---------------------------------------------------------------------------------------------------------------

void GpuModel::Impl::apply(int il, int ip, int ncols, int base) {
    const int phys = il < NPHYS ? il : CORE0 + (il - NPHYS) % (CORE1 - CORE0);
    const Block& b = blocks[(size_t) phys];
    Slot& slot = slots[(size_t) il];
    Work& w = work;
    const int c = ncols;
    // the pre-conv K/V projections, kept for the conv history (the host's Pk / Pv)
    float* xk = w.xk;
    float* xv = w.xv;

    CK(cudaMemcpyAsync(w.inp_sa, w.cur, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
    for (int j = 0; j < 3; ++j)
        CK(cudaMemcpyAsync(w.inputs + (size_t) j * NE * c, w.cur, sizeof(float) * (size_t) NE * c,
                           cudaMemcpyDeviceToDevice, stream));

    if (ip > 0) {
        const int nq = b.swa ? 1 : 3;
        const int nb = bank_n;
        // the bank's state pointers have to reach the device: bank_ptrs holds [buffer0..buffer{mb-1}]
        for (int k = 0; k < nq; ++k)
            mix_states((const float* const*) bank_ptrs, nb, w.cur, b.resq.f() + (size_t) k * NE,
                       w.inputs + (size_t) k * NE * c, 1, NE, c, stream);
        if (b.swa) {
            // one query on a local block: all three streams take it
            for (int j = 1; j < 3; ++j)
                CK(cudaMemcpyAsync(w.inputs + (size_t) j * NE * c, w.inputs, sizeof(float) * (size_t) NE * c,
                                   cudaMemcpyDeviceToDevice, stream));
        }
    }

    // the host dumps `mix_attn` BEFORE the cross-pass control is applied (it is the pre-control input, so a bank or a
    // message defect stays separable); dumping it afterwards compares the control's output against the mix's input
    if (ink2::dump_enabled() && ink2::dump_wants(il)) dump_tensor_col("mix_attn", il, w.inputs, 3 * NE, c, base - g_dump_base, stream);

    if (msg_on) {
        for (int j = 0; j < 3; ++j)
            control_into(w.inputs + (size_t) j * NE * c, w.inputs + (size_t) j * NE * c, w.msg + (size_t) j * NE * c, b,
                         j, c);
        if (ink2::dump_enabled() && ink2::dump_wants(il)) {
            dump_tensor_col("messages", il, w.msg, 4 * NE, c, base - g_dump_base, stream);
            dump_tensor_col("ctrl_attn", il, w.inputs, 3 * NE, c, base - g_dump_base, stream);   // the control's output
        }
    }

    // the normed attention inputs
    if (b.swa) {
        if (msg_on) {
            for (int j = 0; j < 3; ++j)
                rmsnorm(w.inputs + (size_t) j * NE * c, b.attn_norm.f(), w.xi + (size_t) j * NE * c, NE, c, stream);
        } else {
            rmsnorm(w.inputs, b.attn_norm.f(), w.xi, NE, c, stream);
            for (int j = 1; j < 3; ++j)
                CK(cudaMemcpyAsync(w.xi + (size_t) j * NE * c, w.xi, sizeof(float) * (size_t) NE * c,
                                   cudaMemcpyDeviceToDevice, stream));
        }
    } else {
        rmsnorm(w.inputs, b.qn.f(), w.xi, NE, c, stream);
        rmsnorm(w.inputs + (size_t) NE * c, b.kn.f(), w.xi + (size_t) NE * c, NE, c, stream);
        rmsnorm(w.inputs + (size_t) 2 * NE * c, b.vn.f(), w.xi + (size_t) 2 * NE * c, NE, c, stream);
    }

    // Q with its per-head scale and the L2 clip
    gemv_f32(b.q.type, b.q.p, w.xi, w.proj, NE, 3072, c, stream);
    l2clip(w.proj, 3072, c, HD, b.qclip.f(), QKCLIP, stream);

    // K / V projections -> the short conv; the conv history holds the columns before this chunk.  The projections go
    // to proj2 (K) and tmp (V) and the conv results to v (K) and r (V), so a conv never reads a buffer it writes.
    // K / V projections -> the short conv.  `xk` / `xv` hold the PRE-conv projections, which are what the conv history
    // must keep (the host pushes `Pk` / `Pv`); `w.k` / `w.v` hold the post-conv K/V, which is what the cache stores.
    gemv_f32(b.k.type, b.k.p, w.xi + (size_t) NE * c, xk, NE, KVROW, c, stream);
    gemv_f32(b.v.type, b.v.p, w.xi + (size_t) 2 * NE * c, xv, NE, KVROW, c, stream);
    int filled_k = 0, filled_v = 0;
    read_back(&filled_k, slot.filled_k, sizeof(int), stream);
    read_back(&filled_v, slot.filled_v, sizeof(int), stream);
    if (b.swa) {
        conv_static_n(xk, b.kconv.f(), slot.hk, filled_k, KVROW, c, w.k, stream);
        conv_static_n(xv, b.vconv.f(), slot.hv, filled_v, KVROW, c, w.v, stream);
    } else {
        gemv_f32(b.kconvp.type, b.kconvp.p, w.xi + (size_t) NE * c, w.dyn, NE, NCONV * NKVH, c, stream);
        conv_dynamic_n(xk, b.kconv.f(), w.dyn, slot.hk, filled_k, KVROW, c, w.k, stream);
        gemv_f32(b.vconvp.type, b.vconvp.p, w.xi + (size_t) 2 * NE * c, w.dyn, NE, NCONV * NKVH, c, stream);
        conv_dynamic_n(xv, b.vconv.f(), w.dyn, slot.hv, filled_v, KVROW, c, w.v, stream);
    }
    // K is clipped per HD group; V is normalized per KV head
    l2clip(w.k, KVROW, c, HD, nullptr, QKCLIP, stream);
    vnorm(w.v, c, stream);

    // R with its per-group scale and clip
    gemv_f32(b.rel.type, b.rel.p, w.xi, w.proj2, NE, NHEADS * RELLEN, c, stream);
    l2clip(w.proj2, NHEADS * RELLEN, c, RELLEN, b.relclip.f(), RELCLIP, stream);

    // the virtual zero logit's projection
    gemv_f32(b.sink.type, b.sink.p, w.xi, w.sink, NE, NHEADS, c, stream);

    // this chunk's K/V into the slot's cache before attention reads it
    ensure_cap(slot, base + c - 1);
    kv_store(slot.ck, slot.cv, w.k, w.v, base, c, b.swa ? 1 : 0, slot.cap, stream);
    if (b.swa) attention_n(w.proj, slot.ck, slot.cv, w.proj2, w.sink, b.relbias.f(), base, c, 1, w.attn, stream);
    else attention_n(w.proj, slot.ck, slot.cv, w.proj2, w.sink, b.relbias.f(), base, c, 0, w.attn, stream);

    if (ink2::dump_enabled() && ink2::dump_wants(il)) {
        dump_tensor_col("ck0", il, slot.ck, KVROW, 1, base - g_dump_base, stream);
        dump_tensor_col("cv0", il, slot.cv, KVROW, 1, base - g_dump_base, stream);
    }

    // the attention gate, the output projection and the post conv
    gemv_f32(b.gate.type, b.gate.p, w.xi, w.gate, NE, NHEADS * HD, c, stream);
    sigmoid_mul(w.attn, w.gate, NHEADS * HD * c, stream);
    gemv_f32(b.out.type, b.out.p, w.attn, w.wo, NHEADS * HD, NE, c, stream);
    if (ink2::dump_enabled() && ink2::dump_wants(il)) dump_tensor_col("wo", il, w.wo, NE, c, base - g_dump_base, stream);
    int filled_p = 0;
    read_back(&filled_p, slot.filled_p, sizeof(int), stream);
    conv_static_n(w.wo, b.postconv.f(), slot.hp, filled_p, NE, c, w.post, stream);
    // the host dumps `attn_post` here, BEFORE the block-start residual add (`post += inpSA`); dumping it after that
    // add is off by the whole block input, which reads as a ~4x blow-up on a full-attention block
    if (ink2::dump_enabled() && ink2::dump_wants(il)) dump_tensor_col("attn_post", il, w.post, NE, c, base - g_dump_base, stream);

    // the depth bank records every block-start stream (ip % 6 == 0); the others add the block's input back
    if (ip % 6 == 0) {
        if (bank_n >= kMaxBank) {
            std::fprintf(stderr, "ink2gpu: the depth bank overflowed (%d entries) at slot %d\n", bank_n, il);
            std::exit(1);
        }
        CK(cudaMemcpyAsync(bank_buf[bank_n], w.inp_sa, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice,
                           stream));
        ++bank_n;
    } else {
        add_inplace(w.post, w.inp_sa, NE * c, stream);   // post = attn_post + the block's input
    }
    CK(cudaMemcpyAsync(w.ffn_inp, w.post, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));

    // the FFN side: the second depth mix, the control, the norm
    mix_states((const float* const*) bank_ptrs, bank_n, w.ffn_inp, b.ffnresq.f(), w.cur2, 1, NE, c, stream);
    if (msg_on) {
        CK(cudaMemcpyAsync(w.msg_in, w.msg + (size_t) 3 * NE * c, sizeof(float) * (size_t) NE * c,
                           cudaMemcpyDeviceToDevice, stream));
        control_into(w.tmp, w.cur2, w.msg_in, b, 3, c);
        rmsnorm(w.tmp, b.ffnnorm.f(), w.cur2, NE, c, stream);
    } else {
        // NOT in place: the reduction reads the column while other threads would already be writing it
        rmsnorm(w.cur2, b.ffnnorm.f(), w.tmp, NE, c, stream);
        CK(cudaMemcpyAsync(w.cur2, w.tmp, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
    }

    // the router and the eight experts, column by column (each column has its own routing)
    gemv_f32(b.router.type, b.router.p, w.cur2, w.router, NE, NEXP, c, stream);
    router_topk(w.router, b.bias.f(), w.ids, w.weights, c, NEXP, TOPK, stream);

    stage_experts(phys);
    int32_t ids_host[TOPK * kCols];
    float weights_host[TOPK * kCols];
    read_back(ids_host, w.ids, sizeof(int32_t) * (size_t) TOPK * c, stream);
    read_back(weights_host, w.weights, sizeof(float) * (size_t) TOPK * c, stream);
    const float* gu_scale = b.has_gu_scale ? b.gu_scale.f() : nullptr;
    const float* dn_scale = b.has_dn_scale ? b.dn_scale.f() : nullptr;
    for (int t = 0; t < c; ++t) {
        n_jobs = TOPK;
        for (int r = 0; r < TOPK; ++r) {
            jobs_host[r].expert = ids_host[r * c + t];
            jobs_host[r].dst = r;
            jobs_host[r].weight = weights_host[r * c + t];
        }
        CK(cudaMemcpyAsync(d_jobs.p, jobs_host, sizeof(jobs_host), cudaMemcpyHostToDevice, stream));
        moe_experts_f32(st_gu.type, st_dn.type, st_gu.p, st_dn.p, gu_scale, dn_scale, (const ExpertJob*) d_jobs.p,
                        TOPK, w.cur2 + (size_t) t * NE, w.parts, stream);
        moe_combine(w.parts, w.weights + (size_t) t, w.moe + (size_t) t * NE, NE, c, TOPK, stream);
    }

    // the MoE post conv and the residual: res = ffn_inp + ffn_out
    int filled_m = 0;
    read_back(&filled_m, slot.filled_m, sizeof(int), stream);
    conv_static_n(w.moe, b.ffnpostconv.f(), slot.hm, filled_m, NE, c, w.ffn_out, stream);
    CK(cudaMemcpyAsync(w.res, w.ffn_inp, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
    add_inplace(w.res, w.ffn_out, NE * c, stream);

    // Push the four histories AFTER the layer has consumed them, from the buffers that still hold the layer's
    // pre-conv inputs: K's from `xk` (the K projection), V's from `xv` (the V projection), the attention output from
    // `wo`, the MoE output from `moe`.  `proj2` was reused by the R projection, so it cannot be the K history's
    // source - that was the defect that made a sequence wrong from its second token.
    const int keep_from = std::max(0, c - (NCONV - 1));
    for (int t = keep_from; t < c; ++t) {
        hist_push(slot.hk, slot.filled_k, xk + (size_t) t * KVROW, KVROW, stream);
        hist_push(slot.hv, slot.filled_v, xv + (size_t) t * KVROW, KVROW, stream);
        hist_push(slot.hp, slot.filled_p, w.wo + (size_t) t * NE, NE, stream);
        hist_push(slot.hm, slot.filled_m, w.moe + (size_t) t * NE, NE, stream);
    }

    // MR-7a gate 3: the same intermediate tensors the host forward dumps, so the device path can be compared with
    // the NumPy reference application by application
    if (ink2::dump_enabled()) {
        dump_tensor_col("l_in", il, w.inp_sa, NE, c, base - g_dump_base, stream);
        dump_tensor_col("l_out", il, w.res, NE, c, base - g_dump_base, stream);
        if (ink2::dump_wants(il)) {
            dump_tensor_col("Q", il, w.proj, 3072, c, base - g_dump_base, stream);
            dump_tensor_col("K", il, w.k, KVROW, c, base - g_dump_base, stream);
            dump_tensor_col("V", il, w.v, KVROW, c, base - g_dump_base, stream);
            dump_tensor_col("R", il, w.proj2, NHEADS * RELLEN, c, base - g_dump_base, stream);
            dump_tensor_col("attn", il, w.attn, NHEADS * HD, c, base - g_dump_base, stream);
            dump_tensor_col("router", il, w.router, NEXP, c, base - g_dump_base, stream);
            dump_tensor_i32_col("topk", il, w.ids, TOPK, c, base - g_dump_base, stream);
            dump_tensor_col("weights", il, w.weights, TOPK, c, base - g_dump_base, stream);
            dump_tensor_col("sink", il, w.sink, NHEADS, c, base - g_dump_base, stream);
            dump_tensor_col("gate", il, w.gate, NHEADS * HD, c, base - g_dump_base, stream);
            dump_tensor_col("moe", il, w.moe, NE, c, base - g_dump_base, stream);
            dump_tensor_col("ffn_inp", il, w.ffn_inp, NE, c, base - g_dump_base, stream);
            dump_tensor_col("ffn_out", il, w.ffn_out, NE, c, base - g_dump_base, stream);
        }
    }

    CK(cudaMemcpyAsync(w.cur, w.res, sizeof(float) * (size_t) NE * c, cudaMemcpyDeviceToDevice, stream));
}

// ---------------------------------------------------------------------------------------------------------------
// The output head for the last column
// ---------------------------------------------------------------------------------------------------------------
void GpuModel::Impl::head_row(int ncols, float* logits_host) {
    Work& w = work;
    // mix_states over the bank and the current stream, then the output norm
    mix_states((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), w.tmp, 1, NE, ncols, stream);
    rmsnorm(w.tmp, out_norm.f(), w.cur2, NE, ncols, stream);
    gemv_f32(head.type, head.p, w.cur2 + (size_t) (ncols - 1) * NE, w.logits, NE, N_VOCAB_UNPADDED, 1, stream);
    softcap(w.logits, N_VOCAB_UNPADDED, SOFTCAP, stream);
    read_back(logits_host, w.logits, sizeof(float) * (size_t) N_VOCAB_UNPADDED, stream);
}

/// copy `rows` rows of a weight tensor starting at `row0` into a contiguous buffer (the message query rows)
void copy_rows_device(float* dst, const W& src, int row0, int rows, cudaStream_t s) {
    const size_t bytes = sizeof(float) * (size_t) rows * (size_t) src.n_in;
    CK(cudaMemcpyAsync(dst, (const float*) src.p + (size_t) row0 * (size_t) src.n_in, bytes,
                       cudaMemcpyDeviceToDevice, s));
}

// ---------------------------------------------------------------------------------------------------------------
// The whole forward over one chunk: the prelude, NPASS loop passes, the post-loop blocks, the output mix and the head.
//
// It is the host's `forward_prompt` / `forward_one_token` order, and the device buffers that stand in for the host's
// `bank`, `prelude`, `prelude_bank`, `bank_prev` and `bank_out` are declared here so their lifetime is one chunk.
// ---------------------------------------------------------------------------------------------------------------
void GpuModel::Impl::forward(const std::vector<int>& ids, float* logits_host) {
    const int n = (int) ids.size();
    const int base = (int) pos;
    ensure_work(n);
    ensure_bank(n);
    Work& w = work;

    for (int t = 0; t < n; ++t)
        embed_row(emb.type, emb.p, emb.bytes / (size_t) emb.n_out, ids[(size_t) t], NE, w.cur + (size_t) t * NE, stream);
    if (ink2::dump_enabled()) {
        dump_tensor_plain("emb", w.cur, NE, n, base - g_dump_base, stream);
    }
    rmsnorm(w.cur, tok_norm.f(), w.tmp, NE, n, stream);
    CK(cudaMemcpyAsync(w.cur, w.tmp, sizeof(float) * (size_t) NE * n, cudaMemcpyDeviceToDevice, stream));
    if (ink2::dump_enabled()) dump_tensor_plain("tok_norm", w.cur, NE, n, base - g_dump_base, stream);

    // the prelude, and what every later pass resets to
    bank_n = 0;
    msg_on = false;
    for (int il = 0; il < CORE0; ++il) apply(il, il, n, base);
    const int prelude_bank = bank_n;

    // [prelude][prelude_bank entries][prev_bank entries][pass_out]; d_keep is a MEMBER because the copies into it
    // are asynchronous and outlive this function's scope, so a local buffer would be freed under them
    const int prev_max = std::max(1, kMaxBank - prelude_bank - 1);
    const size_t nke = (size_t) n * NE;
    const size_t keep_n = 1 + (size_t) prelude_bank + (size_t) prev_max + 1;
    float* keep = d_keep.f(keep_n * nke);
    float* prelude = keep;
    float* keep_bank = prelude + nke;
    float* prev_bank = keep_bank + (size_t) prelude_bank * nke;
    float* pass_out = prev_bank + (size_t) prev_max * nke;
    CK(cudaMemcpyAsync(prelude, w.cur, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
    CK(cudaMalloc(&bank_prev_ptrs, sizeof(float*) * (size_t) prev_max));
    for (int i = 0; i < prelude_bank; ++i)
        CK(cudaMemcpyAsync(keep_bank + (size_t) i * nke, bank_buf[i], sizeof(float) * nke, cudaMemcpyDeviceToDevice,
                           stream));

    int prev_n = 0;
    for (int pass = 0; pass < NPASS; ++pass) {
        if (pass > 0) {
            CK(cudaMemcpyAsync(w.cur, prelude, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
            for (int i = 0; i < prelude_bank; ++i)
                CK(cudaMemcpyAsync(bank_buf[i], keep_bank + (size_t) i * nke, sizeof(float) * nke,
                                   cudaMemcpyDeviceToDevice, stream));
            bank_n = prelude_bank;
        }
        for (int ip = CORE0; ip < CORE1; ++ip) {
            const int il = pass == 0 ? ip : NPHYS + (pass - 1) * (CORE1 - CORE0) + (ip - CORE0);
            if (pass > 0) {
                // messages = mix_states(bank_prev, bank_out, msg_query(ip), 4): the previous pass's streams after
                // the first core block, plus that pass's final stream, mixed through this layer's four query rows
                const int k = ip - CORE0;
                const int rows[4] = {2 * k, 2 * k, 2 * k + 1, 2 * k + 1};
                for (int j = 0; j < 4; ++j)
                    copy_rows_device(w.q4 + (size_t) j * NE, (j == 0 || j == 3) ? res_q : res_kv, rows[j], 1, stream);
                mix_states((const float* const*) bank_prev_ptrs, prev_n, pass_out, w.q4, w.msg, 4, NE, n, stream);
                msg_on = true;
            }
            apply(il, ip, n, base);
        }
        CK(cudaMemcpyAsync(pass_out, w.cur, sizeof(float) * nke, cudaMemcpyDeviceToDevice, stream));
        // The host takes `bank_prev = bank[prelude_bank.size() + 1 .. end]` at the top of the next pass, on the bank
        // this pass filled: with one prelude entry that is index 2 onward, i.e. the pushes from this pass's SECOND
        // block-start stream (ip 12) on.  Index 1 is this pass's ip 6 push, which the slice deliberately drops.
        prev_n = 0;
        for (int i = prelude_bank + 1; i < bank_n; ++i, ++prev_n)
            CK(cudaMemcpyAsync(prev_bank + (size_t) prev_n * nke, bank_buf[i], sizeof(float) * nke,
                               cudaMemcpyDeviceToDevice, stream));
        for (int i = 0; i < prev_n; ++i) prev_bank_cols[i] = prev_bank + (size_t) i * nke;
        // the pointer array must be on the device before any mix kernel reads it, and the host array must not be
        // reused under an in-flight copy: publish synchronously, right where the pass's messages start
        CK(cudaMemcpyAsync(bank_prev_ptrs, prev_bank_cols, sizeof(float*) * (size_t) std::max(prev_n, 1),
                           cudaMemcpyHostToDevice, stream));
        CK(cudaStreamSynchronize(stream));
    }
    msg_on = false;
    for (int il = CORE1; il < NPHYS; ++il) apply(il, il, n, base);
    if (ink2::dump_enabled()) {
        mix_states((const float* const*) bank_ptrs, bank_n, w.cur, out_res_q.f(), w.tmp, 1, NE, n, stream);
        dump_tensor_plain("out_mixed", w.tmp, NE, n, base - g_dump_base, stream);
    }
    head_row(n, logits_host);
    if (ink2::dump_enabled()) {
        std::vector<float> logits((size_t) N_VOCAB_UNPADDED);
        dump_tensor_plain("out_normed", w.cur2, NE, n, base - g_dump_base, stream);
        // the host (and the NumPy reference) write ONE row: the logits of the forward's last token, not one per column
        std::memcpy(logits.data(), logits_host, sizeof(float) * logits.size());
        static bool logits_written = false;
        (void) logits_written;
        ink2::dump_put("logits", N_VOCAB_UNPADDED, 1, logits.data());
    }
    pos += n;
}

// ---------------------------------------------------------------------------------------------------------------
// The public surface
// ---------------------------------------------------------------------------------------------------------------

GpuModel::GpuModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

GpuModel::~GpuModel() = default;

std::unique_ptr<GpuModel> GpuModel::open(const strata::GgufModel& gm, std::string& err) {
    auto impl = std::make_unique<Impl>();
    impl->gm = &gm;
    const cudaError_t e = cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        err = std::string("ink2gpu: the CUDA stream could not be created: ") + cudaGetErrorString(e);
        return nullptr;
    }
    g_stream = impl->stream;
    impl->d_work.stream = impl->stream;
    impl->d_bank.stream = impl->stream;
    impl->d_keep.stream = impl->stream;
    impl->load_dense();
    impl->init_slots();
    impl->ensure_work(kCols);
    impl->ensure_bank(kCols);
    CK(cudaMalloc(&impl->d_jobs.p, sizeof(JobHost) * TOPK));
    impl->d_jobs.n = sizeof(JobHost) * TOPK;
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("ink2gpu: CUDA setup failed: ") + cudaGetErrorString(sync);
        std::fprintf(stderr, "ink2gpu: %s\n", err.c_str());
        return nullptr;
    }
    return std::unique_ptr<GpuModel>(new GpuModel(std::move(impl)));
}

bool GpuModel::prefill(const std::vector<int>& ids, std::vector<float>& logits) {
    if (ids.empty()) return false;
    logits.resize((size_t) N_VOCAB_UNPADDED);
    // One token at a time.  A chunk of n columns is only sound if every layer's attention for the chunk sees the
    // chunk's whole K/V, which means a per-layer two-phase pass (fill the cache for the chunk, then attend); that is
    // MR-7b's optimization.  Sequential prefill is what makes the state start correct today.  The dump therefore
    // accumulates one column per token, and `dump_flush` writes each tensor once with all of the prompt's columns.
    const bool dump = ink2::dump_enabled();
    if (dump) {
        g_dump_base = (int) impl_->pos;
        ink2::dump_begin(impl_->pos, ids);
    }
    for (int id : ids) impl_->forward(std::vector<int>{id}, logits.data());
    CK(cudaStreamSynchronize(impl_->stream));
    if (dump) {
        ink2::dump_flush();
        ink2::dump_end();
    }
    return true;
}

bool GpuModel::step(int token, std::vector<float>& logits) {
    logits.resize((size_t) N_VOCAB_UNPADDED);
    impl_->forward(std::vector<int>{token}, logits.data());
    CK(cudaStreamSynchronize(impl_->stream));
    return true;
}

int64_t GpuModel::position() const { return impl_->pos; }

void GpuModel::reset() { impl_->reset_state(); }

void GpuModel::vram(size_t& dense, size_t& expert_window, size_t& state) const {
    dense = impl_->dense_bytes;
    expert_window = impl_->expert_window_bytes;
    state = impl_->state_bytes;
}

size_t GpuModel::expert_window_bytes() const { return impl_->expert_window_bytes; }

}  // namespace strata::ink2gpu
