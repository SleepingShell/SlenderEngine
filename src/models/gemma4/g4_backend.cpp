// src/models/gemma4/g4_backend.cpp - the runtime contract over the Gemma 4 26B-A4B engine (MM2b-3, G1a).
//
// A Session IS the state: the KV cache, the residual buffers and the derived-key scratch belong to it, so `reset()` is a
// position back to 0 and the weights stay.  The forward is one row at a time (g4ref's lane), so `step()` of a window
// walks its rows in order and `pick`/`logits` read the last row's logits - the same shapes the q36 backend offers.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/models/backends.hpp"
#include "strata/models/gemma4.hpp"
#include "strata/runtime/backend.hpp"
#include "strata/runtime/cli.hpp"
#include "strata/runtime/driver.hpp"

#include "g4_api.hpp"
#include "g4_common.hpp"
#include "g4_kv.hpp"

namespace strata::models {
namespace {

using strata::models::gemma4::G4Engine;
using strata::models::gemma4::G4Opts;
using strata::models::gemma4::KvType;

/// The option names this backend reads.  `--ctx` and `--kv` are the run's own; `--attn` names which attention lane the
/// engine uses (exact is the reference's kernel), and the placement flags are the reference's too.
struct Cli {
    std::string model;
    int ctx = 4096;
    std::string kv = "f32";
    std::string attn = "exact";
    int gpu_exp_layers = -1;
    double host_cap = 7.5;
    int reserve_mib = 1024;
    bool kv_derive = true;
};

std::string arg(int argc, char** argv, const char* name) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return {};
}

Cli parse(int argc, char** argv) {
    Cli c;
    c.model = strata::runtime::model_path(argc, argv);
    const std::string ctx = arg(argc, argv, "--ctx");
    if (!ctx.empty()) c.ctx = std::atoi(ctx.c_str());
    const std::string kv = arg(argc, argv, "--kv");
    if (!kv.empty()) c.kv = kv;
    const std::string attn = arg(argc, argv, "--attn");
    if (!attn.empty()) c.attn = attn;
    const std::string gel = arg(argc, argv, "--gpu-exp-layers");
    if (!gel.empty()) c.gpu_exp_layers = std::atoi(gel.c_str());
    const std::string hc = arg(argc, argv, "--host-cap");
    if (!hc.empty()) c.host_cap = std::atof(hc.c_str());
    const std::string rm = arg(argc, argv, "--reserve-mib");
    if (!rm.empty()) c.reserve_mib = std::atoi(rm.c_str());
    c.kv_derive = arg(argc, argv, "--kv-keys").empty();
    return c;
}

class G4Session final : public strata::runtime::Session {
public:
    explicit G4Session(G4Engine* e) : e_(e) {}

    int slot() const override { return 0; }
    int64_t position() const override { return strata::models::gemma4::g4_position(e_); }
    std::vector<int32_t>& held() override { return held_; }
    int64_t capacity() const override { return ctx_; }
    void set_ctx(int64_t c) { ctx_ = c; }

    bool prefill(const int32_t* ids, int64_t n, strata::runtime::ChunkSink& sink) override {
        for (int64_t i = 0; i < n; ++i) {
            if (position() >= ctx_) return false;
            strata::models::gemma4::g4_step(e_, (int) ids[i]);
            held_.push_back(ids[i]);
        }
        // the first pick after a read is the logits of its last token, exactly as a step's would be: the plain modes
        // (and the serve loop) pick before the first step, so a stale value here would be the whole answer's first token
        V_ = strata::models::gemma4::g4_vocab(e_);
        last_ = strata::models::gemma4::g4_argmax(e_);
        return sink.on_chunk(n);
    }
    bool step(const strata::runtime::Row* rows, int n_rows) override {
        for (int r = 0; r < n_rows; ++r) {
            for (int k = 0; k < rows[r].n; ++k) {
                if (position() >= ctx_) return false;
                strata::models::gemma4::g4_step(e_, (int) rows[r].tok[k]);
                held_.push_back(rows[r].tok[k]);
            }
        }
        V_ = strata::models::gemma4::g4_vocab(e_);
        last_ = strata::models::gemma4::g4_argmax(e_);
        return true;
    }
    int32_t pick(int) const override { return last_; }
    bool logits(int, float* dst, int64_t n) const override {
        return strata::models::gemma4::g4_copy_logits(e_, dst, n);
    }
    void reset() override {
        strata::models::gemma4::g4_reset(e_);
        held_.clear();
        last_ = 0;
    }

private:
    G4Engine* e_ = nullptr;
    int64_t ctx_ = 4096;
    int V_ = 0, last_ = 0;
    std::vector<int32_t> held_;
};

class G4Backend final : public strata::runtime::ModelBackend {
public:
    G4Backend(G4Engine* e, int64_t ctx) : e_(e), ctx_(ctx), s_(e) { s_.set_ctx(ctx); }
    ~G4Backend() override { strata::models::gemma4::g4_close(e_); }

    const strata::runtime::BackendInfo& info() const override {
        static const strata::runtime::BackendInfo i{"gemma4", "Gemma 4 26B-A4B"};
        return i;
    }
    strata::runtime::BackendCaps caps() const override {
        strata::runtime::BackendCaps c;
        c.max_slots = 1;
        return c;
    }
    int64_t vocab() const override { return strata::models::gemma4::g4_vocab(e_); }
    int slots() const override { return 1; }
    strata::runtime::Session* session(int slot) override { return slot == 0 ? &s_ : nullptr; }
    void reset_all() override { s_.reset(); }
    void sync() override {}

private:
    G4Engine* e_ = nullptr;
    int64_t ctx_ = 4096;
    G4Session s_;
};

}  // namespace

std::unique_ptr<strata::runtime::ModelBackend> gemma4_open(const strata::runtime::OpenRequest& req, std::string& err) {
    const Cli c = parse(req.argc, req.argv);
    if (c.model.empty()) {
        err = "bad arguments";
        return nullptr;
    }
    G4Opts o;
    o.ctx = c.ctx;
    o.kv = strata::models::gemma4::kv_from_name(c.kv);
    o.attn = c.attn == "split" ? 1 : (c.attn == "mma" ? 2 : 0);
    o.kv_derive = c.kv_derive;
    o.gpu_exp_layers = c.gpu_exp_layers;
    o.host_cap_gib = c.host_cap;
    o.reserve_bytes = (size_t) c.reserve_mib << 20;
    G4Engine* e = strata::models::gemma4::g4_open(c.model, o, err);
    if (!e) return nullptr;
    return std::make_unique<G4Backend>(e, c.ctx);
}

}  // namespace strata::models
