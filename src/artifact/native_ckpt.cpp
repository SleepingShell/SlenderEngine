// src/artifact/native_ckpt.cpp - the native checkpoint: shards, metadata, and the engine's naming table over them.
//
// The naming rules are Inkling 2's (Thinking Machines' `Inkling2LoopForConditionalGeneration`, as Basalt's
// tools/convert/checkpoint_inkling2.py documents them), and they were verified tensor by tensor against the reference
// GGUF on 5060Ti-Linux-sm120 before this loader was written (mr0b-audit/p8/probe_map2.py: every mapped BF16/F32
// tensor against the GGUF's own bytes).  Three rules, and nothing else:
//
//   1. `model.llm.layers.N.<src>` -> `blk.N.<dst>`: the per-layer table below.  `Transpose` costs nothing (the engine's
//      ne0 is the checkpoint's last dimension, already contiguous); `Conv`/`ConvFlip` are the short convolutions.
//   2. a shared table: `model.llm.embed.weight` -> `token_embd.weight`, the head, the norms, the output query.
//   3. the block-residual queries are SHIFTED: `attn_res.attn_queries.i` feeds block i + 1 (block 0 has no attention
//      mix) and `attn_res.mlp_queries.i` feeds block i.  A [3, H] shape is a full-attention block's three-way mix and
//      is stored as [H, 3] (engine ne0 = H, rows = 3).
//
// A FULL attention block (0-based physical ids 5, 11, 17, 23) carries `static_w` + `weight_proj` instead of the
// windowed blocks' `[C, 1, K]` tap table, and has no `attn_norm`; a core block (6..17) carries the loop controllers.
// Those differences are the checkpoint's, not this file's: the table maps what each block has, and a name a block does
// not carry is simply absent (the loader's own `want()` check reports it).
#include "strata/artifact/native_ckpt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <system_error>

#include "strata/artifact/json.hpp"

namespace fs = std::filesystem;

namespace strata {
namespace {

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

constexpr int kInkNPhys = kNativeInkPhys;
constexpr int64_t kInkNEmb = 2304;
constexpr int64_t kInkNVocab = 200058;   // `unpadded_vocab_size`; the checkpoint's 201024 rows pad past it
constexpr int64_t kInkNFF = 1152;
constexpr int64_t kInkExperts = 128;

struct LayerRule {
    const char* src;
    const char* dst;
    Tx tx;
};

const LayerRule kLayer[] = {
    {"attn.wq_du.weight", "attn_q.weight", Tx::Transpose},
    {"attn.wk_dv.weight", "attn_k.weight", Tx::Transpose},
    {"attn.wv_dv.weight", "attn_v.weight", Tx::Transpose},
    {"attn.wr_du.weight", "attn_rel.weight", Tx::Transpose},
    {"attn.gate_attn.weight", "attn_gate.weight", Tx::Transpose},
    {"attn.attn_sink_proj.weight", "attn_sink_proj.weight", Tx::Transpose},
    {"attn.wo_ud.weight", "attn_output.weight", Tx::Transpose},
    {"attn.q_l2_clip.scale", "attn_q_clip.weight", Tx::Direct},
    {"attn.rel_l2_clip.scale", "attn_rel_clip.weight", Tx::Direct},
    {"attn.rel_logits_proj.proj", "attn_rel_bias.weight", Tx::Direct},
    {"attn.k_sconv.weight", "attn_k_conv.weight", Tx::Conv},
    {"attn.v_sconv.weight", "attn_v_conv.weight", Tx::Conv},
    {"attn.k_sconv.static_w", "attn_k_conv.weight", Tx::ConvFlip},
    {"attn.v_sconv.static_w", "attn_v_conv.weight", Tx::ConvFlip},
    {"attn.k_sconv.weight_proj", "attn_k_conv_proj.weight", Tx::Transpose},
    {"attn.v_sconv.weight_proj", "attn_v_conv_proj.weight", Tx::Transpose},
    {"attn_norm.weight", "attn_norm.weight", Tx::Direct},
    {"q_input_norm.weight", "attn_q_inp_norm.weight", Tx::Direct},
    {"k_input_norm.weight", "attn_k_inp_norm.weight", Tx::Direct},
    {"v_input_norm.weight", "attn_v_inp_norm.weight", Tx::Direct},
    {"attn_sconv.weight", "attn_post_conv.weight", Tx::Conv},
    {"mlp_sconv.weight", "ffn_post_conv.weight", Tx::Conv},
    {"mlp_norm.weight", "ffn_norm.weight", Tx::Direct},
    {"mlp.gate.weight", "ffn_gate_inp.weight", Tx::Transpose},
    {"mlp.gate.bias", "exp_probs_b.bias", Tx::Direct},
    {"controllers.attn.down_weight", "loop_attn_down.weight", Tx::Direct},
    {"controllers.attn.gain_weight", "loop_attn_gain.weight", Tx::Direct},
    {"controllers.attn.forget_weight", "loop_attn_forget.weight", Tx::Direct},
    {"controllers.k.down_weight", "loop_k_down.weight", Tx::Direct},
    {"controllers.k.gain_weight", "loop_k_gain.weight", Tx::Direct},
    {"controllers.k.forget_weight", "loop_k_forget.weight", Tx::Direct},
    {"controllers.v.down_weight", "loop_v_down.weight", Tx::Direct},
    {"controllers.v.gain_weight", "loop_v_gain.weight", Tx::Direct},
    {"controllers.v.forget_weight", "loop_v_forget.weight", Tx::Direct},
    {"controllers.mlp.down_weight", "loop_mlp_down.weight", Tx::Direct},
    {"controllers.mlp.gain_weight", "loop_mlp_gain.weight", Tx::Direct},
    {"controllers.mlp.forget_weight", "loop_mlp_forget.weight", Tx::Direct},
};

const LayerRule kGlobal[] = {
    {"model.llm.embed.weight", "token_embd.weight", Tx::Direct},
    {"model.llm.embed_norm.weight", "token_embd_norm.weight", Tx::Direct},
    {"model.llm.norm.weight", "output_norm.weight", Tx::Direct},
    {"model.llm.unembed.weight", "output.weight", Tx::Direct},
    {"model.llm.attn_res.output_query", "output_res_query.weight", Tx::Direct},
};

std::string layer_prefix(int phys) { return "model.llm.layers." + std::to_string(phys) + "."; }

/// The engine's name for a per-layer checkpoint suffix; "" when this table has no counterpart.
std::string layer_engine(int phys, const std::string& src, Tx* tx) {
    for (const LayerRule& r : kLayer)
        if (src == r.src) {
            *tx = r.tx;
            return "blk." + std::to_string(phys) + "." + r.dst;
        }
    return {};
}

}  // namespace

// --------------------------------------------------------------------------------------- construction
NativeCheckpoint::NativeCheckpoint(const std::string& path) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        dir_ = fs::path(path).lexically_normal().string();
    } else if (fs::is_regular_file(path, ec)) {
        dir_ = fs::path(path).parent_path().lexically_normal().string();
    } else {
        throw std::runtime_error("native checkpoint: " + path + " is neither a checkpoint directory nor a file");
    }
    while (dir_.size() > 1 && (dir_.back() == '/' || dir_.back() == '\\')) dir_.pop_back();
    load_shards(path);
    load_config();
}

NativeCheckpoint::~NativeCheckpoint() = default;

bool NativeCheckpoint::looks_native(const std::string& path) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) return true;
    if (!fs::is_regular_file(path, ec)) return false;
    const std::string ext = fs::path(path).extension().string();
    return ext == ".safetensors";
}

void NativeCheckpoint::load_shards(const std::string& path) {
    std::vector<std::string> files;
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
        files.push_back(fs::path(path).lexically_normal().string());
    } else {
        // the model's shards only: a sidecar (mtp.safetensors) is P7b's and is not loaded here
        for (const auto& e : fs::directory_iterator(dir_, ec)) {
            const std::string n = e.path().filename().string();
            if (e.path().extension() == ".safetensors" && n.rfind("model", 0) == 0) files.push_back(e.path().string());
        }
        std::sort(files.begin(), files.end());
    }
    if (files.empty()) throw std::runtime_error("native checkpoint: no model-*.safetensors in " + dir_);
    for (const std::string& f : files) shards_.push_back(std::make_unique<SafetensorsFile>(f));

    for (size_t s = 0; s < shards_.size(); ++s) {
        for (const auto& [ckname, t] : shards_[s]->tensors()) {
            std::string engine;
            Tx tx = Tx::Direct;
            if (ckname.rfind("model.llm.layers.", 0) == 0) {
                const size_t dot = ckname.find('.', 17);
                if (dot == std::string::npos) continue;
                const int phys = std::atoi(ckname.substr(17, dot - 17).c_str());
                if (phys < 0 || phys >= kInkNPhys) continue;
                engine = layer_engine(phys, ckname.substr(dot + 1), &tx);
            } else if (ckname.rfind("model.llm.attn_res.", 0) == 0) {
                const std::string rest = ckname.substr(19);
                int which = -1;
                int64_t idx = -1;
                if (rest.rfind("attn_queries.", 0) == 0) {
                    which = 0;
                    idx = std::atoll(rest.c_str() + 13);
                } else if (rest.rfind("mlp_queries.", 0) == 0) {
                    which = 1;
                    idx = std::atoll(rest.c_str() + 12);
                }
                const int64_t layer = which == 0 ? idx + 1 : idx;
                if (which >= 0 && layer >= 0 && layer < kInkNPhys)
                    engine = "blk." + std::to_string(layer) +
                             (which == 0 ? ".attn_res_query.weight" : ".ffn_res_query.weight");
            } else {
                for (const LayerRule& r : kGlobal)
                    if (ckname == r.src) {
                        engine = r.dst;
                        tx = r.tx;
                        break;
                    }
            }
            if (engine.empty()) continue;   // the vision tower, the padded rows' companions, the drafter: not read
            engine_of_ckpt_[ckname] = engine;
            if (by_engine_.count(engine))
                throw std::runtime_error("native checkpoint: two tensors map to " + engine);
            Slot sl;
            sl.shard = s;
            sl.t = &t;
            sl.tx = tx;
            sl.ne0 = t.shape.back();
            sl.rows = 1;
            for (size_t i = 0; i + 1 < t.shape.size(); ++i) sl.rows *= t.shape[i];
            by_engine_.emplace(engine, sl);
            engine_names_.push_back(engine);
        }
    }
}

void NativeCheckpoint::load_config() {
    const std::string cfg = dir_ + "/config.json";
    const std::string text = read_text(cfg);
    config_ = strata::json::parse(text.data(), text.size(), "config.json");
    if (!config_.is_obj()) throw std::runtime_error("config.json: not a JSON object");
    if (const strata::json::Value* q = config_.get("quantization_config")) {
        if (q->is_obj()) {
            if (const strata::json::Value* algo = q->get("quant_algo"))
                if (algo->is_str()) quant_algo_ = algo->string;
        }
    }
    std::error_code ec;
    const std::string hq = dir_ + "/hf_quant_config.json";
    if (fs::is_regular_file(hq, ec)) {
        const std::string t = read_text(hq);
        hf_quant_ = strata::json::parse(t.data(), t.size(), "hf_quant_config.json");
        has_hf_quant_ = true;
    }
    expert_kind_.assign((size_t) kInkNPhys, "none");
    if (has_hf_quant_) {
        const strata::json::Value* model = hf_quant_.get("model");
        const strata::json::Value* groups = model ? model->get("parameter_groups") : nullptr;
        if (groups && groups->is_arr()) {
            for (const auto& g : groups->array) {
                const strata::json::Value* scheme = g.get("compute_dtype");
                const strata::json::Value* tens = g.get("tensors");
                if (!scheme || !scheme->is_str() || !tens || !tens->is_arr()) continue;
                std::string k = scheme->string;
                if (k == "float32" || k == "bfloat16" || k == "float16") k = "dense";
                else if (k != "nvfp4" && k != "mxfp8") continue;
                for (const auto& t : tens->array) {
                    if (!t.is_str() || t.string.find(".mlp.experts.") == std::string::npos) continue;
                    const size_t at = t.string.find(".layers.");
                    if (at == std::string::npos) continue;
                    const int phys = std::atoi(t.string.c_str() + at + 8);
                    if (phys < 0 || phys >= kInkNPhys) continue;
                    // an nvfp4 / mxfp8 group wins over the dense one (a layer may appear in both, once per tensor)
                    if (k != "dense" || expert_kind_[(size_t) phys] == "none") expert_kind_[(size_t) phys] = k;
                }
            }
        }
    }
}

const strata::json::Value& NativeCheckpoint::text_config() const {
    if (const strata::json::Value* t = config_.get("text_config"))
        if (t->is_obj()) return *t;
    return config_;
}

// --------------------------------------------------------------------------------------- the engine's view
bool NativeCheckpoint::find(const std::string& name, CkTensor& out) const {
    const auto it = by_engine_.find(name);
    if (it == by_engine_.end()) return false;
    const Slot& sl = it->second;
    out.data = shards_[sl.shard]->data(*sl.t);
    out.dtype = sl.t->dtype;
    out.tx = sl.tx;
    out.ne0 = sl.ne0;
    out.rows = sl.rows;
    out.ndim = (int) sl.t->shape.size();
    return true;
}

std::string NativeCheckpoint::ckpt_name(const std::string& engine) const {
    for (const auto& [ck, en] : engine_of_ckpt_)
        if (en == engine) return ck;
    return std::string();
}

void NativeCheckpoint::check_geometry(std::string& err) const {
    const strata::json::Value& tc = text_config();
    auto num = [&](const char* k, int64_t& out) {
        const strata::json::Value* v = tc.get(k);
        return v && v->integer(out);
    };
    int64_t h = 0, layers = 0, heads = 0, kv = 0, hd = 0, nff = 0, nexp = 0, topk = 0, vocab = 0;
    if (!num("hidden_size", h) || !num("num_hidden_layers", layers) || !num("num_attention_heads", heads) ||
        !num("num_key_value_heads", kv) || !num("head_dim", hd) || !num("intermediate_size", nff) ||
        !num("n_routed_experts", nexp) || !num("num_experts_per_tok", topk) || !num("unpadded_vocab_size", vocab)) {
        err = "config.json: the text geometry keys the engine reads are missing";
        return;
    }
    if (h == kInkNEmb && layers == kInkNPhys && heads == 24 && kv == 8 && hd == 128 && nff == kInkNFF &&
        nexp == kInkExperts && topk == 8 && vocab == kInkNVocab)
        return;
    err = "config.json: a geometry this engine has no kernels for (hidden " + std::to_string(h) + ", layers " +
          std::to_string(layers) + ", experts " + std::to_string(nexp) + " top " + std::to_string(topk) + " of " +
          std::to_string(nff) + ", heads " + std::to_string(heads) + "/" + std::to_string(kv) + " x " +
          std::to_string(hd) + ", vocab " + std::to_string(vocab) + ")";
}

const std::string& NativeCheckpoint::expert_kind(int phys) const {
    static const std::string kNone = "none";
    if (phys < 0 || phys >= (int) expert_kind_.size()) return kNone;
    return expert_kind_[(size_t) phys];
}

bool NativeCheckpoint::expert_matrices(int phys, CkTensor& w13, CkTensor& w2, CkTensor& s13, CkTensor& s2,
                                       std::string& why) const {
    const std::string p = layer_prefix(phys) + "mlp.experts.";
    if (!find_ckpt(p + "w13_weight", w13) || !find_ckpt(p + "w2_weight", w2) ||
        !find_ckpt(p + "w13_weight_scale", s13) || !find_ckpt(p + "w2_weight_scale", s2)) {
        why = "layer " + std::to_string(phys) + ": the expert matrices are missing";
        return false;
    }
    if (w13.dtype != StDtype::U8 || w2.dtype != StDtype::U8 || s13.dtype != StDtype::F8_E4M3 ||
        s2.dtype != StDtype::F8_E4M3) {
        why = "layer " + std::to_string(phys) + ": the experts are " + st_dtype_name(w13.dtype) + " codes / " +
              st_dtype_name(s13.dtype) + " scales, not NVFP4's E2M1 pairs and UE4M3 blocks";
        return false;
    }
    // A U8 code tensor's contiguous dimension is HALF the values it holds (two nibbles a byte); a scale tensor's is one a
    // 16 values.  `rows` counts EVERY expert's rows (the [expert, out, in] outer dimensions), so w13 is
    // [128 * 2304, 1152] codes / [128 * 2304, 144] scales and w2 [128 * 2304, 576] / [128 * 2304, 72].
    if (w13.ndim != 3 || w2.ndim != 3 || s13.ndim != 3 || s2.ndim != 3 || w13.ne0 != kInkNEmb / 2 ||
        w2.ne0 != kInkNFF / 2 || s13.ne0 != kInkNEmb / 16 || s2.ne0 != kInkNFF / 16 ||
        w13.rows != kInkExperts * 2 * kInkNFF || w2.rows != kInkExperts * kInkNEmb) {
        why = "layer " + std::to_string(phys) + ": an expert matrix of the wrong shape (w13 row " + std::to_string(w13.ne0) +
              " codes / " + std::to_string(w13.rows) + " rows, w2 " + std::to_string(w2.ne0) + " / " +
              std::to_string(w2.rows) + ")";
        return false;
    }
    return true;
}

bool NativeCheckpoint::find_ckpt(const std::string& ckpt, CkTensor& out) const {
    const auto it = engine_of_ckpt_.find(ckpt);
    if (it != engine_of_ckpt_.end()) return find(it->second, out);
    // an expert matrix has no engine name: resolve it through the shards directly
    for (size_t s = 0; s < shards_.size(); ++s) {
        const StTensor* t = shards_[s]->find(ckpt);
        if (!t) continue;
        out.data = shards_[s]->data(*t);
        out.dtype = t->dtype;
        out.tx = Tx::Direct;
        out.ne0 = t->shape.back();
        out.rows = 1;
        for (size_t i = 0; i + 1 < t->shape.size(); ++i) out.rows *= t->shape[i];
        out.ndim = (int) t->shape.size();
        return true;
    }
    return false;
}

bool NativeCheckpoint::expert_scales(int phys, std::vector<float>& s_gu, std::vector<float>& s_dn,
                                     std::string& why) const {
    const std::string p = layer_prefix(phys) + "mlp.experts.";
    CkTensor a13, a2, d13, d2;
    if (!find_ckpt(p + "w13_weight_amax", a13) || !find_ckpt(p + "w2_weight_amax", a2) ||
        !find_ckpt(p + "w13_weight_outer_scale_denominator", d13) ||
        !find_ckpt(p + "w2_weight_outer_scale_denominator", d2)) {
        why = "layer " + std::to_string(phys) + ": an expert amax / outer scale is missing";
        return false;
    }
    const int64_t a13_n = a13.ne0 * a13.rows, a2_n = a2.ne0 * a2.rows;
    const int64_t d13_n = d13.ne0 * d13.rows, d2_n = d2.ne0 * d2.rows;
    if (a13.dtype != StDtype::F32 || a2.dtype != StDtype::F32 || d13.dtype != StDtype::F32 ||
        d2.dtype != StDtype::F32 || a13_n != kInkExperts || a2_n != kInkExperts || d13_n < 1 || d2_n < 1) {
        why = "layer " + std::to_string(phys) + ": the expert scales are not 128 F32 amaxes and one F32 denominator (" +
              st_dtype_name(a13.dtype) + " " + std::to_string(a13_n) + " + " + st_dtype_name(d13.dtype) + " " +
              std::to_string(d13_n) + ")";
        return false;
    }
    const float den13 = ((const float*) d13.data)[0], den2 = ((const float*) d2.data)[0];
    if (!(den13 > 0.f) || !(den2 > 0.f)) {
        why = "layer " + std::to_string(phys) + ": a non-positive outer scale denominator";
        return false;
    }
    s_gu.resize((size_t) kInkExperts);
    s_dn.resize((size_t) kInkExperts);
    for (int i = 0; i < (int) kInkExperts; ++i) {
        const float v13 = ((const float*) a13.data)[i], v2 = ((const float*) a2.data)[i];
        if (!(v13 > 0.f) || !(v2 > 0.f) || !std::isfinite(v13) || !std::isfinite(v2)) {
            why = "layer " + std::to_string(phys) + ": expert " + std::to_string(i) +
                  " has an amax that is not finite and positive";
            return false;
        }
        s_gu[(size_t) i] = v13 / den13;
        s_dn[(size_t) i] = v2 / den2;
    }
    return true;
}

std::string NativeCheckpoint::tokenizer_path() const { return dir_ + "/tokenizer.json"; }
std::string NativeCheckpoint::tokenizer_config_path() const { return dir_ + "/tokenizer_config.json"; }

}  // namespace strata
