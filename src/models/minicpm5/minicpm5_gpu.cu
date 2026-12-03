// src/models/minicpm5/minicpm5_gpu.cu - MiniCPM5-15B-A2.5B GPU forward, hot-expert cache & DSpark speculative decode.
//
// 100% pure Q8_0 primary (zero lossy weight re-quantization), sm_89 + sm_120 portable,
// 0-ULP bit-exact `--spec 8 == --spec 1`, single-CUDA-graph 28-layer decode/verify per (M, split_bucket),
// overlapped copy_stream prefill with Prompt-Loan decode handoff & committed-only ExpertCache.

#include "models/minicpm5/minicpm5_gpu.hpp"
#include "models/minicpm5/minicpm5.hpp"
#include "models/minicpm5/mcpm5_kernels.hpp"
#include "models/minicpm5/mcpm5_attn_prompt.hpp"
#include "models/minicpm5/mcpm5_dspark.hpp"
#include "memory/detail.hpp"
#include "strata/artifact/dequant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace strata::mcpm5gpu {
namespace {

constexpr int kMaxVerify = 8;
constexpr int kMaxBuckets = 8;  // split buckets: 1, 2, 4, 8, 16, 32, 64, 128 (supports kFlashSplitKeys=512 up to 64K ctx)
constexpr uint32_t kGgmlTypeF32 = 0;
constexpr uint32_t kGgmlTypeF16 = 1;
constexpr uint32_t kGgmlTypeQ8_0 = 8;
constexpr uint32_t kGgmlTypeBF16 = 30;
constexpr size_t kReserveBytes = 256ULL << 20;  // 256 MiB headroom for CUDA runtime/graphs/allocator

inline size_t align256(size_t v) {
    return (v + 255u) & ~static_cast<size_t>(255u);
}

inline int bucket_index_for(int64_t n_k) {
    const int s = flash_decode_splits(n_k);
    int b = 0;
    while (b + 1 < kMaxBuckets && (1 << b) < s) ++b;
    return b;
}

inline int splits_for_bucket(int bucket) {
    const int s = 1 << bucket;
    return s > kFlashMaxSplits ? kFlashMaxSplits : s;
}

inline bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

inline bool file_exists(const std::string& p) {
    if (p.empty()) return false;
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

inline std::string dirname_of(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

inline std::string locate_dspark_gguf(const std::string& model_path, const std::string& override_path) {
    if (!override_path.empty()) {
        return file_exists(override_path) ? override_path : std::string{};
    }
    const std::string dir = dirname_of(model_path);
    const std::string candidates[3] = {
        dir + "/MiniCPM5-15B-A2.5B-DSpark.gguf",
        dir + "/../minicpm5-15b-a2.5b-dspark/MiniCPM5-15B-A2.5B-DSpark.gguf",
        "/data/models/minicpm5-15b-a2.5b-dspark/MiniCPM5-15B-A2.5B-DSpark.gguf",
    };
    for (const std::string& c : candidates) {
        if (file_exists(c)) return c;
    }
    return {};
}

inline bool try_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "CUDA error in %s: %s", what, cudaGetErrorString(e));
    err = buf;
    return false;
}

inline bool check_q8_tensor(const strata::mcpm5::Mcpm5Tensor& t, const char* name,
                            size_t expected_bytes, std::string& err) {
    if (!t.valid()) {
        err = std::string("minicpm5_gpu: missing required tensor '") + name + "'";
        return false;
    }
    if (t.type != kGgmlTypeQ8_0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu requires pure Q8_0 weights (tensor '%s' has ggml type %u); "
                      "use STRATA_MCPM5_HOST=1 for non-Q8_0 fallback",
                      name, t.type);
        err = buf;
        return false;
    }
    if (t.bytes != expected_bytes) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: tensor '%s' byte size mismatch (%llu vs expected %zu)",
                      name, (unsigned long long) t.bytes, expected_bytes);
        err = buf;
        return false;
    }
    return true;
}

/// Converts a 1D or 2D GGUF tensor (F32, F16, BF16, or Q8_0) to contiguous FP32 and uploads to VRAM.
bool upload_f32_tensor(const strata::mcpm5::Mcpm5Tensor& t, const char* name, size_t expected_elems,
                       float*& dev_out, size_t& vram_acc, std::string& err) {
    if (!t.valid()) {
        err = std::string("minicpm5_gpu: missing required tensor '") + name + "'";
        return false;
    }
    size_t n_elems = 1;
    for (int d = 0; d < t.n_dims; ++d) n_elems *= (size_t) t.ne[d];
    if (n_elems != expected_elems) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: tensor '%s' element count mismatch (%zu vs expected %zu)",
                      name, n_elems, expected_elems);
        err = buf;
        return false;
    }
    std::vector<float> tmp;
    const float* src_f32 = nullptr;
    if (t.type == kGgmlTypeF32) {
        src_f32 = reinterpret_cast<const float*>(t.data);
    } else if (t.type == kGgmlTypeF16) {
        tmp.resize(n_elems);
        strata::dequantize_f16(t.data, tmp.data(), (int) n_elems);
        src_f32 = tmp.data();
    } else if (t.type == kGgmlTypeBF16) {
        tmp.resize(n_elems);
        strata::dequantize_bf16(t.data, tmp.data(), (int) n_elems);
        src_f32 = tmp.data();
    } else if (t.type == kGgmlTypeQ8_0) {
        if ((n_elems % 32u) != 0) {
            err = std::string("minicpm5_gpu: Q8_0 tensor '") + name + "' not multiple of 32";
            return false;
        }
        tmp.resize(n_elems);
        const size_t nb = n_elems / 32u;
        for (size_t b = 0; b < nb; ++b) {
            strata::dequantize_q8_0(t.data + b * 34u, tmp.data() + b * 32u);
        }
        src_f32 = tmp.data();
    } else {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: unsupported type %u for FP32 tensor '%s'", t.type, name);
        err = buf;
        return false;
    }

    const size_t bytes = n_elems * sizeof(float);
    if (!try_cuda(cudaMalloc((void**) &dev_out, bytes), name, err)) return false;
    if (!try_cuda(cudaMemcpy(dev_out, src_f32, bytes, cudaMemcpyHostToDevice), name, err)) {
        cudaFree(dev_out);
        dev_out = nullptr;
        return false;
    }
    vram_acc += bytes;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Hot-Expert VRAM Cache + Prompt-Loan Manager (contiguous d_hits, 1-shot D2H readback, zero graph invalidation)
// ---------------------------------------------------------------------------------------------------------------
class Mcpm5ExpertCache {
public:
    static constexpr int kRebalancePeriod = 32;

    struct LayerDesc {
        int layer_idx = -1;
        const uint8_t* host_base = nullptr;  // pinned host: gate[160] | up[160] | dn[160]
        const uint8_t* uva_base = nullptr;   // device-mapped UVA pointer for same pinned host slab
    };

    ~Mcpm5ExpertCache() { close(); }

    bool open(const std::vector<LayerDesc>& pinned,
              uint8_t* pool_dev, int pool_cap,
              uint8_t* stage_dev, int stage_cap_slots,
              size_t gate_slice, size_t up_slice, size_t dn_slice,
              int total_moe_layers, int whole_vram_layers,
              cudaStream_t stream, std::string& err) {
        close();
        n_managed_ = (int) pinned.size();
        total_moe_layers_ = total_moe_layers;
        whole_vram_layers_ = whole_vram_layers;
        gate_slice_ = gate_slice;
        up_slice_ = up_slice;
        dn_slice_ = dn_slice;
        exp_bytes_ = gate_slice + up_slice + dn_slice;
        layer_exp_bytes_ = (size_t) kNExp * exp_bytes_;
        pool_dev_ = pool_dev;
        stage_dev_ = stage_dev;
        loan_allowed_ = !env_flag_on("STRATA_MCPM5_NO_PROMPT_LOAN");

        if (n_managed_ == 0) return true;

        total_managed_experts_ = n_managed_ * kNExp;
        pool_cap_ = std::min(pool_cap, total_managed_experts_);
        loan_cap_ = (loan_allowed_ && stage_dev_ != nullptr)
                        ? std::min(stage_cap_slots, std::max(0, total_managed_experts_ - pool_cap_))
                        : 0;
        // Fast path: 1 pinned layer (160 experts) fits 100% contiguously inside the 510 MiB stage_dev!
        single_layer_stage_loan_ = (n_managed_ == 1 && stage_dev_ != nullptr && loan_allowed_ && stage_cap_slots >= kNExp);
        if (single_layer_stage_loan_) {
            pool_cap_ = 0;
            loan_cap_ = kNExp;
        }
        all_fit_on_loan_ = (pool_cap_ + loan_cap_ >= total_managed_experts_);

        // Contiguous device hit counters [n_managed][kNExp] + pinned host readback mirror + device ptr array.
        const size_t hits_bytes = (size_t) n_managed_ * kNExp * sizeof(uint32_t);
        if (!try_cuda(cudaMalloc((void**) &d_hits_all_, hits_bytes), "d_hits_all", err)) return false;
        if (!try_cuda(cudaMemsetAsync(d_hits_all_, 0, hits_bytes, stream), "d_hits_all zero", err)) return false;
        if (!try_cuda(cudaHostAlloc((void**) &h_hits_all_, hits_bytes, cudaHostAllocDefault), "h_hits_all", err)) {
            return false;
        }
        if (!try_cuda(cudaMalloc((void**) &d_hits_ptrs_, (size_t) n_managed_ * sizeof(uint32_t*)),
                      "d_hits_ptrs", err)) {
            return false;
        }

        std::vector<uint32_t*> h_hits_ptrs((size_t) n_managed_);
        layers_.resize((size_t) n_managed_);
        for (int m = 0; m < n_managed_; ++m) {
            ManagedLayer& M = layers_[(size_t) m];
            M.layer_idx = pinned[(size_t) m].layer_idx;
            M.host_gate = pinned[(size_t) m].host_base;
            M.host_up   = M.host_gate + (size_t) kNExp * gate_slice_;
            M.host_dn   = M.host_up + (size_t) kNExp * up_slice_;
            M.uva_gate  = pinned[(size_t) m].uva_base;
            M.uva_up    = M.uva_gate + (size_t) kNExp * gate_slice_;
            M.uva_dn    = M.uva_up + (size_t) kNExp * up_slice_;
            M.d_hits    = d_hits_all_ + (size_t) m * kNExp;
            h_hits_ptrs[(size_t) m] = M.d_hits;

            const size_t pt_bytes = (size_t) kNExp * sizeof(const uint8_t*);
            if (!try_cuda(cudaMalloc((void**) &M.d_gate_ptrs, pt_bytes), "d_gate_ptrs", err)) return false;
            if (!try_cuda(cudaMalloc((void**) &M.d_up_ptrs, pt_bytes), "d_up_ptrs", err)) return false;
            if (!try_cuda(cudaMalloc((void**) &M.d_dn_ptrs, pt_bytes), "d_dn_ptrs", err)) return false;

            M.h_gate_ptrs.resize((size_t) kNExp);
            M.h_up_ptrs.resize((size_t) kNExp);
            M.h_dn_ptrs.resize((size_t) kNExp);
            M.slot_of.assign((size_t) kNExp, -1);
            M.heat.resize((size_t) kNExp);
            for (int e = 0; e < kNExp; ++e) {
                M.h_gate_ptrs[(size_t) e] = M.uva_gate + (size_t) e * gate_slice_;
                M.h_up_ptrs[(size_t) e]   = M.uva_up + (size_t) e * up_slice_;
                M.h_dn_ptrs[(size_t) e]   = M.uva_dn + (size_t) e * dn_slice_;
                // Deterministic tie-breaker so startup placement is 100% reproducible.
                M.heat[(size_t) e] = 1e-4f * (float) (kNExp - e) / (float) kNExp;
            }
            M.dirty = true;
        }
        if (!try_cuda(cudaMemcpyAsync(d_hits_ptrs_, h_hits_ptrs.data(),
                                      (size_t) n_managed_ * sizeof(uint32_t*),
                                      cudaMemcpyHostToDevice, stream),
                      "d_hits_ptrs upload", err)) {
            return false;
        }

        if (!single_layer_stage_loan_) {
            slots_.assign((size_t) (pool_cap_ + loan_cap_), SlotOwner{});
            for (int s = 0; s < loan_cap_; ++s) slots_[(size_t) (pool_cap_ + s)].is_loan = true;
            if (pool_cap_ > 0) {
                fill_or_rebalance(stream, pool_cap_, /*hysteresis=*/1.0f);
            } else {
                sync_ptrs(stream);
            }
        } else {
            sync_ptrs(stream);
        }
        return true;
    }

    void close() {
        for (ManagedLayer& M : layers_) {
            if (M.d_gate_ptrs) cudaFree(M.d_gate_ptrs);
            if (M.d_up_ptrs) cudaFree(M.d_up_ptrs);
            if (M.d_dn_ptrs) cudaFree(M.d_dn_ptrs);
        }
        layers_.clear();
        slots_.clear();
        if (d_hits_ptrs_) { cudaFree(d_hits_ptrs_); d_hits_ptrs_ = nullptr; }
        if (d_hits_all_) { cudaFree(d_hits_all_); d_hits_all_ = nullptr; }
        if (h_hits_all_) { cudaFreeHost(h_hits_all_); h_hits_all_ = nullptr; }
        n_managed_ = 0;
        pool_cap_ = loan_cap_ = 0;
        active_pool_slots_ = active_loan_slots_ = 0;
        loan_active_ = in_decode_ = prefill_hits_pending_ = false;
        single_layer_stage_loan_ = all_fit_on_loan_ = false;
        committed_tokens_ = 0;
        total_lookups_ = vram_hits_ = total_promotions_ = 0;
    }

    int n_managed() const { return n_managed_; }
    int pool_cap() const { return pool_cap_; }
    int loan_cap() const { return loan_cap_; }

    const uint8_t* const* gate_ptrs(int m) const { return layers_[(size_t) m].d_gate_ptrs; }
    const uint8_t* const* up_ptrs(int m) const { return layers_[(size_t) m].d_up_ptrs; }
    const uint8_t* const* dn_ptrs(int m) const { return layers_[(size_t) m].d_dn_ptrs; }
    uint32_t* hits_dev(int m) const { return layers_[(size_t) m].d_hits; }
    uint32_t* const* hits_ptrs_dev() const { return d_hits_ptrs_; }

    void mark_prefill_hits() { prefill_hits_pending_ = true; }

    /// Reclaim Prompt-Loan before prefill uses `stage_dev`; permanent pool slots remain hot untouched.
    void begin_prefill(cudaStream_t stream, int& staged_layer) {
        if (n_managed_ == 0) return;
        if (in_decode_) {
            harvest_hits(stream, /*update_heat=*/true, /*count_decode_stats=*/true);
            in_decode_ = false;
        }
        invalidate_loan(stream, staged_layer);
        // Zero hit counters so prefill accumulates clean prompt heat.
        CK(cudaMemsetAsync(d_hits_all_, 0, (size_t) n_managed_ * kNExp * sizeof(uint32_t), stream));
        prefill_hits_pending_ = false;
    }

    /// Activate Prompt-Loan and pre-warm top-heat experts from prefill before decode token 0.
    void begin_decode(cudaStream_t stream, int& staged_layer, bool& copy_in_flight, cudaEvent_t ev_copied) {
        if (n_managed_ == 0 || in_decode_) return;
        if (copy_in_flight) {
            CK(cudaStreamWaitEvent(stream, ev_copied, 0));
            copy_in_flight = false;
        }
        if (prefill_hits_pending_) {
            // Harvest prompt router hits into `heat` ONLY (do not pollute decode hit-rate stats).
            harvest_hits(stream, /*update_heat=*/true, /*count_decode_stats=*/false);
            prefill_hits_pending_ = false;
        }
        if (single_layer_stage_loan_) {
            ManagedLayer& M = layers_[0];
            if (staged_layer != M.layer_idx) {
                CK(cudaMemcpyAsync(stage_dev_, M.host_gate, layer_exp_bytes_, cudaMemcpyHostToDevice, stream));
                staged_layer = M.layer_idx;
                total_promotions_ += (uint64_t) kNExp;
            }
            const uint8_t* sg = stage_dev_;
            const uint8_t* su = sg + (size_t) kNExp * gate_slice_;
            const uint8_t* sd = su + (size_t) kNExp * up_slice_;
            for (int e = 0; e < kNExp; ++e) {
                M.h_gate_ptrs[(size_t) e] = sg + (size_t) e * gate_slice_;
                M.h_up_ptrs[(size_t) e]   = su + (size_t) e * up_slice_;
                M.h_dn_ptrs[(size_t) e]   = sd + (size_t) e * dn_slice_;
                M.slot_of[(size_t) e] = e;
            }
            M.dirty = true;
            loan_active_ = true;
            active_pool_slots_ = 0;
            active_loan_slots_ = kNExp;
            sync_ptrs(stream);
            in_decode_ = true;
            return;
        }

        if (!loan_active_ && loan_cap_ > 0) {
            loan_active_ = true;
            staged_layer = -1;  // Prompt-Loan uses stage_dev in per-expert [gate|up|dn] layout.
        }
        const int budget = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
        if (budget > 0) {
            fill_or_rebalance(stream, budget, /*hysteresis=*/1.0f);
        } else {
            sync_ptrs(stream);
        }
        in_decode_ = true;
    }

    int window_limit() const {
        if (n_managed_ == 0 || (loan_active_ && all_fit_on_loan_)) return 1024;
        const int rem = kRebalancePeriod - (committed_tokens_ % kRebalancePeriod);
        return rem > 0 ? rem : kRebalancePeriod;
    }

    void on_committed_tokens(int n_committed, cudaStream_t stream) {
        if (n_managed_ == 0 || n_committed <= 0) return;
        const int prev_bucket = committed_tokens_ / kRebalancePeriod;
        committed_tokens_ += n_committed;
        const int next_bucket = committed_tokens_ / kRebalancePeriod;
        if (next_bucket == prev_bucket) return;
        if (loan_active_ && all_fit_on_loan_) return;

        harvest_hits(stream, /*update_heat=*/true, /*count_decode_stats=*/true);
        fill_or_rebalance(stream, /*max_promotions=*/8, /*hysteresis=*/1.10f);
    }

    void reset_stats(cudaStream_t stream) {
        if (n_managed_ == 0) return;
        CK(cudaMemsetAsync(d_hits_all_, 0, (size_t) n_managed_ * kNExp * sizeof(uint32_t), stream));
        committed_tokens_ = 0;
        total_lookups_ = 0;
        vram_hits_ = 0;
        total_promotions_ = 0;
        prefill_hits_pending_ = false;
    }

    void print_stats(cudaStream_t stream) {
        const int total_exp = total_moe_layers_ * kNExp;
        const int whole_exp = whole_vram_layers_ * kNExp;
        if (n_managed_ == 0) {
            std::fprintf(stderr,
                         "mcpm5gpu CACHE: resident=%d/%d (whole=%d pool=0 loan=0) spilled=0 | 100.00%% VRAM\n",
                         whole_exp, total_exp, whole_exp);
            return;
        }
        if (in_decode_) {
            harvest_hits(stream, /*update_heat=*/false, /*count_decode_stats=*/true);
        }
        const int hot_vram = whole_exp + active_pool_slots_ + active_loan_slots_;
        const int cold_uva = total_exp - hot_vram;
        const double pinned_hit_pct =
            total_lookups_ > 0 ? (100.0 * (double) vram_hits_ / (double) total_lookups_) : 100.0;
        const double managed_l = (double) n_managed_;
        const double resident_l = (double) whole_vram_layers_;
        const double all_l = (double) total_moe_layers_;
        const double overall_hit_pct =
            (total_lookups_ > 0 && all_l > 0.0)
                ? (100.0 * (resident_l * (double) total_lookups_ / std::max(managed_l, 1.0) + (double) vram_hits_) /
                   (all_l * (double) total_lookups_ / std::max(managed_l, 1.0)))
                : 100.0;
        std::fprintf(stderr,
                     "mcpm5gpu CACHE: resident=%d/%d (whole=%d pool=%d loan=%d) spilled=%d | "
                     "pinned_hit=%.2f%% (%llu/%llu) overall_%dL_hit=%.2f%% promotions=%llu\n",
                     hot_vram, total_exp, whole_exp, active_pool_slots_, active_loan_slots_, cold_uva,
                     pinned_hit_pct, (unsigned long long) vram_hits_, (unsigned long long) total_lookups_,
                     total_moe_layers_, overall_hit_pct, (unsigned long long) total_promotions_);
    }

private:
    struct SlotOwner {
        int m = -1;
        int expert = -1;
        bool is_loan = false;
    };

    struct ManagedLayer {
        int layer_idx = -1;
        const uint8_t* host_gate = nullptr;
        const uint8_t* host_up = nullptr;
        const uint8_t* host_dn = nullptr;
        const uint8_t* uva_gate = nullptr;
        const uint8_t* uva_up = nullptr;
        const uint8_t* uva_dn = nullptr;

        const uint8_t** d_gate_ptrs = nullptr;
        const uint8_t** d_up_ptrs = nullptr;
        const uint8_t** d_dn_ptrs = nullptr;
        uint32_t* d_hits = nullptr;

        std::vector<const uint8_t*> h_gate_ptrs;
        std::vector<const uint8_t*> h_up_ptrs;
        std::vector<const uint8_t*> h_dn_ptrs;
        std::vector<int> slot_of;
        std::vector<float> heat;
        bool dirty = false;
    };

    uint8_t* slot_addr(int slot_idx) const {
        if (slot_idx < pool_cap_) {
            return pool_dev_ + (size_t) slot_idx * exp_bytes_;
        }
        return stage_dev_ + (size_t) (slot_idx - pool_cap_) * exp_bytes_;
    }

    void sync_ptrs(cudaStream_t stream) {
        const size_t bytes = (size_t) kNExp * sizeof(const uint8_t*);
        for (ManagedLayer& M : layers_) {
            if (!M.dirty) continue;
            CK(cudaMemcpyAsync(M.d_gate_ptrs, M.h_gate_ptrs.data(), bytes, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(M.d_up_ptrs, M.h_up_ptrs.data(), bytes, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(M.d_dn_ptrs, M.h_dn_ptrs.data(), bytes, cudaMemcpyHostToDevice, stream));
            M.dirty = false;
        }
    }

    void invalidate_loan(cudaStream_t stream, int& staged_layer) {
        if (!loan_active_) return;
        if (single_layer_stage_loan_) {
            ManagedLayer& M = layers_[0];
            for (int e = 0; e < kNExp; ++e) {
                M.h_gate_ptrs[(size_t) e] = M.uva_gate + (size_t) e * gate_slice_;
                M.h_up_ptrs[(size_t) e]   = M.uva_up + (size_t) e * up_slice_;
                M.h_dn_ptrs[(size_t) e]   = M.uva_dn + (size_t) e * dn_slice_;
                M.slot_of[(size_t) e] = -1;
            }
            M.dirty = true;
            loan_active_ = false;
            active_loan_slots_ = 0;
            // Note: `staged_layer` stays intact in contiguous [gate|up|dn] layout for next prefill!
            sync_ptrs(stream);
            return;
        }
        for (int s = pool_cap_; s < pool_cap_ + loan_cap_; ++s) {
            SlotOwner& so = slots_[(size_t) s];
            if (so.m >= 0) {
                ManagedLayer& M = layers_[(size_t) so.m];
                M.h_gate_ptrs[(size_t) so.expert] = M.uva_gate + (size_t) so.expert * gate_slice_;
                M.h_up_ptrs[(size_t) so.expert]   = M.uva_up + (size_t) so.expert * up_slice_;
                M.h_dn_ptrs[(size_t) so.expert]   = M.uva_dn + (size_t) so.expert * dn_slice_;
                M.slot_of[(size_t) so.expert] = -1;
                M.dirty = true;
                so.m = -1;
                so.expert = -1;
            }
        }
        loan_active_ = false;
        active_loan_slots_ = 0;
        staged_layer = -1;
        sync_ptrs(stream);
    }

    void harvest_hits(cudaStream_t stream, bool update_heat, bool count_decode_stats) {
        if (n_managed_ == 0) return;
        const size_t hits_bytes = (size_t) n_managed_ * kNExp * sizeof(uint32_t);
        CK(cudaMemcpyAsync(h_hits_all_, d_hits_all_, hits_bytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemsetAsync(d_hits_all_, 0, hits_bytes, stream));

        constexpr float kDecay = 0.9375f;
        for (int m = 0; m < n_managed_; ++m) {
            ManagedLayer& M = layers_[(size_t) m];
            const uint32_t* mh = h_hits_all_ + (size_t) m * kNExp;
            for (int e = 0; e < kNExp; ++e) {
                const uint32_t c = mh[e];
                if (count_decode_stats) {
                    total_lookups_ += c;
                    if (M.slot_of[(size_t) e] >= 0) vram_hits_ += c;
                }
                if (update_heat) {
                    M.heat[(size_t) e] = M.heat[(size_t) e] * kDecay + (float) c;
                }
            }
        }
    }

    void promote_into_slot(int m, int e, int slot, cudaStream_t stream) {
        ManagedLayer& M = layers_[(size_t) m];
        uint8_t* dst = slot_addr(slot);
        uint8_t* dst_up = dst + gate_slice_;
        uint8_t* dst_dn = dst_up + up_slice_;
        CK(cudaMemcpyAsync(dst, M.host_gate + (size_t) e * gate_slice_, gate_slice_, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(dst_up, M.host_up + (size_t) e * up_slice_, up_slice_, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(dst_dn, M.host_dn + (size_t) e * dn_slice_, dn_slice_, cudaMemcpyHostToDevice, stream));
        M.h_gate_ptrs[(size_t) e] = dst;
        M.h_up_ptrs[(size_t) e]   = dst_up;
        M.h_dn_ptrs[(size_t) e]   = dst_dn;
        M.slot_of[(size_t) e] = slot;
        M.dirty = true;
        slots_[(size_t) slot].m = m;
        slots_[(size_t) slot].expert = e;
        ++total_promotions_;
    }

    void fill_or_rebalance(cudaStream_t stream, int max_promotions, float hysteresis) {
        if (n_managed_ == 0) return;
        const int avail_slots = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
        if (avail_slots <= 0) {
            sync_ptrs(stream);
            return;
        }

        struct Cand {
            int m;
            int expert;
            float heat;
            bool in_vram;
        };
        std::vector<Cand> cands;
        cands.reserve((size_t) total_managed_experts_);
        for (int m = 0; m < n_managed_; ++m) {
            const ManagedLayer& M = layers_[(size_t) m];
            for (int e = 0; e < kNExp; ++e) {
                cands.push_back(Cand{m, e, M.heat[(size_t) e], M.slot_of[(size_t) e] >= 0});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.heat != b.heat) return a.heat > b.heat;
            if (a.m != b.m) return a.m < b.m;
            return a.expert < b.expert;
        });

        std::vector<int> free_slots;
        for (int s = 0; s < avail_slots; ++s) {
            if (slots_[(size_t) s].m < 0) free_slots.push_back(s);
        }

        int promoted = 0;
        // 1. Fill all free slots first (no eviction).
        for (const Cand& c : cands) {
            if (free_slots.empty() || promoted >= max_promotions) break;
            if (c.in_vram) continue;
            const int slot = free_slots.back();
            free_slots.pop_back();
            promote_into_slot(c.m, c.expert, slot, stream);
            ++promoted;
        }

        // 2. Swap coldest resident slot with hottest cold candidate when beating hysteresis.
        if (free_slots.empty() && promoted < max_promotions && avail_slots < total_managed_experts_) {
            std::vector<int> res_slots;
            res_slots.reserve((size_t) avail_slots);
            for (int s = 0; s < avail_slots; ++s) {
                if (slots_[(size_t) s].m >= 0) res_slots.push_back(s);
            }
            auto slot_heat = [&](int s) -> float {
                const SlotOwner& so = slots_[(size_t) s];
                return layers_[(size_t) so.m].heat[(size_t) so.expert];
            };
            std::sort(res_slots.begin(), res_slots.end(), [&](int a, int b) { return slot_heat(a) < slot_heat(b); });

            size_t vic_i = 0;
            for (const Cand& c : cands) {
                if (promoted >= max_promotions || vic_i >= res_slots.size()) break;
                if (layers_[(size_t) c.m].slot_of[(size_t) c.expert] >= 0) continue;
                const int vic_slot = res_slots[vic_i];
                const float vh = slot_heat(vic_slot);
                if (c.heat <= vh * hysteresis + 1e-6f) break;
                ++vic_i;

                const SlotOwner old = slots_[(size_t) vic_slot];
                ManagedLayer& Mold = layers_[(size_t) old.m];
                Mold.h_gate_ptrs[(size_t) old.expert] = Mold.uva_gate + (size_t) old.expert * gate_slice_;
                Mold.h_up_ptrs[(size_t) old.expert]   = Mold.uva_up + (size_t) old.expert * up_slice_;
                Mold.h_dn_ptrs[(size_t) old.expert]   = Mold.uva_dn + (size_t) old.expert * dn_slice_;
                Mold.slot_of[(size_t) old.expert] = -1;
                Mold.dirty = true;

                promote_into_slot(c.m, c.expert, vic_slot, stream);
                ++promoted;
            }
        }

        active_pool_slots_ = 0;
        active_loan_slots_ = 0;
        for (int s = 0; s < avail_slots; ++s) {
            if (slots_[(size_t) s].m >= 0) {
                if (s < pool_cap_) ++active_pool_slots_;
                else ++active_loan_slots_;
            }
        }
        sync_ptrs(stream);
    }

    int n_managed_ = 0;
    int total_moe_layers_ = 0;
    int whole_vram_layers_ = 0;
    int total_managed_experts_ = 0;
    int pool_cap_ = 0;
    int loan_cap_ = 0;
    int active_pool_slots_ = 0;
    int active_loan_slots_ = 0;
    size_t gate_slice_ = 0;
    size_t up_slice_ = 0;
    size_t dn_slice_ = 0;
    size_t exp_bytes_ = 0;
    size_t layer_exp_bytes_ = 0;

    uint8_t* pool_dev_ = nullptr;
    uint8_t* stage_dev_ = nullptr;
    uint32_t* d_hits_all_ = nullptr;
    uint32_t* h_hits_all_ = nullptr;
    uint32_t** d_hits_ptrs_ = nullptr;

    bool loan_allowed_ = true;
    bool loan_active_ = false;
    bool single_layer_stage_loan_ = false;
    bool all_fit_on_loan_ = false;
    bool in_decode_ = false;
    bool prefill_hits_pending_ = false;

    std::vector<ManagedLayer> layers_;
    std::vector<SlotOwner> slots_;

    int committed_tokens_ = 0;
    uint64_t total_lookups_ = 0;
    uint64_t vram_hits_ = 0;
    uint64_t total_promotions_ = 0;
};

struct StepArgsPinned {
    int32_t argmax[kMaxVerify];
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// GpuModel::Impl
// ---------------------------------------------------------------------------------------------------------------
struct GpuModel::Impl {
    struct LayerGpu {
        bool is_moe = false;
        int managed_idx = -1;  // >= 0 if pinned/cached MoE layer, -1 if dense or whole-VRAM MoE

        // Attention (VRAM)
        float* attn_norm = nullptr;
        uint8_t* qkvg = nullptr;  // fused Q[4096] | K[256] | V[256] | attn_gate[4096]
        uint8_t* wo = nullptr;

        // FFN norm (VRAM)
        float* ffn_norm = nullptr;

        // Dense lead FFN (VRAM)
        uint8_t* ffn_gu = nullptr;  // fused gate[8192] | up[8192]
        uint8_t* ffn_down = nullptr;

        // MoE router & shared expert (VRAM)
        float* ffn_gate_inp = nullptr;  // [160, 2048] FP32
        float* exp_probs_b = nullptr;   // [160] FP32 (optional)
        uint8_t* sh_gu = nullptr;       // fused sh_gate[512] | sh_up[512]
        uint8_t* sh_down = nullptr;

        // Whole-VRAM MoE experts (single contiguous 510 MiB allocation)
        uint8_t* d_exps = nullptr;
        const uint8_t* d_gate_exps = nullptr;
        const uint8_t* d_up_exps = nullptr;
        const uint8_t* d_dn_exps = nullptr;

        // Pinned host-mapped MoE experts (single contiguous 510 MiB allocation)
        uint8_t* pinned_host = nullptr;
        uint8_t* pinned_uva = nullptr;
    };

    strata::mcpm5::Mcpm5Hparams hp;
    int vocab = 0;
    int max_context = 32768;
    int max_cols = 512;
    int spec_max = 1;
    int pos = 0;

    // Streams & events
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_copied = nullptr;
    cudaEvent_t ev_consumed = nullptr;
    bool copy_in_flight = false;
    int staged_layer = -1;

    // Host-mapped embedding (0 MiB VRAM)
    uint8_t* h_tok_embd = nullptr;
    uint8_t* d_tok_embd_uva = nullptr;
    size_t host_embd_bytes = 0;

    // Output norm & head (VRAM)
    float* d_output_norm = nullptr;
    uint8_t* d_output_q8 = nullptr;

    // Layers
    std::vector<LayerGpu> layers;
    std::vector<int> pinned_layers;
    int n_vram_whole = 0;
    int n_pinned = 0;

    // Expert placement geometry
    size_t gate_slice = 0;
    size_t up_slice = 0;
    size_t down_slice = 0;
    size_t exp_bytes = 0;
    size_t layer_exp_bytes = 0;

    // Staging slab (510 MiB) & permanent VRAM expert pool
    uint8_t* stage_dev = nullptr;
    uint8_t* pool_dev = nullptr;
    int pool_cap = 0;

    // KV Cache (single contiguous VRAM slab)
    uint8_t* kv_slab = nullptr;
    std::vector<uint8_t*> k_cache;
    std::vector<uint8_t*> v_cache;

    // Persistent workspace buffers (VRAM)
    float* d_cur = nullptr;
    float* d_norm = nullptr;
    uint8_t* d_q8_act = nullptr;
    uint8_t* d_q8_1 = nullptr;
    uint8_t* d_q8_1_ff = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;
    int32_t* d_toks = nullptr;
    int32_t* d_toks_prefill = nullptr;
    int d_toks_prefill_cap = 0;
    int32_t* d_pos0 = nullptr;
    void* d_flash_partial = nullptr;
    int32_t* d_verify_ids_all = nullptr;

    // Phase-shared union slab (non-overlapping within each phase: Attention / Dense FFN / MoE FFN)
    uint8_t* d_phase_slab = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_gate = nullptr;
    float* d_attn = nullptr;
    float* d_ffn_g = nullptr;
    float* d_ffn_u = nullptr;
    float* d_sh_g = nullptr;
    float* d_sh_u = nullptr;
    float* d_shared_out = nullptr;
    void* d_moe_scratch = nullptr;
    size_t moe_prefill_scratch_sz = 0;
    size_t moe_decode_scratch_sz = 0;

    // Pinned host staging for step scalar D2H readback
    StepArgsPinned* h_step_args = nullptr;

    // Hot-expert cache
    Mcpm5ExpertCache expert_cache;

    // DSpark speculative drafter
    std::unique_ptr<Mcpm5Dspark> dspark;
    bool spec_on = false;
    float* d_taps_slab = nullptr;
    float* d_taps[Mcpm5Dspark::kNumTaps] = {};
    int tap_slot_of_layer[64] = {};

    // CUDA Graph cache: indexed by [M (1..8)][bucket (0..6)]
    bool no_graph = false;
    cudaGraphExec_t graph_execs[kMaxVerify + 1][kMaxBuckets] = {};
    uint64_t graph_captures = 0;
    uint64_t graph_replays = 0;
    uint64_t eager_steps = 0;

    // Speculative decode policy & stats
    float spec_ema_match = 3.0f;
    uint64_t spec_steps = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;

    // Memory accounting
    size_t vram_dense = 0;
    size_t vram_kv = 0;
    size_t vram_ws = 0;
    size_t vram_dspark = 0;
    size_t vram_experts = 0;
    size_t vram_stage = 0;
    size_t vram_pool = 0;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        for (int m = 0; m <= kMaxVerify; ++m) {
            for (int b = 0; b < kMaxBuckets; ++b) {
                if (graph_execs[m][b]) {
                    cudaGraphExecDestroy(graph_execs[m][b]);
                    graph_execs[m][b] = nullptr;
                }
            }
        }
        expert_cache.close();
        if (dspark) {
            dspark->close();
            dspark.reset();
        }
        if (d_taps_slab) cudaFree(d_taps_slab);
        if (h_step_args) cudaFreeHost(h_step_args);
        if (d_phase_slab) cudaFree(d_phase_slab);
        if (d_verify_ids_all) cudaFree(d_verify_ids_all);
        if (d_flash_partial) cudaFree(d_flash_partial);
        if (d_pos0) cudaFree(d_pos0);
        if (d_toks_prefill) cudaFree(d_toks_prefill);
        if (d_toks) cudaFree(d_toks);
        if (d_argmax) cudaFree(d_argmax);
        if (d_logits) cudaFree(d_logits);
        if (d_wts) cudaFree(d_wts);
        if (d_ids) cudaFree(d_ids);
        if (d_q8_1_ff) cudaFree(d_q8_1_ff);
        if (d_q8_1) cudaFree(d_q8_1);
        if (d_q8_act) cudaFree(d_q8_act);
        if (d_norm) cudaFree(d_norm);
        if (d_cur) cudaFree(d_cur);
        if (kv_slab) cudaFree(kv_slab);
        if (pool_dev) cudaFree(pool_dev);
        if (stage_dev) cudaFree(stage_dev);
        for (LayerGpu& L : layers) {
            if (L.attn_norm) cudaFree(L.attn_norm);
            if (L.qkvg) cudaFree(L.qkvg);
            if (L.wo) cudaFree(L.wo);
            if (L.ffn_norm) cudaFree(L.ffn_norm);
            if (L.ffn_gu) cudaFree(L.ffn_gu);
            if (L.ffn_down) cudaFree(L.ffn_down);
            if (L.ffn_gate_inp) cudaFree(L.ffn_gate_inp);
            if (L.exp_probs_b) cudaFree(L.exp_probs_b);
            if (L.sh_gu) cudaFree(L.sh_gu);
            if (L.sh_down) cudaFree(L.sh_down);
            if (L.d_exps) cudaFree(L.d_exps);
            if (L.pinned_host) cudaFreeHost(L.pinned_host);
        }
        if (d_output_q8) cudaFree(d_output_q8);
        if (d_output_norm) cudaFree(d_output_norm);
        if (h_tok_embd) cudaFreeHost(h_tok_embd);
        if (ev_consumed) cudaEventDestroy(ev_consumed);
        if (ev_copied) cudaEventDestroy(ev_copied);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (stream) cudaStreamDestroy(stream);
    }

    /// Executes the full 28-layer decode/verify forward + LM head + argmax + optional DSpark taps
    /// using device-resident `d_toks[0..M-1]` and `d_pos0` (100% CUDA-graph-capturable, 0 host syncs).
    void forward_decode_verify_body(int M, int n_splits, bool verify_mode) {
        embed_rows_q8_0(d_tok_embd_uva, d_toks, d_cur, M, kNE, stream);

        for (int l = 0; l < hp.n_layer; ++l) {
            const LayerGpu& L = layers[(size_t) l];

            // 1. Attention: RMSNorm -> Q8_1 -> fused Q|K|V|Gate -> NeoX RoPE + Q8_0 KV store -> Split-K FlashDecode
            rmsnorm_f32_q8_1(d_cur, L.attn_norm, nullptr, d_q8_1, M, kNE, hp.rms_eps, stream);
            const OutSeg qkvg_segs[4] = {
                {d_q,    0,                 kNQ},
                {d_k,    kNQ,               kNKV},
                {d_v,    kNQ + kNKV,        kNKV},
                {d_gate, kNQ + kNKV + kNKV, kNQ},
            };
            gemv_q8_multi_segs(L.qkvg, d_q8_1, qkvg_segs, 4, kNQ + kNKV + kNKV + kNQ, kNE, M, stream);
            neox_rope_kv_store_q8(d_q, d_k, d_v, k_cache[(size_t) l], v_cache[(size_t) l],
                                  M, 0, d_pos0, hp.rope_theta, stream);
            gqa_flash_decode_q8(d_q, k_cache[(size_t) l], v_cache[(size_t) l],
                                d_gate, nullptr, d_q8_1,
                                n_splits > 1 ? d_flash_partial : nullptr,
                                M, 0, d_pos0, n_splits, stream);
            gemv_q8_multi(L.wo, d_q8_1, d_norm, kNE, kNQ, M, stream);
            add_inplace(d_cur, d_norm, M * kNE, stream);

            // 2. FFN (Dense lead layer 0 vs MoE layers 1..27)
            if (!L.is_moe) {
                rmsnorm_f32_q8_1(d_cur, L.ffn_norm, nullptr, d_q8_1, M, kNE, hp.rms_eps, stream);
                const OutSeg gu_segs[2] = {
                    {d_ffn_g, 0,         kNFFDense},
                    {d_ffn_u, kNFFDense, kNFFDense},
                };
                gemv_q8_multi_segs(L.ffn_gu, d_q8_1, gu_segs, 2, 2 * kNFFDense, kNE, M, stream);
                swiglu_mul_q8_1(d_ffn_g, d_ffn_u, d_q8_1_ff, M, kNFFDense, stream);
                gemv_q8_multi(L.ffn_down, d_q8_1_ff, d_norm, kNE, kNFFDense, M, stream);
                add_inplace(d_cur, d_norm, M * kNE, stream);
            } else {
                rmsnorm_f32_q8_1(d_cur, L.ffn_norm, d_norm, d_q8_1, M, kNE, hp.rms_eps, stream);
                int32_t* ids_dst = (verify_mode && L.managed_idx >= 0)
                                       ? (d_verify_ids_all + (size_t) L.managed_idx * (kMaxVerify * kTopK))
                                       : d_ids;
                router_sigmoid_topk16(d_norm, L.ffn_gate_inp, L.exp_probs_b, ids_dst, d_wts,
                                      M, kNExp, kTopK, hp.expert_weights_scale, hp.expert_weights_norm, stream);

                // Shared expert (uses separate d_q8_1_ff so d_q8_1 remains intact for routed experts).
                const OutSeg sh_segs[2] = {
                    {d_sh_g, 0,       kNFFExp},
                    {d_sh_u, kNFFExp, kNFFExp},
                };
                gemv_q8_multi_segs(L.sh_gu, d_q8_1, sh_segs, 2, 2 * kNFFExp, kNE, M, stream);
                swiglu_mul_q8_1(d_sh_g, d_sh_u, d_q8_1_ff, M, kNFFExp, stream);
                gemv_q8_multi(L.sh_down, d_q8_1_ff, d_shared_out, kNE, kNFFExp, M, stream);

                // Routed MoE + fused shared_out + residual add into d_cur.
                if (L.managed_idx >= 0) {
                    uint32_t* hits_arg = verify_mode ? nullptr : expert_cache.hits_dev(L.managed_idx);
                    moe_q8_decode_verify(expert_cache.gate_ptrs(L.managed_idx), nullptr, 0,
                                         expert_cache.up_ptrs(L.managed_idx), nullptr, 0,
                                         expert_cache.dn_ptrs(L.managed_idx), nullptr, 0,
                                         ids_dst, d_wts, d_q8_1,
                                         d_shared_out, d_cur, d_cur,
                                         hits_arg, d_moe_scratch, moe_decode_scratch_sz,
                                         M, stream);
                } else {
                    moe_q8_decode_verify(nullptr, L.d_gate_exps, gate_slice,
                                         nullptr, L.d_up_exps, up_slice,
                                         nullptr, L.d_dn_exps, down_slice,
                                         ids_dst, d_wts, d_q8_1,
                                         d_shared_out, d_cur, d_cur,
                                         nullptr, d_moe_scratch, moe_decode_scratch_sz,
                                         M, stream);
                }
            }

            // 3. DSpark tap capture (0-based target layer outputs [1, 7, 13, 19, 25]).
            if (spec_on) {
                const int ti = tap_slot_of_layer[l];
                if (ti >= 0) {
                    CK(cudaMemcpyAsync(d_taps[ti], d_cur, (size_t) M * kNE * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        // 4. Final norm + LM head + deterministic argmax.
        rmsnorm_f32_q8_1(d_cur, d_output_norm, nullptr, d_q8_1, M, kNE, hp.rms_eps, stream);
        gemv_q8_multi(d_output_q8, d_q8_1, d_logits, vocab, kNE, M, stream);
        argmax_rows(d_logits, d_argmax, M, vocab, stream);
    }

    void run_decode_verify(int M, int bucket, bool verify_mode) {
        const int n_splits = splits_for_bucket(bucket);
        if (no_graph) {
            forward_decode_verify_body(M, n_splits, verify_mode);
            ++eager_steps;
            return;
        }
        cudaGraphExec_t& ex = graph_execs[M][bucket];
        if (ex == nullptr) {
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                forward_decode_verify_body(M, n_splits, verify_mode);
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t inst = nullptr;
                    if (cudaGraphInstantiate(&inst, g, nullptr, nullptr, 0) == cudaSuccess && inst != nullptr) {
                        ex = inst;
                        ++graph_captures;
                    }
                    cudaGraphDestroy(g);
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
            if (ex == nullptr) {
                forward_decode_verify_body(M, n_splits, verify_mode);
                ++eager_steps;
                return;
            }
        }
        CK(cudaGraphLaunch(ex, stream));
        ++graph_replays;
    }

    int32_t clamp_tok(int32_t tok) const {
        if (tok >= 0 && tok < vocab) return tok;
        int32_t r = tok % vocab;
        return r < 0 ? r + vocab : r;
    }

    int32_t step_internal(int32_t tok, int pos_arg, float* logits_out, bool sync_argmax) {
        expert_cache.begin_decode(stream, staged_layer, copy_in_flight, ev_copied);
        const int32_t h_tok = clamp_tok(tok);
        const int32_t h_pos0 = pos_arg;
        CK(cudaMemcpyAsync(d_toks, &h_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_pos0, &h_pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        const int bucket = bucket_index_for((int64_t) pos_arg + 1);
        run_decode_verify(/*M=*/1, bucket, /*verify_mode=*/false);

        if (logits_out != nullptr) {
            CK(cudaMemcpyAsync(logits_out, d_logits, (size_t) vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        if (sync_argmax) {
            CK(cudaMemcpyAsync(&h_step_args->argmax[0], d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
        if (spec_on) {
            const float* tp[Mcpm5Dspark::kNumTaps] = {d_taps[0], d_taps[1], d_taps[2], d_taps[3], d_taps[4]};
            dspark->commit_context(tp, 1, pos_arg, stream);
        }
        expert_cache.on_committed_tokens(1, stream);
        if (logits_out != nullptr || sync_argmax) {
            CK(cudaStreamSynchronize(stream));
        }
        pos = pos_arg + 1;
        return sync_argmax ? h_step_args->argmax[0] : -1;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// GpuModel Public API
// ---------------------------------------------------------------------------------------------------------------
GpuModel::GpuModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuModel::~GpuModel() = default;

std::unique_ptr<GpuModel> GpuModel::open(const strata::mcpm5::Mcpm5Model& host, const GpuOptions& opt,
                                         std::string& err) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        err = "no CUDA device available";
        return nullptr;
    }

    const strata::mcpm5::Mcpm5Hparams& hp = host.hp;
    if (hp.n_layer != 28 || hp.n_layer_dense_lead != 1 || hp.n_embd != kNE ||
        hp.n_head != kNH || hp.n_head_kv != kNKVH || hp.head_dim != kHD || hp.n_rot != kHD ||
        hp.n_ff_dense != kNFFDense || hp.n_ff_exp != kNFFExp || hp.n_exp != kNExp ||
        hp.n_exp_used != kTopK || hp.n_exp_shared != 1 || hp.vocab_size <= 0 ||
        (int) host.layers.size() != hp.n_layer) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "minicpm5_gpu: unsupported hparams (L=%d dense=%d ne=%d nh=%d nkv=%d hd=%d ff=%d ffe=%d exp=%d k=%d sh=%d vocab=%d)",
                      hp.n_layer, hp.n_layer_dense_lead, hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim,
                      hp.n_ff_dense, hp.n_ff_exp, hp.n_exp, hp.n_exp_used, hp.n_exp_shared, hp.vocab_size);
        err = buf;
        return nullptr;
    }

    auto impl = std::make_unique<Impl>();
    impl->hp = hp;
    impl->vocab = hp.vocab_size;
    impl->max_context = std::max(64, opt.max_context);
    impl->spec_max = std::max(1, std::min(kMaxVerify, opt.spec_max));
    impl->no_graph = env_flag_on("STRATA_MCPM5_NO_GRAPH");
    for (int i = 0; i < 64; ++i) impl->tap_slot_of_layer[i] = -1;

    // Pre-load CUDA modules & dynamic SMEM attributes before any capture.
    mcpm5_kernels_warmup();
    mcpm5_attn_prompt_warmup();

    if (!try_cuda(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking), "stream", err)) return nullptr;
    if (!try_cuda(cudaStreamCreateWithFlags(&impl->copy_stream, cudaStreamNonBlocking), "copy_stream", err)) return nullptr;
    if (!try_cuda(cudaEventCreateWithFlags(&impl->ev_copied, cudaEventDisableTiming), "ev_copied", err)) return nullptr;
    if (!try_cuda(cudaEventCreateWithFlags(&impl->ev_consumed, cudaEventDisableTiming), "ev_consumed", err)) return nullptr;

    // -----------------------------------------------------------------------------------------------------------
    // 1. Validate Q8_0 matrices & allocate pinned host-mapped token_embd.weight (0 MiB VRAM)
    // -----------------------------------------------------------------------------------------------------------
    const size_t embd_bytes = (size_t) impl->vocab * q8_0_row_bytes(kNE);
    if (!check_q8_tensor(host.token_embd, "token_embd.weight", embd_bytes, err)) return nullptr;
    if (!check_q8_tensor(host.output, "output.weight", embd_bytes, err)) return nullptr;

    if (!try_cuda(cudaHostAlloc((void**) &impl->h_tok_embd, embd_bytes, cudaHostAllocMapped),
                  "token_embd pinned", err)) {
        return nullptr;
    }
    if (!try_cuda(cudaHostGetDevicePointer((void**) &impl->d_tok_embd_uva, impl->h_tok_embd, 0),
                  "token_embd uva", err)) {
        return nullptr;
    }
    std::memcpy(impl->h_tok_embd, host.token_embd.data, embd_bytes);
    impl->host_embd_bytes = embd_bytes;

    // -----------------------------------------------------------------------------------------------------------
    // 2. Upload VRAM Dense Weights (~1.16 GiB)
    // -----------------------------------------------------------------------------------------------------------
    if (!upload_f32_tensor(host.output_norm, "output_norm.weight", (size_t) kNE,
                           impl->d_output_norm, impl->vram_dense, err)) {
        return nullptr;
    }
    if (!try_cuda(cudaMalloc((void**) &impl->d_output_q8, embd_bytes), "output.weight", err)) return nullptr;
    if (!try_cuda(cudaMemcpy(impl->d_output_q8, host.output.data, embd_bytes, cudaMemcpyHostToDevice),
                  "output.weight H2D", err)) {
        return nullptr;
    }
    impl->vram_dense += embd_bytes;

    const size_t q_bytes    = (size_t) kNQ * q8_0_row_bytes(kNE);
    const size_t kv_bytes   = (size_t) kNKV * q8_0_row_bytes(kNE);
    const size_t qkvg_bytes = q_bytes + kv_bytes + kv_bytes + q_bytes;
    const size_t wo_bytes   = (size_t) kNE * q8_0_row_bytes(kNQ);
    const size_t dff_bytes  = (size_t) kNFFDense * q8_0_row_bytes(kNE);
    const size_t ddn_bytes  = (size_t) kNE * q8_0_row_bytes(kNFFDense);
    const size_t sh_bytes   = (size_t) kNFFExp * q8_0_row_bytes(kNE);
    const size_t shdn_bytes = (size_t) kNE * q8_0_row_bytes(kNFFExp);

    impl->gate_slice = (size_t) kNFFExp * q8_0_row_bytes(kNE);
    impl->up_slice   = (size_t) kNFFExp * q8_0_row_bytes(kNE);
    impl->down_slice = (size_t) kNE * q8_0_row_bytes(kNFFExp);
    impl->exp_bytes  = impl->gate_slice + impl->up_slice + impl->down_slice;
    impl->layer_exp_bytes = (size_t) kNExp * impl->exp_bytes;

    impl->layers.resize((size_t) hp.n_layer);
    for (int l = 0; l < hp.n_layer; ++l) {
        const strata::mcpm5::Mcpm5Layer& HL = host.layers[(size_t) l];
        Impl::LayerGpu& DL = impl->layers[(size_t) l];
        DL.is_moe = HL.is_moe;

        char nm[64];
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_norm", l);
        if (!upload_f32_tensor(HL.attn_norm, nm, (size_t) kNE, DL.attn_norm, impl->vram_dense, err)) return nullptr;
        std::snprintf(nm, sizeof(nm), "blk.%d.ffn_norm", l);
        if (!upload_f32_tensor(HL.ffn_norm, nm, (size_t) kNE, DL.ffn_norm, impl->vram_dense, err)) return nullptr;

        std::snprintf(nm, sizeof(nm), "blk.%d.attn_q", l);
        if (!check_q8_tensor(HL.attn_q, nm, q_bytes, err)) return nullptr;
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_k", l);
        if (!check_q8_tensor(HL.attn_k, nm, kv_bytes, err)) return nullptr;
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_v", l);
        if (!check_q8_tensor(HL.attn_v, nm, kv_bytes, err)) return nullptr;
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_gate", l);
        if (!check_q8_tensor(HL.attn_gate, nm, q_bytes, err)) return nullptr;
        std::snprintf(nm, sizeof(nm), "blk.%d.attn_output", l);
        if (!check_q8_tensor(HL.attn_output, nm, wo_bytes, err)) return nullptr;

        // Concatenated fused qkvg: Q[4096] | K[256] | V[256] | attn_gate[4096]
        if (!try_cuda(cudaMalloc((void**) &DL.qkvg, qkvg_bytes), "qkvg", err)) return nullptr;
        if (!try_cuda(cudaMemcpy(DL.qkvg, HL.attn_q.data, q_bytes, cudaMemcpyHostToDevice), "attn_q", err)) return nullptr;
        if (!try_cuda(cudaMemcpy(DL.qkvg + q_bytes, HL.attn_k.data, kv_bytes, cudaMemcpyHostToDevice), "attn_k", err)) return nullptr;
        if (!try_cuda(cudaMemcpy(DL.qkvg + q_bytes + kv_bytes, HL.attn_v.data, kv_bytes, cudaMemcpyHostToDevice), "attn_v", err)) return nullptr;
        if (!try_cuda(cudaMemcpy(DL.qkvg + q_bytes + 2 * kv_bytes, HL.attn_gate.data, q_bytes, cudaMemcpyHostToDevice), "attn_gate", err)) return nullptr;
        impl->vram_dense += qkvg_bytes;

        if (!try_cuda(cudaMalloc((void**) &DL.wo, wo_bytes), "wo", err)) return nullptr;
        if (!try_cuda(cudaMemcpy(DL.wo, HL.attn_output.data, wo_bytes, cudaMemcpyHostToDevice), "wo H2D", err)) return nullptr;
        impl->vram_dense += wo_bytes;

        if (!HL.is_moe) {
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate", l);
            if (!check_q8_tensor(HL.ffn_gate, nm, dff_bytes, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up", l);
            if (!check_q8_tensor(HL.ffn_up, nm, dff_bytes, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_down", l);
            if (!check_q8_tensor(HL.ffn_down, nm, ddn_bytes, err)) return nullptr;

            if (!try_cuda(cudaMalloc((void**) &DL.ffn_gu, 2 * dff_bytes), "ffn_gu", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.ffn_gu, HL.ffn_gate.data, dff_bytes, cudaMemcpyHostToDevice), "ffn_gate", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.ffn_gu + dff_bytes, HL.ffn_up.data, dff_bytes, cudaMemcpyHostToDevice), "ffn_up", err)) return nullptr;
            impl->vram_dense += 2 * dff_bytes;

            if (!try_cuda(cudaMalloc((void**) &DL.ffn_down, ddn_bytes), "ffn_down", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.ffn_down, HL.ffn_down.data, ddn_bytes, cudaMemcpyHostToDevice), "ffn_down H2D", err)) return nullptr;
            impl->vram_dense += ddn_bytes;
        } else {
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp", l);
            if (!upload_f32_tensor(HL.ffn_gate_inp, nm, (size_t) kNExp * kNE,
                                   DL.ffn_gate_inp, impl->vram_dense, err)) {
                return nullptr;
            }
            if (HL.exp_probs_b.valid()) {
                std::snprintf(nm, sizeof(nm), "blk.%d.exp_probs_b", l);
                if (!upload_f32_tensor(HL.exp_probs_b, nm, (size_t) kNExp,
                                       DL.exp_probs_b, impl->vram_dense, err)) {
                    return nullptr;
                }
            }
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp", l);
            if (!check_q8_tensor(HL.ffn_gate_shexp, nm, sh_bytes, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp", l);
            if (!check_q8_tensor(HL.ffn_up_shexp, nm, sh_bytes, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp", l);
            if (!check_q8_tensor(HL.ffn_down_shexp, nm, shdn_bytes, err)) return nullptr;

            if (!try_cuda(cudaMalloc((void**) &DL.sh_gu, 2 * sh_bytes), "sh_gu", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.sh_gu, HL.ffn_gate_shexp.data, sh_bytes, cudaMemcpyHostToDevice), "sh_gate", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.sh_gu + sh_bytes, HL.ffn_up_shexp.data, sh_bytes, cudaMemcpyHostToDevice), "sh_up", err)) return nullptr;
            impl->vram_dense += 2 * sh_bytes;

            if (!try_cuda(cudaMalloc((void**) &DL.sh_down, shdn_bytes), "sh_down", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.sh_down, HL.ffn_down_shexp.data, shdn_bytes, cudaMemcpyHostToDevice), "sh_down H2D", err)) return nullptr;
            impl->vram_dense += shdn_bytes;

            // Validate MoE expert 3D Q8_0 tensors upfront before placement.
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps", l);
            if (!check_q8_tensor(HL.ffn_gate_exps, nm, (size_t) kNExp * impl->gate_slice, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps", l);
            if (!check_q8_tensor(HL.ffn_up_exps, nm, (size_t) kNExp * impl->up_slice, err)) return nullptr;
            std::snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps", l);
            if (!check_q8_tensor(HL.ffn_down_exps, nm, (size_t) kNExp * impl->down_slice, err)) return nullptr;
        }
    }

    // -----------------------------------------------------------------------------------------------------------
    // 3. Open DSpark BEFORE expert placement so its exact VRAM is deducted automatically
    // -----------------------------------------------------------------------------------------------------------
    if (impl->spec_max > 1) {
        const std::string ds_path = locate_dspark_gguf(host.model_path, opt.dspark_path);
        if (ds_path.empty()) {
            std::fprintf(stderr,
                         "mcpm5gpu: DSpark GGUF not found for --spec %d%s%s; running with speculative decoding disabled\n",
                         impl->spec_max, opt.dspark_path.empty() ? "" : " at ",
                         opt.dspark_path.empty() ? "" : opt.dspark_path.c_str());
        } else {
            auto ds = std::make_unique<Mcpm5Dspark>();
            std::string ds_err;
            if (!ds->open(ds_path, impl->d_output_q8, impl->vocab, impl->max_context, ds_err)) {
                std::fprintf(stderr,
                             "mcpm5gpu: DSpark open failed (%s); running with speculative decoding disabled\n",
                             ds_err.c_str());
            } else {
                impl->vram_dspark = ds->vram_bytes();
                const int* tl = ds->tap_layers();
                for (int ti = 0; ti < Mcpm5Dspark::kNumTaps; ++ti) {
                    if (tl[ti] >= 0 && tl[ti] < hp.n_layer) {
                        impl->tap_slot_of_layer[tl[ti]] = ti;
                    }
                }
                impl->dspark = std::move(ds);
                impl->spec_on = true;
                std::fprintf(stderr,
                             "mcpm5gpu: DSpark ready (%s, %.1f MiB VRAM, %.1f MiB pinned host, spec_max=%d)\n",
                             ds_path.c_str(), (double) impl->vram_dspark / (1024.0 * 1024.0),
                             (double) impl->dspark->host_bytes() / (1024.0 * 1024.0), impl->spec_max);
            }
        }
    }

    // -----------------------------------------------------------------------------------------------------------
    // 4. KV Cache (28 layers x 2 KV heads x 128 x Q8_0 = 272 B/row each for K & V)
    // -----------------------------------------------------------------------------------------------------------
    const size_t kv_one_bytes = align256((size_t) impl->max_context * kKvRowBytes);
    impl->vram_kv = (size_t) hp.n_layer * 2u * kv_one_bytes;
    if (!try_cuda(cudaMalloc((void**) &impl->kv_slab, impl->vram_kv), "kv_slab", err)) return nullptr;
    impl->k_cache.resize((size_t) hp.n_layer);
    impl->v_cache.resize((size_t) hp.n_layer);
    for (int l = 0; l < hp.n_layer; ++l) {
        impl->k_cache[(size_t) l] = impl->kv_slab + (size_t) (2 * l + 0) * kv_one_bytes;
        impl->v_cache[(size_t) l] = impl->kv_slab + (size_t) (2 * l + 1) * kv_one_bytes;
    }

    // -----------------------------------------------------------------------------------------------------------
    // 5. Adaptive max_cols & Prefill/Decode Workspace
    // -----------------------------------------------------------------------------------------------------------
    size_t free_b = 0, total_b = 0;
    if (!try_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return nullptr;

    int cols = opt.max_cols;
    if (cols <= 0) {
        if (const char* env_c = std::getenv("STRATA_MCPM5_COLS")) {
            if (*env_c) cols = std::atoi(env_c);
        }
    }
    if (cols <= 0) {
        cols = (total_b >= (14ULL << 30)) ? 1024 : 512;
    }
    impl->max_cols = std::max(64, std::min(2048, cols));

    auto alloc_ws = [&](void** ptr, size_t bytes, const char* name) -> bool {
        if (!try_cuda(cudaMalloc(ptr, bytes), name, err)) return false;
        impl->vram_ws += bytes;
        return true;
    };

    const size_t cur_bytes      = (size_t) impl->max_cols * kNE * sizeof(float);
    const size_t q8_act_sz      = q8_act_bytes(impl->max_cols, kNFFDense);
    const size_t q8_1_sz        = q8_1_bytes(kNFFDense, kMaxVerify);
    const size_t ids_bytes      = (size_t) impl->max_cols * kTopK * sizeof(int32_t);
    const size_t wts_bytes      = (size_t) impl->max_cols * kTopK * sizeof(float);
    const size_t logits_bytes   = (size_t) kMaxVerify * (size_t) impl->vocab * sizeof(float);
    const int max_bucket        = bucket_index_for((int64_t) impl->max_context + kMaxVerify);
    const int max_splits        = splits_for_bucket(max_bucket);
    const size_t flash_part_sz  = flash_decode_partial_bytes(max_splits, kMaxVerify);

    if (!alloc_ws((void**) &impl->d_cur, cur_bytes, "d_cur")) return nullptr;
    if (!alloc_ws((void**) &impl->d_norm, cur_bytes, "d_norm")) return nullptr;
    if (!alloc_ws((void**) &impl->d_q8_act, q8_act_sz, "d_q8_act")) return nullptr;
    if (!alloc_ws((void**) &impl->d_q8_1, q8_1_sz, "d_q8_1")) return nullptr;
    if (!alloc_ws((void**) &impl->d_q8_1_ff, q8_1_sz, "d_q8_1_ff")) return nullptr;
    if (!alloc_ws((void**) &impl->d_ids, ids_bytes, "d_ids")) return nullptr;
    if (!alloc_ws((void**) &impl->d_wts, wts_bytes, "d_wts")) return nullptr;
    if (!alloc_ws((void**) &impl->d_logits, logits_bytes, "d_logits")) return nullptr;
    if (!alloc_ws((void**) &impl->d_argmax, (size_t) kMaxVerify * sizeof(int32_t), "d_argmax")) return nullptr;
    if (!alloc_ws((void**) &impl->d_toks, (size_t) kMaxVerify * sizeof(int32_t), "d_toks")) return nullptr;
    impl->d_toks_prefill_cap = std::max(impl->max_cols, impl->max_context);
    if (!alloc_ws((void**) &impl->d_toks_prefill,
                  (size_t) impl->d_toks_prefill_cap * sizeof(int32_t), "d_toks_prefill")) {
        return nullptr;
    }
    if (!alloc_ws((void**) &impl->d_pos0, sizeof(int32_t), "d_pos0")) return nullptr;
    if (!alloc_ws(&impl->d_flash_partial, flash_part_sz, "d_flash_partial")) return nullptr;

    // Phase-shared union slab (non-overlapping within each phase).
    const size_t q_act_sz  = align256((size_t) impl->max_cols * kNQ * sizeof(float));
    const size_t kv_act_sz = align256((size_t) impl->max_cols * kNKV * sizeof(float));
    const size_t attn_phase_bytes = q_act_sz + kv_act_sz + kv_act_sz + q_act_sz + q_act_sz;

    const size_t dff_act_sz = align256((size_t) impl->max_cols * kNFFDense * sizeof(float));
    const size_t dense_ffn_phase_bytes = 2u * dff_act_sz;

    const size_t sh_act_sz = align256((size_t) impl->max_cols * kNFFExp * sizeof(float));
    const size_t sh_out_sz = align256((size_t) impl->max_cols * kNE * sizeof(float));
    impl->moe_prefill_scratch_sz = moe_q8_prefill_scratch_bytes(impl->max_cols);
    impl->moe_decode_scratch_sz  = moe_q8_decode_scratch_bytes(kMaxVerify);
    const size_t moe_scratch_sz = std::max(impl->moe_prefill_scratch_sz, impl->moe_decode_scratch_sz);
    const size_t moe_ffn_phase_bytes = sh_act_sz + sh_act_sz + sh_out_sz + align256(moe_scratch_sz);

    const size_t phase_slab_bytes = std::max({attn_phase_bytes, dense_ffn_phase_bytes, moe_ffn_phase_bytes});
    if (!alloc_ws((void**) &impl->d_phase_slab, phase_slab_bytes, "d_phase_slab")) return nullptr;

    // Slice pointers inside phase slab.
    impl->d_q    = reinterpret_cast<float*>(impl->d_phase_slab);
    impl->d_k    = reinterpret_cast<float*>(impl->d_phase_slab + q_act_sz);
    impl->d_v    = reinterpret_cast<float*>(impl->d_phase_slab + q_act_sz + kv_act_sz);
    impl->d_gate = reinterpret_cast<float*>(impl->d_phase_slab + q_act_sz + 2u * kv_act_sz);
    impl->d_attn = reinterpret_cast<float*>(impl->d_phase_slab + 2u * q_act_sz + 2u * kv_act_sz);

    impl->d_ffn_g = reinterpret_cast<float*>(impl->d_phase_slab);
    impl->d_ffn_u = reinterpret_cast<float*>(impl->d_phase_slab + dff_act_sz);

    impl->d_sh_g        = reinterpret_cast<float*>(impl->d_phase_slab);
    impl->d_sh_u        = reinterpret_cast<float*>(impl->d_phase_slab + sh_act_sz);
    impl->d_shared_out  = reinterpret_cast<float*>(impl->d_phase_slab + 2u * sh_act_sz);
    impl->d_moe_scratch = impl->d_phase_slab + 2u * sh_act_sz + sh_out_sz;

    if (impl->spec_on) {
        const size_t tap_one = align256((size_t) impl->max_cols * kNE * sizeof(float));
        const size_t taps_total = (size_t) Mcpm5Dspark::kNumTaps * tap_one;
        if (!alloc_ws((void**) &impl->d_taps_slab, taps_total, "d_taps_slab")) return nullptr;
        for (int ti = 0; ti < Mcpm5Dspark::kNumTaps; ++ti) {
            impl->d_taps[ti] = reinterpret_cast<float*>(
                reinterpret_cast<uint8_t*>(impl->d_taps_slab) + (size_t) ti * tap_one);
            CK(cudaMemsetAsync(impl->d_taps[ti], 0, (size_t) kNE * sizeof(float), impl->stream));
        }
        // Warm up DSpark commit_context + draft_block kernels so cold module/JIT load never hits timed runs.
        const float* tp[Mcpm5Dspark::kNumTaps] = {
            impl->d_taps[0], impl->d_taps[1], impl->d_taps[2], impl->d_taps[3], impl->d_taps[4]};
        impl->dspark->commit_context(tp, 1, 0, impl->stream);
        int32_t warm_drafts[Mcpm5Dspark::kMaxDrafts] = {};
        float warm_confs[Mcpm5Dspark::kMaxDrafts] = {};
        impl->dspark->draft_block(0, 1, 1, impl->d_tok_embd_uva, impl->d_output_q8,
                                  warm_drafts, warm_confs, impl->stream);
        if (!try_cuda(cudaStreamSynchronize(impl->stream), "dspark warmup sync", err)) return nullptr;
        impl->dspark->reset();
    }

    if (!try_cuda(cudaHostAlloc((void**) &impl->h_step_args, sizeof(StepArgsPinned), cudaHostAllocDefault),
                  "h_step_args", err)) {
        return nullptr;
    }
    std::memset(impl->h_step_args, 0, sizeof(StepArgsPinned));

    // -----------------------------------------------------------------------------------------------------------
    // 6. Expert Placement (whole VRAM layers + 510 MiB staging/Prompt-Loan + permanent pool + pinned UVA layers)
    // -----------------------------------------------------------------------------------------------------------
    if (!try_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo post-ws", err)) return nullptr;
    size_t expert_budget = (free_b > kReserveBytes) ? (free_b - kReserveBytes) : 0;

    if (const char* cap_env = std::getenv("STRATA_MCPM5_EXPERT_VRAM_GIB")) {
        const double gib = std::strtod(cap_env, nullptr);
        if (gib > 0.0) {
            const size_t cap_b = (size_t) (gib * (double) (1ULL << 30));
            if (cap_b < expert_budget) {
                expert_budget = cap_b;
                std::fprintf(stderr, "mcpm5gpu: expert VRAM capped to %.2f GiB via STRATA_MCPM5_EXPERT_VRAM_GIB\n", gib);
            }
        }
    }

    const int n_moe = hp.n_layer - hp.n_layer_dense_lead;  // 27
    const size_t all_moe_bytes = (size_t) n_moe * impl->layer_exp_bytes;
    bool need_stage = false;
    if (expert_budget >= all_moe_bytes) {
        impl->n_vram_whole = n_moe;
        impl->n_pinned = 0;
        impl->pool_cap = 0;
    } else {
        size_t rem = expert_budget;
        if (rem >= impl->layer_exp_bytes) {
            need_stage = true;
            rem -= impl->layer_exp_bytes;
        }
        impl->n_vram_whole = std::min(n_moe - 1, (int) (rem / impl->layer_exp_bytes));
        rem -= (size_t) impl->n_vram_whole * impl->layer_exp_bytes;
        impl->n_pinned = n_moe - impl->n_vram_whole;
        impl->pool_cap = (int) (rem / impl->exp_bytes);
        // If only 1 pinned layer and staging exists, stage_dev holds all 160 experts via Prompt-Loan (pool not needed).
        if (impl->n_pinned == 1 && need_stage && !env_flag_on("STRATA_MCPM5_NO_PROMPT_LOAN")) {
            impl->pool_cap = 0;
        }
        impl->pool_cap = std::min(impl->pool_cap, impl->n_pinned * kNExp);
    }

    if (need_stage) {
        if (!try_cuda(cudaMalloc((void**) &impl->stage_dev, impl->layer_exp_bytes), "stage_dev", err)) return nullptr;
        impl->vram_stage = impl->layer_exp_bytes;
    }
    if (impl->pool_cap > 0) {
        const size_t pool_bytes = (size_t) impl->pool_cap * impl->exp_bytes;
        if (!try_cuda(cudaMalloc((void**) &impl->pool_dev, pool_bytes), "pool_dev", err)) return nullptr;
        impl->vram_pool = pool_bytes;
    }

    std::vector<Mcpm5ExpertCache::LayerDesc> pinned_descs;
    pinned_descs.reserve((size_t) impl->n_pinned);

    int moe_seen = 0;
    for (int l = 0; l < hp.n_layer; ++l) {
        const strata::mcpm5::Mcpm5Layer& HL = host.layers[(size_t) l];
        Impl::LayerGpu& DL = impl->layers[(size_t) l];
        if (!HL.is_moe) continue;

        const size_t g_all = (size_t) kNExp * impl->gate_slice;
        const size_t u_all = (size_t) kNExp * impl->up_slice;
        const size_t d_all = (size_t) kNExp * impl->down_slice;

        if (moe_seen < impl->n_vram_whole) {
            if (!try_cuda(cudaMalloc((void**) &DL.d_exps, impl->layer_exp_bytes), "d_exps", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.d_exps, HL.ffn_gate_exps.data, g_all, cudaMemcpyHostToDevice), "gate_exps", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.d_exps + g_all, HL.ffn_up_exps.data, u_all, cudaMemcpyHostToDevice), "up_exps", err)) return nullptr;
            if (!try_cuda(cudaMemcpy(DL.d_exps + g_all + u_all, HL.ffn_down_exps.data, d_all, cudaMemcpyHostToDevice), "down_exps", err)) return nullptr;
            DL.d_gate_exps = DL.d_exps;
            DL.d_up_exps   = DL.d_exps + g_all;
            DL.d_dn_exps   = DL.d_exps + g_all + u_all;
            DL.managed_idx = -1;
            impl->vram_experts += impl->layer_exp_bytes;
        } else {
            if (!try_cuda(cudaHostAlloc((void**) &DL.pinned_host, impl->layer_exp_bytes, cudaHostAllocMapped),
                          "pinned_exps", err)) {
                return nullptr;
            }
            if (!try_cuda(cudaHostGetDevicePointer((void**) &DL.pinned_uva, DL.pinned_host, 0),
                          "pinned_exps uva", err)) {
                return nullptr;
            }
            std::memcpy(DL.pinned_host, HL.ffn_gate_exps.data, g_all);
            std::memcpy(DL.pinned_host + g_all, HL.ffn_up_exps.data, u_all);
            std::memcpy(DL.pinned_host + g_all + u_all, HL.ffn_down_exps.data, d_all);

            DL.managed_idx = (int) impl->pinned_layers.size();
            impl->pinned_layers.push_back(l);
            pinned_descs.push_back(Mcpm5ExpertCache::LayerDesc{l, DL.pinned_host, DL.pinned_uva});
        }
        ++moe_seen;
    }

    if (impl->n_pinned > 0) {
        const size_t vids_bytes = (size_t) impl->n_pinned * kMaxVerify * kTopK * sizeof(int32_t);
        if (!alloc_ws((void**) &impl->d_verify_ids_all, vids_bytes, "d_verify_ids_all")) return nullptr;

        if (!impl->expert_cache.open(pinned_descs, impl->pool_dev, impl->pool_cap,
                                     impl->stage_dev, need_stage ? kNExp : 0,
                                     impl->gate_slice, impl->up_slice, impl->down_slice,
                                     n_moe, impl->n_vram_whole, impl->stream, err)) {
            return nullptr;
        }
        if (!try_cuda(cudaStreamSynchronize(impl->stream), "expert_cache open sync", err)) return nullptr;
    }

    const int decode_vram_exp = impl->n_vram_whole * kNExp + impl->expert_cache.pool_cap() + impl->expert_cache.loan_cap();
    const int total_exp = n_moe * kNExp;
    const double vram_total_gib = (double) (impl->vram_dense + impl->vram_kv + impl->vram_ws +
                                            impl->vram_dspark + impl->vram_experts + impl->vram_stage + impl->vram_pool) /
                                  (double) (1ULL << 30);
    std::fprintf(stderr,
                 "mcpm5gpu: ready (%.2f GiB VRAM: dense=%.2f kv=%.2f ws=%.2f dspark=%.2f exps=%.2f stage=%.2f pool=%.2f; "
                 "max_ctx=%d max_cols=%d | MoE %d/%d whole + %d pinned -> decode VRAM %d/%d experts [pool=%d loan=%d])\n",
                 vram_total_gib,
                 (double) impl->vram_dense / (double) (1ULL << 30),
                 (double) impl->vram_kv / (double) (1ULL << 30),
                 (double) impl->vram_ws / (double) (1ULL << 30),
                 (double) impl->vram_dspark / (double) (1ULL << 30),
                 (double) impl->vram_experts / (double) (1ULL << 30),
                 (double) impl->vram_stage / (double) (1ULL << 30),
                 (double) impl->vram_pool / (double) (1ULL << 30),
                 impl->max_context, impl->max_cols,
                 impl->n_vram_whole, n_moe, impl->n_pinned,
                 decode_vram_exp, total_exp,
                 impl->expert_cache.pool_cap(), impl->expert_cache.loan_cap());

    return std::unique_ptr<GpuModel>(new GpuModel(std::move(impl)));
}

void GpuModel::reset() {
    CK(cudaStreamSynchronize(impl_->stream));
    CK(cudaStreamSynchronize(impl_->copy_stream));
    impl_->copy_in_flight = false;
    impl_->pos = 0;
    if (impl_->dspark) impl_->dspark->reset();
    impl_->expert_cache.reset_stats(impl_->stream);
    impl_->spec_ema_match = 3.0f;
    impl_->spec_steps = 0;
    impl_->spec_drafted = 0;
    impl_->spec_accepted = 0;
    impl_->spec_draft_ms = 0.0;
    impl_->spec_verify_ms = 0.0;
    impl_->spec_commit_ms = 0.0;
    impl_->graph_replays = 0;
    impl_->eager_steps = 0;
}

void GpuModel::prefill(const int32_t* tokens, int n_tokens, float* logits_out) {
    if (n_tokens <= 0 || tokens == nullptr) return;
    if (n_tokens == 1) {
        impl_->step_internal(tokens[0], impl_->pos, logits_out, /*sync_argmax=*/false);
        return;
    }

    Impl& I = *impl_;
    I.expert_cache.begin_prefill(I.stream, I.staged_layer);

    // Upload all clamped prefill token IDs once upfront into dedicated `d_toks_prefill` (zero per-chunk H2D,
    // 100% immune to host overwrite races across multi-chunk prefill).
    std::vector<int32_t> clamped((size_t) n_tokens);
    for (int i = 0; i < n_tokens; ++i) clamped[(size_t) i] = I.clamp_tok(tokens[i]);
    const bool bulk_uploaded = (n_tokens <= I.d_toks_prefill_cap);
    if (bulk_uploaded) {
        CK(cudaMemcpyAsync(I.d_toks_prefill, clamped.data(), (size_t) n_tokens * sizeof(int32_t),
                           cudaMemcpyHostToDevice, I.stream));
    }

    for (int t0 = 0; t0 < n_tokens;) {
        const int rem = n_tokens - t0;
        const int sub = std::min(I.max_cols, rem);
        const bool last_chunk = (t0 + sub == n_tokens);
        const int pos0 = I.pos;

        if (sub == 1) {
            I.step_internal(clamped[(size_t) t0], pos0, last_chunk ? logits_out : nullptr, /*sync_argmax=*/false);
            t0 += 1;
            continue;
        }

        // Embed chunk rows from pinned host-mapped token_embd.weight.
        const int32_t* chunk_toks_dev = nullptr;
        if (bulk_uploaded) {
            chunk_toks_dev = I.d_toks_prefill + t0;
        } else {
            CK(cudaMemcpyAsync(I.d_toks_prefill, clamped.data() + t0, (size_t) sub * sizeof(int32_t),
                               cudaMemcpyHostToDevice, I.stream));
            chunk_toks_dev = I.d_toks_prefill;
        }
        embed_rows_q8_0(I.d_tok_embd_uva, chunk_toks_dev, I.d_cur, sub, kNE, I.stream);

        // Start overlapped copy_stream prefetch of first pinned layer AFTER embed_rows_q8_0.
        if (I.n_pinned > 0 && I.stage_dev != nullptr) {
            const int first_p = I.pinned_layers[0];
            if (I.staged_layer != first_p) {
                CK(cudaEventRecord(I.ev_consumed, I.stream));
                CK(cudaStreamWaitEvent(I.copy_stream, I.ev_consumed, 0));
                CK(cudaMemcpyAsync(I.stage_dev, I.layers[(size_t) first_p].pinned_host,
                                   I.layer_exp_bytes, cudaMemcpyHostToDevice, I.copy_stream));
                CK(cudaEventRecord(I.ev_copied, I.copy_stream));
                I.staged_layer = first_p;
                I.copy_in_flight = true;
            }
        }

        for (int l = 0; l < I.hp.n_layer; ++l) {
            const Impl::LayerGpu& L = I.layers[(size_t) l];

            // 1. Attention (direct Q8_0 INT8 TC GEMM + Causal GQA 16:1 FlashAttention-2 over Q8_0 KV)
            rmsnorm_quantize_q8_act(I.d_cur, L.attn_norm, I.hp.rms_eps, I.d_q8_act, sub, kNE, I.stream);
            const OutSeg qkvg_segs[4] = {
                {I.d_q,    0,                 kNQ},
                {I.d_k,    kNQ,               kNKV},
                {I.d_v,    kNQ + kNKV,        kNKV},
                {I.d_gate, kNQ + kNKV + kNKV, kNQ},
            };
            gemm_q8_0_multi(L.qkvg, I.d_q8_act, sub, kNQ + kNKV + kNKV + kNQ, kNE, qkvg_segs, 4, I.stream);
            neox_rope_kv_store_q8(I.d_q, I.d_k, I.d_v, I.k_cache[(size_t) l], I.v_cache[(size_t) l],
                                  sub, (int64_t) pos0, nullptr, I.hp.rope_theta, I.stream);
            mcpm5_attn_prompt_q8_tc(I.d_q, I.k_cache[(size_t) l], I.v_cache[(size_t) l],
                                    I.d_gate, I.d_attn, sub, (int64_t) pos0, I.stream);
            quantize_q8_act(I.d_attn, I.d_q8_act, sub, kNQ, I.stream);
            gemm_q8_0(L.wo, I.d_q8_act, I.d_norm, sub, kNE, kNQ, I.stream);
            add_inplace(I.d_cur, I.d_norm, sub * kNE, I.stream);

            // 2. FFN
            if (!L.is_moe) {
                rmsnorm_quantize_q8_act(I.d_cur, L.ffn_norm, I.hp.rms_eps, I.d_q8_act, sub, kNE, I.stream);
                const OutSeg gu_segs[2] = {
                    {I.d_ffn_g, 0,         kNFFDense},
                    {I.d_ffn_u, kNFFDense, kNFFDense},
                };
                gemm_q8_0_multi(L.ffn_gu, I.d_q8_act, sub, 2 * kNFFDense, kNE, gu_segs, 2, I.stream);
                swiglu_mul_q8_act(I.d_ffn_g, I.d_ffn_u, I.d_q8_act, sub, kNFFDense, I.stream);
                gemm_q8_0(L.ffn_down, I.d_q8_act, I.d_norm, sub, kNE, kNFFDense, I.stream);
                add_inplace(I.d_cur, I.d_norm, sub * kNE, I.stream);
            } else {
                rmsnorm_f32(I.d_cur, L.ffn_norm, I.d_norm, sub, kNE, I.hp.rms_eps, I.stream);
                router_sigmoid_topk16(I.d_norm, L.ffn_gate_inp, L.exp_probs_b, I.d_ids, I.d_wts,
                                      sub, kNExp, kTopK, I.hp.expert_weights_scale, I.hp.expert_weights_norm, I.stream);

                // Shared expert
                quantize_q8_act(I.d_norm, I.d_q8_act, sub, kNE, I.stream);
                const OutSeg sh_segs[2] = {
                    {I.d_sh_g, 0,       kNFFExp},
                    {I.d_sh_u, kNFFExp, kNFFExp},
                };
                gemm_q8_0_multi(L.sh_gu, I.d_q8_act, sub, 2 * kNFFExp, kNE, sh_segs, 2, I.stream);
                swiglu_mul_q8_act(I.d_sh_g, I.d_sh_u, I.d_q8_act, sub, kNFFExp, I.stream);
                gemm_q8_0(L.sh_down, I.d_q8_act, I.d_shared_out, sub, kNE, kNFFExp, I.stream);

                // Routed MoE
                if (L.managed_idx >= 0) {
                    // Accumulate prompt router heat for prefill-to-decode ExpertCache pre-warming.
                    verify_commit_hits(I.d_ids, I.expert_cache.hits_ptrs_dev() + L.managed_idx,
                                       1, sub, kTopK, I.stream, sub * kTopK);
                    I.expert_cache.mark_prefill_hits();

                    if (I.stage_dev != nullptr) {
                        if (I.copy_in_flight) {
                            CK(cudaStreamWaitEvent(I.stream, I.ev_copied, 0));
                            I.copy_in_flight = false;
                        }
                        const size_t g_all = (size_t) kNExp * I.gate_slice;
                        const size_t u_all = (size_t) kNExp * I.up_slice;
                        moe_q8_prefill_grouped(nullptr, I.stage_dev, I.gate_slice,
                                               nullptr, I.stage_dev + g_all, I.up_slice,
                                               nullptr, I.stage_dev + g_all + u_all, I.down_slice,
                                               I.d_ids, I.d_wts, I.d_norm,
                                               I.d_shared_out, I.d_cur, I.d_cur,
                                               I.d_moe_scratch, I.moe_prefill_scratch_sz,
                                               sub, I.stream);

                        // Immediately trigger overlapped prefetch of next pinned layer (0 host syncs!).
                        if (I.n_pinned >= 2) {
                            const int next_pi = L.managed_idx + 1;
                            int next_p = -1;
                            if (next_pi < I.n_pinned) {
                                next_p = I.pinned_layers[(size_t) next_pi];
                            } else if (!last_chunk && (n_tokens - (t0 + sub)) >= 2) {
                                next_p = I.pinned_layers[0];
                            }
                            if (next_p >= 0) {
                                CK(cudaEventRecord(I.ev_consumed, I.stream));
                                CK(cudaStreamWaitEvent(I.copy_stream, I.ev_consumed, 0));
                                CK(cudaMemcpyAsync(I.stage_dev, I.layers[(size_t) next_p].pinned_host,
                                                   I.layer_exp_bytes, cudaMemcpyHostToDevice, I.copy_stream));
                                CK(cudaEventRecord(I.ev_copied, I.copy_stream));
                                I.staged_layer = next_p;
                                I.copy_in_flight = true;
                            }
                        }
                    } else {
                        // Extreme low-VRAM fallback (no staging buffer): stream via pointer tables.
                        moe_q8_prefill_grouped(I.expert_cache.gate_ptrs(L.managed_idx), nullptr, 0,
                                               I.expert_cache.up_ptrs(L.managed_idx), nullptr, 0,
                                               I.expert_cache.dn_ptrs(L.managed_idx), nullptr, 0,
                                               I.d_ids, I.d_wts, I.d_norm,
                                               I.d_shared_out, I.d_cur, I.d_cur,
                                               I.d_moe_scratch, I.moe_prefill_scratch_sz,
                                               sub, I.stream);
                    }
                } else {
                    moe_q8_prefill_grouped(nullptr, L.d_gate_exps, I.gate_slice,
                                           nullptr, L.d_up_exps, I.up_slice,
                                           nullptr, L.d_dn_exps, I.down_slice,
                                           I.d_ids, I.d_wts, I.d_norm,
                                           I.d_shared_out, I.d_cur, I.d_cur,
                                           I.d_moe_scratch, I.moe_prefill_scratch_sz,
                                           sub, I.stream);
                }
            }

            // 3. DSpark tap capture
            if (I.spec_on) {
                const int ti = I.tap_slot_of_layer[l];
                if (ti >= 0) {
                    CK(cudaMemcpyAsync(I.d_taps[ti], I.d_cur, (size_t) sub * kNE * sizeof(float),
                                       cudaMemcpyDeviceToDevice, I.stream));
                }
            }
        }

        if (I.spec_on) {
            const float* tp[Mcpm5Dspark::kNumTaps] = {I.d_taps[0], I.d_taps[1], I.d_taps[2], I.d_taps[3], I.d_taps[4]};
            I.dspark->commit_context(tp, sub, pos0, I.stream);
        }

        if (last_chunk && logits_out != nullptr) {
            rmsnorm_f32_q8_1(I.d_cur + (size_t) (sub - 1) * kNE, I.d_output_norm, nullptr, I.d_q8_1,
                             1, kNE, I.hp.rms_eps, I.stream);
            gemv_q8_multi(I.d_output_q8, I.d_q8_1, I.d_logits, I.vocab, kNE, 1, I.stream);
            CK(cudaMemcpyAsync(logits_out, I.d_logits, (size_t) I.vocab * sizeof(float),
                               cudaMemcpyDeviceToHost, I.stream));
            CK(cudaStreamSynchronize(I.stream));
        }

        I.pos += sub;
        t0 += sub;
    }
}

void GpuModel::step(int32_t tok, int pos, float* logits_out) {
    impl_->step_internal(tok, pos, logits_out, /*sync_argmax=*/false);
}

int GpuModel::spec_step(int32_t tok, int pos, int32_t* out_tokens, int max_out, float* logits_out) {
    Impl& I = *impl_;
    if (out_tokens == nullptr || max_out <= 0) return 0;

    if (!I.spec_on || max_out <= 1) {
        out_tokens[0] = I.step_internal(tok, pos, logits_out, /*sync_argmax=*/true);
        return 1;
    }

    I.expert_cache.begin_decode(I.stream, I.staged_layer, I.copy_in_flight, I.ev_copied);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const int ds_max_drafts = I.dspark->sample_from_anchor()
                                  ? std::min(Mcpm5Dspark::kMaxDrafts, I.dspark->block_size())
                                  : std::min(Mcpm5Dspark::kMaxDrafts, I.dspark->block_size() - 1);
    int max_m = std::min({max_out, I.spec_max, ds_max_drafts + 1, std::max(1, I.max_context - pos)});

    // Preserve 100% 0-ULP bit-exactness across the n_splits=1 -> n_splits=2 boundary (pos=2048).
    if (pos < kFlashSplitKeys && pos + max_m > kFlashSplitKeys) {
        max_m = kFlashSplitKeys - pos;
    }
    // Never cross an ExpertCache rebalance window mid-verify.
    const int wlim = I.expert_cache.window_limit();
    if (wlim > 0 && wlim < max_m) max_m = wlim;

    if (max_m <= 1) {
        out_tokens[0] = I.step_internal(tok, pos, logits_out, /*sync_argmax=*/true);
        return 1;
    }

    const int max_k = max_m - 1;
    static const bool fixed_k = env_flag_on("STRATA_MCPM5_SPEC_FIXED");
    int K = max_k;
    if (!fixed_k && max_k >= 3) {
        const int adapt_k = (int) std::lround(I.spec_ema_match) + 1;
        K = std::max(2, std::min(max_k, adapt_k));
    }

    const int32_t anchor = I.clamp_tok(tok);
    int32_t h_drafts[Mcpm5Dspark::kMaxDrafts] = {};
    float h_confs[Mcpm5Dspark::kMaxDrafts] = {};
    I.dspark->draft_block(anchor, pos, K, I.d_tok_embd_uva, I.d_output_q8, h_drafts, h_confs, I.stream);
    const auto t1 = Clock::now();

    // Confidence early-exit truncation (0-ULP bit-exact; allows K_eff = 0 -> M = 1 graph when draft 0 is low-conf).
    static const float conf_thresh = []() -> float {
        const char* e = std::getenv("STRATA_MCPM5_CONF_THRESH");
        return (e != nullptr && e[0] != '\0') ? std::strtof(e, nullptr) : 0.25f;
    }();
    int K_eff = K;
    if (!fixed_k && conf_thresh > 0.0f && K > 0) {
        int keep = 0;
        for (int i = 0; i < K; ++i) {
            if (h_confs[i] < conf_thresh) break;
            keep = i + 1;
        }
        K_eff = keep;
    }
    const int M = K_eff + 1;
    const bool verify_mode = (M > 1);

    int32_t h_toks[kMaxVerify] = {};
    h_toks[0] = anchor;
    for (int i = 0; i < K_eff; ++i) h_toks[i + 1] = I.clamp_tok(h_drafts[i]);
    const int32_t h_pos0 = pos;
    CK(cudaMemcpyAsync(I.d_toks, h_toks, (size_t) M * sizeof(int32_t),
                       cudaMemcpyHostToDevice, I.stream));
    CK(cudaMemcpyAsync(I.d_pos0, &h_pos0, sizeof(int32_t), cudaMemcpyHostToDevice, I.stream));

    const int bucket = bucket_index_for((int64_t) pos + M);
    I.run_decode_verify(M, bucket, verify_mode);

    CK(cudaMemcpyAsync(I.h_step_args->argmax, I.d_argmax, (size_t) M * sizeof(int32_t),
                       cudaMemcpyDeviceToHost, I.stream));
    CK(cudaStreamSynchronize(I.stream));
    const auto t2 = Clock::now();

    // Exact greedy verification loop (accepts matching prefix + 1 bonus token on full match; K_eff == 0 commits 1).
    int a = 0;
    if (K_eff == 0) {
        out_tokens[a++] = I.h_step_args->argmax[0];
    } else {
        for (int i = 0; i < K_eff; ++i) {
            out_tokens[a++] = I.h_step_args->argmax[i];
            if (I.h_step_args->argmax[i] != h_drafts[i]) break;
        }
        if (a == K_eff && I.h_step_args->argmax[K_eff - 1] == h_drafts[K_eff - 1]) {
            out_tokens[a++] = I.h_step_args->argmax[K_eff];
        }
    }
    const int m_match = a - 1;

    static const bool dbg_spec = env_flag_on("STRATA_MCPM5_DSPARK_DEBUG");
    if (dbg_spec && I.spec_steps < 6) {
        std::fprintf(stderr, "mcpm5gpu DSPARK_DBG step=%llu pos=%d anchor=%d match=%d/%d (K=%d) | draft=[",
                     (unsigned long long) I.spec_steps, pos, anchor, m_match, K_eff, K);
        for (int i = 0; i < K_eff; ++i) std::fprintf(stderr, "%d(%.2f)%s", h_drafts[i], h_confs[i], i + 1 < K_eff ? "," : "");
        std::fprintf(stderr, "] target=[");
        for (int i = 0; i < M; ++i) std::fprintf(stderr, "%d%s", I.h_step_args->argmax[i], i + 1 < M ? "," : "");
        std::fprintf(stderr, "]\n");
    }

    if (logits_out != nullptr) {
        CK(cudaMemcpyAsync(logits_out, I.d_logits + (size_t) (a - 1) * (size_t) I.vocab,
                           (size_t) I.vocab * sizeof(float), cudaMemcpyDeviceToHost, I.stream));
    }

    // Commit ONLY the `a` accepted tokens to ExpertCache hits (M=1 decode graph already counted its 1 token) and DSpark KV.
    if (verify_mode && I.expert_cache.n_managed() > 0) {
        verify_commit_hits(I.d_verify_ids_all, I.expert_cache.hits_ptrs_dev(),
                           I.expert_cache.n_managed(), a, kTopK, I.stream, kMaxVerify * kTopK);
    }
    const float* tp[Mcpm5Dspark::kNumTaps] = {I.d_taps[0], I.d_taps[1], I.d_taps[2], I.d_taps[3], I.d_taps[4]};
    I.dspark->commit_context(tp, a, pos, I.stream);
    I.expert_cache.on_committed_tokens(a, I.stream);
    if (logits_out != nullptr) {
        CK(cudaStreamSynchronize(I.stream));
    }
    I.pos = pos + a;
    const auto t3 = Clock::now();

    ++I.spec_steps;
    I.spec_drafted += (uint64_t) K_eff;
    I.spec_accepted += (uint64_t) a;
    I.spec_ema_match = 0.75f * I.spec_ema_match + 0.25f * (float) m_match;
    I.spec_draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    I.spec_verify_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    I.spec_commit_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    return a;
}

bool GpuModel::spec_active() const {
    return impl_->spec_on;
}

int GpuModel::vocab_size() const {
    return impl_->vocab;
}

void GpuModel::print_stats() const {
    Impl& I = *impl_;
    I.expert_cache.print_stats(I.stream);
    std::fprintf(stderr,
                 "mcpm5gpu GRAPH: captures=%llu replays=%llu eager=%llu%s\n",
                 (unsigned long long) I.graph_captures,
                 (unsigned long long) I.graph_replays,
                 (unsigned long long) I.eager_steps,
                 I.no_graph ? " (STRATA_MCPM5_NO_GRAPH=1)" : "");
    if (I.spec_on && I.spec_steps > 0) {
        const double steps = (double) I.spec_steps;
        const double mean_acc = (double) I.spec_accepted / steps;
        const double acc_rate =
            I.spec_drafted > 0 ? (100.0 * (double) (I.spec_accepted - I.spec_steps) / (double) I.spec_drafted) : 0.0;
        const double total_ms = I.spec_draft_ms + I.spec_verify_ms + I.spec_commit_ms;
        std::fprintf(stderr,
                     "mcpm5gpu DSPARK: %llu verify steps, %llu drafted, %llu accepted (%.2f tok/step, %.1f%% draft accept); "
                     "draft %.2f ms + verify %.2f ms + commit %.2f ms = %.2f ms/step (%.1f eff tok/s)\n",
                     (unsigned long long) I.spec_steps, (unsigned long long) I.spec_drafted,
                     (unsigned long long) I.spec_accepted, mean_acc, acc_rate,
                     I.spec_draft_ms / steps, I.spec_verify_ms / steps, I.spec_commit_ms / steps,
                     total_ms / steps, total_ms > 1e-6 ? (1000.0 * (double) I.spec_accepted / total_ms) : 0.0);
    }
}

}  // namespace strata::mcpm5gpu
