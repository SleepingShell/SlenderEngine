// MR-7c P8 Step 4: Per-expert hot/cold VRAM cache + Prompt Loan + Placement Invariant (`window_limit`).

#include "ink2_expert_cache.hpp"
#include "ink2_kernels.hpp"
#include "memory/detail.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::ink2gpu {

bool ExpertCache::open(const ResidencyMap& res, void* stream) {
    close();
    res_ = &res;
    layers_.resize((size_t) NPHYS);
    managed_phys_.clear();
    total_managed_experts_ = 0;
    expert_bytes_ = res.nvfp4_expert_bytes();
    pool_cap_ = res.pool_slots();
    loan_allowed_ = [] {
        const char* e = std::getenv("STRATA_INK2_NO_PROMPT_LOAN");
        return !(e != nullptr && e[0] == '1');
    }();
    loan_cap_ = loan_allowed_ ? res.loan_slots_cap() : 0;

    for (int phys : res.pinned_layers()) {
        const LayerExperts& L = res.layer(phys);
        if (L.where != Residency::Pinned || L.gu_type != 40 || L.dn_type != 40 ||
            L.host == nullptr || L.devmap == nullptr) {
            continue;
        }
        ManagedLayer& M = layers_[(size_t) phys];
        M.managed = true;
        M.phys = phys;
        M.visits = (phys >= CORE0 && phys < CORE1) ? 3 : 1;
        M.gu_e = L.gu_bytes / (size_t) NEXP;
        M.dn_e = L.dn_bytes / (size_t) NEXP;
        M.host_gu = L.host;
        M.host_dn = L.host + L.gu_bytes;
        M.devmap_gu = L.devmap;
        M.devmap_dn = L.devmap + L.gu_bytes;
        if (expert_bytes_ == 0) expert_bytes_ = M.gu_e + M.dn_e;

        CK(cudaMalloc((void**) &M.d_gu_ptrs, sizeof(const uint8_t*) * (size_t) NEXP));
        CK(cudaMalloc((void**) &M.d_dn_ptrs, sizeof(const uint8_t*) * (size_t) NEXP));
        CK(cudaMalloc((void**) &M.d_hits, sizeof(uint32_t) * (size_t) NEXP));
        CK(cudaMemsetAsync(M.d_hits, 0, sizeof(uint32_t) * (size_t) NEXP, (cudaStream_t) stream));

        M.h_gu_ptrs.resize((size_t) NEXP);
        M.h_dn_ptrs.resize((size_t) NEXP);
        M.slot_of.assign((size_t) NEXP, -1);
        M.heat.resize((size_t) NEXP);
        for (int e = 0; e < NEXP; ++e) {
            M.h_gu_ptrs[(size_t) e] = M.devmap_gu + (size_t) e * M.gu_e;
            M.h_dn_ptrs[(size_t) e] = M.devmap_dn + (size_t) e * M.dn_e;
            // Deterministic initial tie-breaker so startup fill is 100% reproducible.
            M.heat[(size_t) e] = 1e-4f * (float) (NEXP - e) / (float) NEXP;
        }
        M.dirty_ptrs = true;
        managed_phys_.push_back(phys);
        total_managed_experts_ += NEXP;
    }

    if (managed_phys_.empty()) return true;

    // Clamp slot counts to the actual number of managed cold experts (no wasted slots).
    if (pool_cap_ > total_managed_experts_) pool_cap_ = total_managed_experts_;
    if (pool_cap_ + loan_cap_ > total_managed_experts_) loan_cap_ = std::max(0, total_managed_experts_ - pool_cap_);
    all_fit_on_loan_ = (pool_cap_ + loan_cap_ >= total_managed_experts_);

    slots_.assign((size_t) (pool_cap_ + loan_cap_), SlotOwner{});
    for (int s = 0; s < loan_cap_; ++s) slots_[(size_t) (pool_cap_ + s)].is_loan = true;

    // Populate permanent pool slots immediately; Prompt Loan activates in `begin_decode()`.
    loan_active_ = false;
    if (pool_cap_ > 0) fill_or_rebalance(stream, pool_cap_);
    else sync_ptrs(stream);

    const int whole_vram_exp = (int) res.vram_layers().size() * NEXP;
    const int decode_vram_exp = whole_vram_exp + pool_cap_ + loan_cap_;
    const int decode_cold_exp = NPHYS * NEXP - decode_vram_exp;
    std::fprintf(stderr,
                 "ink2gpu: P8 expert cache: %d/%d experts in VRAM during decode "
                 "(whole=%d, pool=%d, prompt_loan=%d, cold_uva=%d; window_limit=%d)\n",
                 decode_vram_exp, NPHYS * NEXP, whole_vram_exp, pool_cap_, loan_cap_, decode_cold_exp,
                 all_fit_on_loan_ ? 1024 : kRebalancePeriod);
    return true;
}

void ExpertCache::close() {
    for (ManagedLayer& M : layers_) {
        if (M.d_gu_ptrs) cudaFree(M.d_gu_ptrs);
        if (M.d_dn_ptrs) cudaFree(M.d_dn_ptrs);
        if (M.d_hits) cudaFree(M.d_hits);
        M = ManagedLayer{};
    }
    layers_.clear();
    managed_phys_.clear();
    slots_.clear();
    res_ = nullptr;
    pool_cap_ = loan_cap_ = 0;
    loan_active_ = false;
    all_fit_on_loan_ = false;
    total_managed_experts_ = active_vram_slots_ = active_pool_slots_ = active_loan_slots_ = 0;
    committed_tokens_ = 0;
    total_lookups_ = vram_hits_ = total_promotions_ = 0;
}

bool ExpertCache::covers_all_pinned(const ResidencyMap& res) const {
    for (int phys : res.pinned_layers()) {
        if (!has_layer(phys)) return false;
    }
    return true;
}

uint8_t* ExpertCache::slot_addr(int slot_idx) const {
    if (slot_idx < 0 || res_ == nullptr) return nullptr;
    if (slot_idx < pool_cap_) return res_->pool_dev() + (size_t) slot_idx * expert_bytes_;
    return res_->loan_slot_ptr(slot_idx - pool_cap_);
}

void ExpertCache::sync_ptrs(void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    for (int phys : managed_phys_) {
        ManagedLayer& M = layers_[(size_t) phys];
        if (!M.dirty_ptrs) continue;
        CK(cudaMemcpyAsync(M.d_gu_ptrs, M.h_gu_ptrs.data(), sizeof(const uint8_t*) * (size_t) NEXP,
                           cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(M.d_dn_ptrs, M.h_dn_ptrs.data(), sizeof(const uint8_t*) * (size_t) NEXP,
                           cudaMemcpyHostToDevice, s));
        M.dirty_ptrs = false;
    }
}

void ExpertCache::harvest_hits(void* stream, bool update_heat) {
    if (managed_phys_.empty()) return;
    cudaStream_t s = (cudaStream_t) stream;
    std::vector<uint32_t> h_hits((size_t) NEXP);
    constexpr float kDecay = 0.9375f;  // exponential decay per rebalance window
    for (int phys : managed_phys_) {
        ManagedLayer& M = layers_[(size_t) phys];
        CK(cudaMemcpyAsync(h_hits.data(), M.d_hits, sizeof(uint32_t) * (size_t) NEXP, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaMemsetAsync(M.d_hits, 0, sizeof(uint32_t) * (size_t) NEXP, s));
        const float inv_visits = 1.0f / (float) M.visits;
        for (int e = 0; e < NEXP; ++e) {
            const uint32_t c = h_hits[(size_t) e];
            total_lookups_ += c;
            if (M.slot_of[(size_t) e] >= 0) vram_hits_ += c;
            if (update_heat) {
                // Basalt copy_heat rule: decayed per-token lookups discounted by layer visits
                M.heat[(size_t) e] = M.heat[(size_t) e] * kDecay + (float) c * inv_visits;
            }
        }
    }
}

void ExpertCache::fill_or_rebalance(void* stream, int max_promotions) {
    if (managed_phys_.empty()) return;
    const int avail_slots = pool_cap_ + (loan_active_ ? loan_cap_ : 0);
    if (avail_slots <= 0) {
        sync_ptrs(stream);
        return;
    }
    cudaStream_t s = (cudaStream_t) stream;

    struct Cand {
        int phys;
        int expert;
        float heat;
        bool in_vram;
    };
    std::vector<Cand> cands;
    cands.reserve((size_t) total_managed_experts_);
    for (int phys : managed_phys_) {
        const ManagedLayer& M = layers_[(size_t) phys];
        for (int e = 0; e < NEXP; ++e) {
            cands.push_back(Cand{phys, e, M.heat[(size_t) e], M.slot_of[(size_t) e] >= 0});
        }
    }
    // Sort descending by heat (stable tie-breaker on phys, expert for determinism)
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.heat != b.heat) return a.heat > b.heat;
        if (a.phys != b.phys) return a.phys < b.phys;
        return a.expert < b.expert;
    });

    // Collect free slots first (empty slots within [0 .. avail_slots))
    std::vector<int> free_slots;
    for (int i = 0; i < avail_slots; ++i) {
        if (slots_[(size_t) i].phys < 0) free_slots.push_back(i);
    }

    int promoted = 0;
    // 1. Fill any free slots with top-ranked cold experts (no eviction needed)
    for (const Cand& c : cands) {
        if (free_slots.empty() || promoted >= max_promotions) break;
        if (c.in_vram) continue;
        const int slot = free_slots.back();
        free_slots.pop_back();

        ManagedLayer& M = layers_[(size_t) c.phys];
        uint8_t* dst = slot_addr(slot);
        CK(cudaMemcpyAsync(dst, M.host_gu + (size_t) c.expert * M.gu_e, M.gu_e, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(dst + M.gu_e, M.host_dn + (size_t) c.expert * M.dn_e, M.dn_e, cudaMemcpyHostToDevice, s));
        M.h_gu_ptrs[(size_t) c.expert] = dst;
        M.h_dn_ptrs[(size_t) c.expert] = dst + M.gu_e;
        M.slot_of[(size_t) c.expert] = slot;
        M.dirty_ptrs = true;
        slots_[(size_t) slot].phys = c.phys;
        slots_[(size_t) slot].expert = c.expert;
        ++promoted;
        ++total_promotions_;
    }

    // 2. If all slots are full and we still have promotion budget, swap coldest resident with hottest cold
    //    only when the cold candidate beats the resident by >= 10% hysteresis (prevents thrashing).
    if (free_slots.empty() && promoted < max_promotions && avail_slots < total_managed_experts_) {
        // Gather resident slots sorted ascending by heat
        std::vector<int> res_slots;
        res_slots.reserve((size_t) avail_slots);
        for (int i = 0; i < avail_slots; ++i) {
            if (slots_[(size_t) i].phys >= 0) res_slots.push_back(i);
        }
        auto slot_heat = [&](int sl) -> float {
            const SlotOwner& so = slots_[(size_t) sl];
            return layers_[(size_t) so.phys].heat[(size_t) so.expert];
        };
        std::sort(res_slots.begin(), res_slots.end(), [&](int a, int b) { return slot_heat(a) < slot_heat(b); });

        size_t vic_i = 0;
        for (const Cand& c : cands) {
            if (promoted >= max_promotions || vic_i >= res_slots.size()) break;
            ManagedLayer& M = layers_[(size_t) c.phys];
            if (M.slot_of[(size_t) c.expert] >= 0) continue;
            const int vic_slot = res_slots[vic_i];
            const float vh = slot_heat(vic_slot);
            if (c.heat <= vh * 1.10f + 1e-6f) break;  // sorted descending, so no further candidate beats hysteresis
            ++vic_i;

            // Evict victim back to UVA devmap
            const SlotOwner old = slots_[(size_t) vic_slot];
            ManagedLayer& Mold = layers_[(size_t) old.phys];
            Mold.h_gu_ptrs[(size_t) old.expert] = Mold.devmap_gu + (size_t) old.expert * Mold.gu_e;
            Mold.h_dn_ptrs[(size_t) old.expert] = Mold.devmap_dn + (size_t) old.expert * Mold.dn_e;
            Mold.slot_of[(size_t) old.expert] = -1;
            Mold.dirty_ptrs = true;

            // Promote hot candidate into vic_slot
            uint8_t* dst = slot_addr(vic_slot);
            CK(cudaMemcpyAsync(dst, M.host_gu + (size_t) c.expert * M.gu_e, M.gu_e, cudaMemcpyHostToDevice, s));
            CK(cudaMemcpyAsync(dst + M.gu_e, M.host_dn + (size_t) c.expert * M.dn_e, M.dn_e, cudaMemcpyHostToDevice, s));
            M.h_gu_ptrs[(size_t) c.expert] = dst;
            M.h_dn_ptrs[(size_t) c.expert] = dst + M.gu_e;
            M.slot_of[(size_t) c.expert] = vic_slot;
            M.dirty_ptrs = true;
            slots_[(size_t) vic_slot].phys = c.phys;
            slots_[(size_t) vic_slot].expert = c.expert;
            ++promoted;
            ++total_promotions_;
        }
    }

    active_pool_slots_ = 0;
    active_loan_slots_ = 0;
    for (int i = 0; i < avail_slots; ++i) {
        if (slots_[(size_t) i].phys >= 0) {
            if (i < pool_cap_) ++active_pool_slots_;
            else ++active_loan_slots_;
        }
    }
    active_vram_slots_ = active_pool_slots_ + active_loan_slots_;
    sync_ptrs(stream);
}

void ExpertCache::begin_decode(void* stream) {
    if (managed_phys_.empty()) return;
    if (!loan_active_ && loan_cap_ > 0) {
        loan_active_ = true;
        // Fill ALL Prompt Loan slots on entry to decode (on 16 GB 5060 Ti this uploads the entire 1 pinned layer
        // = 128 experts into stage_[0..1] once, achieving 100.0% VRAM residency for the whole decode!).
        fill_or_rebalance(stream, loan_cap_);
    }
}

void ExpertCache::begin_prefill(void* stream) {
    if (managed_phys_.empty() || !loan_active_) return;
    // Harvest decode hits before reclaiming Prompt Loan slots.
    harvest_hits(stream, /*update_heat=*/true);
    for (int i = pool_cap_; i < pool_cap_ + loan_cap_; ++i) {
        SlotOwner& so = slots_[(size_t) i];
        if (so.phys >= 0) {
            ManagedLayer& M = layers_[(size_t) so.phys];
            M.h_gu_ptrs[(size_t) so.expert] = M.devmap_gu + (size_t) so.expert * M.gu_e;
            M.h_dn_ptrs[(size_t) so.expert] = M.devmap_dn + (size_t) so.expert * M.dn_e;
            M.slot_of[(size_t) so.expert] = -1;
            M.dirty_ptrs = true;
            so.phys = -1;
            so.expert = -1;
        }
    }
    loan_active_ = false;
    active_loan_slots_ = 0;
    active_vram_slots_ = active_pool_slots_;
    sync_ptrs(stream);
}

int ExpertCache::window_limit() const {
    if (managed_phys_.empty() || (loan_active_ && all_fit_on_loan_)) return 1024;
    const int rem = kRebalancePeriod - (committed_tokens_ % kRebalancePeriod);
    return rem > 0 ? rem : kRebalancePeriod;
}

void ExpertCache::on_committed_tokens(int n_committed, void* stream) {
    if (managed_phys_.empty() || n_committed <= 0) return;
    const int prev_bucket = committed_tokens_ / kRebalancePeriod;
    committed_tokens_ += n_committed;
    const int next_bucket = committed_tokens_ / kRebalancePeriod;
    if (next_bucket == prev_bucket) return;

    // If all managed experts already fit in VRAM (pool + loan), never sync or rebalance mid-generation!
    if (loan_active_ && all_fit_on_loan_) return;

    // Rebalance at window boundary (strictly between committed windows -> placement invariant preserved!).
    harvest_hits(stream, /*update_heat=*/true);
    fill_or_rebalance(stream, /*max_promotions=*/8);
}

void ExpertCache::reset_stats(void* stream) {
    if (managed_phys_.empty()) return;
    cudaStream_t s = (cudaStream_t) stream;
    for (int phys : managed_phys_) {
        CK(cudaMemsetAsync(layers_[(size_t) phys].d_hits, 0, sizeof(uint32_t) * (size_t) NEXP, s));
    }
    committed_tokens_ = 0;
    total_lookups_ = 0;
    vram_hits_ = 0;
    total_promotions_ = 0;
}

void ExpertCache::print_stats(const ResidencyMap& res, void* stream) {
    if (managed_phys_.empty()) return;
    harvest_hits(stream, /*update_heat=*/false);
    const int whole_vram = (int) res.vram_layers().size() * NEXP;
    const int hot_vram = whole_vram + active_pool_slots_ + active_loan_slots_;
    const int cold_uva = NPHYS * NEXP - hot_vram;
    const double outer_hit_pct = total_lookups_ > 0 ? (100.0 * (double) vram_hits_ / (double) total_lookups_) : 100.0;
    // Overall 48-slot decode hit rate: resident visits (48 - managed_phys_.size()) are 100% VRAM hits.
    const double managed_visits = (double) managed_phys_.size();
    const double resident_visits = (double) NLOG - managed_visits;
    const double overall_hit_pct =
        total_lookups_ > 0
            ? (100.0 * (resident_visits * (double) total_lookups_ / std::max(managed_visits, 1.0) + (double) vram_hits_) /
               ((double) NLOG * (double) total_lookups_ / std::max(managed_visits, 1.0)))
            : 100.0;
    std::fprintf(stderr,
                 "ink2gpu CACHE: resident=%d (whole=%d pool=%d loan=%d) spilled=%d | "
                 "outer_hit=%.2f%% (%llu/%llu) overall_48L_hit=%.2f%% promotions=%llu\n",
                 hot_vram, whole_vram, active_pool_slots_, active_loan_slots_, cold_uva,
                 outer_hit_pct, (unsigned long long) vram_hits_, (unsigned long long) total_lookups_,
                 overall_hit_pct, (unsigned long long) total_promotions_);
}

}  // namespace strata::ink2gpu
