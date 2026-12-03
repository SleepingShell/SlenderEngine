#pragma once
// MR-7c P8 Step 4: Per-expert hot/cold VRAM cache + Prompt Loan + Placement Invariant (`window_limit`).
//
// Manages outer-layer NVFP4 experts that did not fit as whole layers in VRAM:
//   * Permanent VRAM cache pool (`res.pool_dev()`, `res.pool_slots()` slots from sub-layer VRAM slack).
//   * Prompt Loan (`res.stage(0..1)`, `res.loan_slots_cap()` extra slots lent to decode when prefill is idle,
//     cleanly reclaimed before any prefill chunk that needs staging).
//   * Cold experts remain in UVA mapped pinned host RAM (`L.devmap`), accessed via per-layer device pointer
//     tables `d_gu_ptrs[128]` / `d_dn_ptrs[128]` so ALL 24 layers stay inside ONE single decode CUDA graph
//     without host round-trips AND without recapturing the graph when placement updates between windows!
//   * Heat ranking: decayed per-token lookups discounted by layer visits (`heat = heat * decay + hits / visits`),
//     updated ONLY on committed tokens (never on rejected drafts) and NEVER mid-window (`window_limit()`).

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ink2_residency.hpp"

namespace strata::ink2gpu {

class ExpertCache {
public:
    bool open(const ResidencyMap& res, void* stream);
    void close();

    /// True if `phys` is a pinned NVFP4 outer layer managed by this cache (has device `gu_ptrs`/`dn_ptrs`).
    bool has_layer(int phys) const {
        return phys >= 0 && phys < (int) layers_.size() && layers_[(size_t) phys].managed;
    }

    /// True if every pinned layer in `res` is covered by this cache (meaning the entire 48-slot decode step
    /// + head can run inside ONE single CUDA graph with zero host round-trips!).
    bool covers_all_pinned(const ResidencyMap& res) const;

    /// Activate Prompt Loan (lend decode-idle staging buffers to top-ranked cold outer experts).
    /// Safe to call before every decode step (no-op if already active).
    void begin_decode(void* stream);

    /// Reclaim Prompt Loan before a prefill chunk that may use `res.stage(0..1)`.
    /// Permanent pool slots remain hot in VRAM untouched.
    void begin_prefill(void* stream);

    /// Placement invariant: max tokens allowed in the next decode/verify window before a rebalance boundary.
    /// A decode or speculative-verify window must not cross `window_limit()`.
    int window_limit() const;

    /// Called strictly AFTER a window commits `n_committed` accepted tokens (never on rejected drafts,
    /// never mid-window). Harvests hit counters and rebalances cold/warm slots at window boundaries.
    void on_committed_tokens(int n_committed, void* stream);

    /// Device pointer arrays for layer `phys` (128 entries each; nullptr if not managed).
    const uint8_t* const* gu_ptrs(int phys) const { return has_layer(phys) ? layers_[(size_t) phys].d_gu_ptrs : nullptr; }
    const uint8_t* const* dn_ptrs(int phys) const { return has_layer(phys) ? layers_[(size_t) phys].d_dn_ptrs : nullptr; }
    uint32_t* hits_dev(int phys) const { return has_layer(phys) ? layers_[(size_t) phys].d_hits : nullptr; }

    /// Harvest any pending device hit counters and print resident/pool/loan/spilled counts & cache hit rate.
    void print_stats(const ResidencyMap& res, void* stream);

    /// Reset dynamic counters (for `--bench` reset_state between runs).
    void reset_stats(void* stream);

    int managed_experts_total() const { return total_managed_experts_; }
    int active_vram_slots() const { return active_vram_slots_; }
    int active_loan_slots() const { return active_loan_slots_; }
    int active_pool_slots() const { return active_pool_slots_; }
    bool loan_active() const { return loan_active_; }

private:
    struct SlotOwner {
        int phys = -1;
        int expert = -1;
        bool is_loan = false;
    };

    struct ManagedLayer {
        bool managed = false;
        int phys = -1;
        int visits = 1;  // 1 for outer layers, 3 for loop core (loop core is always whole-resident)
        size_t gu_e = 0, dn_e = 0;
        const uint8_t* host_gu = nullptr;
        const uint8_t* host_dn = nullptr;
        const uint8_t* devmap_gu = nullptr;
        const uint8_t* devmap_dn = nullptr;

        const uint8_t** d_gu_ptrs = nullptr;
        const uint8_t** d_dn_ptrs = nullptr;
        uint32_t* d_hits = nullptr;

        std::vector<const uint8_t*> h_gu_ptrs;
        std::vector<const uint8_t*> h_dn_ptrs;
        std::vector<int> slot_of;     // -1 = cold (UVA), >= 0 = index into `slots_`
        std::vector<float> heat;
        bool dirty_ptrs = false;
    };

    uint8_t* slot_addr(int slot_idx) const;
    void sync_ptrs(void* stream);
    void harvest_hits(void* stream, bool update_heat);
    void fill_or_rebalance(void* stream, int max_promotions);

    const ResidencyMap* res_ = nullptr;
    std::vector<ManagedLayer> layers_;
    std::vector<int> managed_phys_;
    std::vector<SlotOwner> slots_;  // [0 .. pool_cap-1] permanent pool; [pool_cap .. pool_cap+loan_cap-1] Prompt Loan

    int pool_cap_ = 0;
    int loan_cap_ = 0;
    size_t expert_bytes_ = 0;
    bool loan_allowed_ = true;
    bool loan_active_ = false;
    bool all_fit_on_loan_ = false;
    int total_managed_experts_ = 0;
    int active_vram_slots_ = 0;
    int active_pool_slots_ = 0;
    int active_loan_slots_ = 0;

    int committed_tokens_ = 0;
    static constexpr int kRebalancePeriod = 16;
    uint64_t total_lookups_ = 0;
    uint64_t vram_hits_ = 0;
    uint64_t total_promotions_ = 0;
};

}  // namespace strata::ink2gpu
