// src/models/inkling2/ink2_residency.hpp - where Inkling 2's experts live (MR-7b).
//
// 13,385.25 MiB of experts do not fit a 12 GB card, so the placement is a policy, not an accident:
//
//   * **The loop core (physical layers 6..17) is 100 % VRAM-resident and never moves.**  That is 6,561.00 MiB, the
//     36 of 48 logical slots every token walks three times.  Nothing in this file can evict it.
//   * **Outer layers are pinned in priority order L20, L21, L22, L23, L0..L5, L18, L19**, each one whole or not at
//     all, into whatever VRAM is left after the dense weights, the state, the workspace and the permanent staging
//     buffer.  L20/L21 go first because their Q5_K/Q5_0 experts have no fast CPU dot (`kq256_supported` covers 12/7/8,
//     the IQ paths 16..23), so spilling them costs the most.
//   * **The rest live in one pinned host arena** (`cudaHostAllocMapped | cudaHostAllocPortable`), sized once at open.
//     A spilled expert is read from there: by the CPU expert kernels (decode) or by the streaming copies (prefill).
//   * **The staging buffer is permanent.**  Two buffers, each as large as the largest layer pair (668.25 MiB for L20-21),
//     allocated at open and never freed.  Prefill double-buffers the spilled layers through them; decode never touches
//     them.  Nothing in a prefill or a decode frees a resident layer, so there is no release/re-upload churn and no
//     allocator churn for the graph to trip over.
//
// The budget is measured, not assumed: `cudaMemGetInfo` at open, minus the reserve and the context, minus everything
// this file has already committed.  Every number the plan quotes is reported by `report()` so a run can be checked
// against it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata {
class GgufModel;
}

namespace strata::ink2gpu {

/// Where one physical layer's expert pair lives.
enum class Residency : int {
    Vram = 0,       ///< resident: one device buffer, both tensors
    Pinned = 1,     ///< the pinned arena: read by the CPU (decode) or copied to the staging buffer (prefill)
    Missing = 2,    ///< the file has no expert tensors for this layer (never happens in this model)
};

/// One physical layer's experts.
struct LayerExperts {
    Residency where = Residency::Missing;
    void* dev = nullptr;          ///< VRAM base (gu at 0, dn at gu_bytes) when `where == Vram`
    const uint8_t* host = nullptr;  ///< the pinned base as the CPU sees it
    const uint8_t* devmap = nullptr;   ///< the same memory as the GPU sees it (UVA alias), for the kernels
    int gu_type = 0, dn_type = 0;
    int gu_out = 0, dn_out = 0;   ///< rows of ONE EXPERT's gate/up (2 x NFF) and down (NE) matrices
    size_t gu_bytes = 0, dn_bytes = 0;
    size_t row_gu = 0, row_dn = 0;
    /// NVFP4's per-expert {s_gate, s_up, s_dn} from `ffn_gate_up_exps.scale` / `ffn_down_exps.scale` (null when the
    /// layer has none: L20..L23).  Device pointers for a resident layer, host pointers for a pinned one.
    const float* s_gu = nullptr;
    const float* s_dn = nullptr;
    bool s_dev = false;           ///< the scales above are device pointers
};

/// The staging buffers' size: two buffers of `kStageMiB` each, for a sub-batch of experts (the plan's 2 x 280-300 MiB
/// for 64-expert sub-batches).  A whole layer pair (546-668 MiB) is *not* staged: a prefill copies the experts it needs
/// into these in sub-batches, which is what keeps the buffer small enough to reserve permanently.
constexpr size_t kStageMiB = 288;

/// The placement, and the buffers it needs.
class ResidencyMap {
public:
    /// Plan and allocate.  `gm` is the loaded file; `room` is the VRAM budget this module may use for experts and the
    /// staging buffers together (already net of the dense weights, the 48 slots' state, the workspace and the reserve).
    /// Returns false with `why` when the pinned arena cannot be taken; the caller then runs host-only.
    bool open(const strata::GgufModel& gm, size_t room, std::string& why);
    void close();

    /// The layers (indexed by physical layer 0..23).
    const LayerExperts& layer(int phys) const { return layers_[(size_t) phys]; }
    bool resident(int phys) const { return layers_[(size_t) phys].where == Residency::Vram; }

    /// The two staging buffers (each `staging_pair_bytes`; nullptr when the budget did not allow them).
    /// Allocated as one contiguous `vram_staging_` block so prefill can DMA a whole 546.75 MiB pinned NVFP4 layer
    /// into `stage(0)` in a single `cudaMemcpyAsync`, while decode Prompt Loan still addresses `stage(0)` / `stage(1)`.
    uint8_t* stage(int i) const { return stage_[i]; }
    size_t staging_bytes() const { return vram_staging_; }
    /// The bytes of ONE buffer (the pair is two of these): what a single staged sub-batch has to fit in.
    size_t staging_pair_bytes() const { return vram_staging_ / 2; }
    bool staging() const { return stage_[0] != nullptr; }
    bool staging_contiguous() const { return stage_base_ != nullptr && stage_[1] != nullptr; }

    /// Copy a pinned layer's pair into a staging buffer (prefill).
    void stage_layer(int phys, int which, void* stream) const;

    /// What it took, for the report.
    size_t vram_experts() const { return vram_experts_; }
    size_t pinned_experts() const { return pinned_experts_; }
    size_t pinned_arena() const { return pinned_arena_; }
    const uint8_t* arena_base() const { return arena_base_; }
    const std::vector<int>& vram_layers() const { return vram_layers_; }
    const std::vector<int>& pinned_layers() const { return pinned_layers_; }
    const std::string& note() const { return note_; }

    /// MR-7c P8 Step 4: permanent per-expert VRAM cache pool (allocated from sub-layer VRAM slack)
    /// and Prompt Loan capacity inside `stage_[0..1]` during decode.
    uint8_t* pool_dev() const { return pool_dev_; }
    int pool_slots() const { return pool_slots_; }
    size_t pool_bytes() const { return pool_bytes_; }
    size_t nvfp4_expert_bytes() const { return nvfp4_expert_bytes_; }
    int loan_slots_cap() const {
        if (nvfp4_expert_bytes_ == 0 || !stage_[0]) return 0;
        const size_t per_buf = staging_pair_bytes() / nvfp4_expert_bytes_;
        const int nbuf = (stage_[0] != nullptr) + (stage_[1] != nullptr);
        return (int) (per_buf * (size_t) nbuf);
    }
    uint8_t* loan_slot_ptr(int slot) const {
        if (nvfp4_expert_bytes_ == 0 || !stage_[0] || slot < 0) return nullptr;
        const size_t per_buf = staging_pair_bytes() / nvfp4_expert_bytes_;
        if ((size_t) slot < per_buf) return stage_[0] + (size_t) slot * nvfp4_expert_bytes_;
        const size_t idx1 = (size_t) slot - per_buf;
        if (stage_[1] && idx1 < per_buf) return stage_[1] + idx1 * nvfp4_expert_bytes_;
        return nullptr;
    }

private:
    void* pin(size_t bytes);
    void unpin(void* p, size_t bytes);

    std::vector<LayerExperts> layers_;
    uint8_t* stage_base_ = nullptr;
    uint8_t* stage_[2] = {nullptr, nullptr};
    size_t vram_staging_ = 0;
    size_t vram_experts_ = 0, pinned_experts_ = 0, pinned_arena_ = 0;
    uint8_t* pool_dev_ = nullptr;
    int pool_slots_ = 0;
    size_t pool_bytes_ = 0;
    size_t nvfp4_expert_bytes_ = 0;
    const uint8_t* arena_base_ = nullptr;
    std::vector<int> vram_layers_, pinned_layers_;
    std::string note_;
};

/// The budget arithmetic, as a pure function so a test can check it against the plan's table.
struct Budget {
    int64_t free_vram = 0;        ///< cudaMemGetInfo at open
    int64_t reserve = 0;          ///< kept free for the driver and the next allocation
    int64_t context = 0;          ///< measured CUDA context + cuBLAS + graph pool
    int64_t dense = 0;            ///< the dense weights this model keeps on the device
    int64_t state = 0;            ///< the 48 slots' caches and conv histories
    int64_t workspace = 0;        ///< the largest activation workspace
    int64_t staging = 0;          ///< the two staging buffers
    int64_t experts_room() const { return free_vram - reserve - context - dense - state - workspace - staging; }
};

}  // namespace strata::ink2gpu
