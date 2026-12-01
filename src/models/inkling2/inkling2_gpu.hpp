// src/models/inkling2/inkling2_gpu.hpp - Inkling 2 Mini's device forward (MR-7a; MR-7b's residency and prefill).
//
// The host forward in inkling2.cu is the oracle: a whole-sequence forward, correct and slow, that MR-6 made
// incremental on the host.  This is the same forward on the GPU, with the same 48 logical applications and the same
// arithmetic, so a session can be driven from either and the logits compared - which is what `--inkling-cpu` (and
// `STRATA_INK2_CPU=1`) exist for, and what gate 4 measures.
//
// The interface is deliberately as small as the contract needs: open (load the dense weights, place the experts), a
// chunked prefill, a one-token step, the last logit row, reset.  Everything about placement, streams and kernels stays
// inside.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata {
class GgufModel;
}

namespace strata::ink2gpu {

/// MR-7b.2 P1a: the full-attention layers' log-scaled positions, as the GGUF gives them
/// (`inkling2.attention.log_scale_floor` / `log_scale_alpha`).  The defaults are the reference implementation's and
/// apply only when the file carries no such key - the loader prints which happened.
struct TauParams {
    int floor = 8192;
    float alpha = 0.1f;
};

/// A device model plus one sequence's state.  One instance owns one session's KV caches and conv histories; `reset`
/// returns it to a fresh sequence without reloading the weights.
class GpuModel {
public:
    /// Load the dense weights from `gm`, place the experts (the loop core resident, the outer layers as far as the
    /// budget allows, the rest in one pinned arena), and allocate the 48 slots' state.  `context` is the run's
    /// `--max-context`: the most cells the full-attention slots may grow to (the sliding ones are a fixed window);
    /// <= 0 takes the default.  `tau` is the file's log-scale pair (the host forward takes the same two numbers).
    /// `err` gets a sentence on failure.
    static std::unique_ptr<GpuModel> open(const strata::GgufModel& gm, int64_t context, const TauParams& tau,
                                          std::string& err);

    ~GpuModel();
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;

    /// Run the prompt `ids` (positions already held by this model's state onward) in chunks, leaving the last token's
    /// softcapped logit row in `logits` (N_VOCAB_UNPADDED values).
    bool prefill(const std::vector<int>& ids, std::vector<float>& logits);
    /// Run one token at the state's next position; its logit row goes to `logits`.
    bool step(int token, std::vector<float>& logits);
    /// The next free position.
    int64_t position() const;
    /// Back to a fresh sequence: caches, histories and the pass output cleared.  The weights stay.
    void reset();

    /// Bytes of VRAM this model holds: the dense weights, the resident experts, the 48 slots' state, the staging.
    void vram(size_t& dense, size_t& experts, size_t& state, size_t& staging) const;
    /// One line on the placement (which layers are resident, how much is pinned).
    void residency(std::string& note) const;
    /// Bytes of expert weights in the pinned host arena.
    size_t pinned_experts() const;

    /// M2: print the decode step ledger when STRATA_INK2_PROFILE=1 was set at open (a no-op otherwise).  The caller
    /// prints it once the run's steps are done; the ledger is process-wide and one engine owns the stream.
    void print_profile() const;

private:
    struct Impl;
    explicit GpuModel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;

    friend struct GpuRunner;
};

}  // namespace strata::ink2gpu
