// src/models/inkling2/ink2_residency.cu - the placement MR-7b's plan describes, as code.
//
// The rules are in ink2_residency.hpp.  What matters here is the ordering and the accounting:
//   * the loop core is placed first and is never a candidate for spilling;
//   * then L20, L21, L22, L23, L0..L5, L18, L19 in that order, each one whole or not at all;
//   * the pinned arena is taken after that, for exactly the bytes that are left over, in one `cudaHostAllocMapped`, so
//     a refusal is known before any of the load starts;
//   * the two staging buffers last, out of what remains of the same budget.
// Nothing here frees a resident buffer for the life of the model: `close` is teardown, and that is the whole point of
// refinement (1) - no release/re-upload churn between a prefill and a decode.
#include "ink2_residency.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>

#include <strata/artifact/gguf_reader.hpp>

#include "ink2_kernels.hpp"
#include "memory/detail.hpp"

namespace strata::ink2gpu {
namespace {

/// The placement order for the outer layers: L20/L21 first (Q5_K/Q5_0, no fast CPU dot), then L22 (Q4_K gu is on
/// kq256, its Q5_0 down is not), then L23, then the NVFP4 head and tail of the model.
constexpr int kOuterOrder[] = {20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 18, 19};
constexpr int kOuterCount = (int) (sizeof(kOuterOrder) / sizeof(kOuterOrder[0]));

std::string layer_name(int phys, const char* what) {
    return "blk." + std::to_string(phys) + "." + what;
}

}  // namespace

void* ResidencyMap::pin(size_t bytes) {
    void* p = nullptr;
    // PORTABLE so every context in the process may map it, MAPPED so a kernel can read it directly.  The device flags
    // have to allow host mapping first: without cudaDeviceMapHost the driver returns the HOST address from
    // cudaHostGetDevicePointer, and a kernel handed that address reads nothing (silently - no fault).
    (void) cudaSetDeviceFlags(cudaDeviceMapHost);
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    // and the mapping must be confirmed, not assumed: a pointer the GPU cannot reach is worse than a refusal
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d == nullptr) {
        (void) cudaGetLastError();
        cudaFreeHost(p);
        return nullptr;
    }
    return p;
}

void ResidencyMap::unpin(void* p, size_t bytes) {
    (void) bytes;
    if (p) cudaFreeHost(p);
}

bool ResidencyMap::open(const strata::GgufModel& gm, size_t room, std::string& why) {
    layers_.assign((size_t) NPHYS, LayerExperts{});
    vram_experts_ = pinned_experts_ = pinned_arena_ = vram_staging_ = 0;
    pool_dev_ = nullptr;
    pool_slots_ = 0;
    pool_bytes_ = 0;
    nvfp4_expert_bytes_ = 0;
    vram_layers_.clear();
    pinned_layers_.clear();
    note_.clear();

    // MR-7c P8 Step 4: optional --expert-vram <GiB> / STRATA_INK2_EXPERT_VRAM_GIB budget cap
    // (lets a 16 GB card simulate a 12 GB RTX 4070 Ti via `--expert-vram 9.0` cleanly).
    if (const char* cap_gib = std::getenv("STRATA_INK2_EXPERT_VRAM_GIB")) {
        const double gib = std::atof(cap_gib);
        if (gib > 0.0) {
            const size_t cap_bytes = (size_t) (gib * (double) (1ULL << 30));
            if (cap_bytes < room) {
                room = cap_bytes;
                char nb[96];
                std::snprintf(nb, sizeof nb, "expert VRAM capped to %.2f GiB; ", gib);
                note_ += nb;
            }
        }
    }

    // ---- 1. every layer's geometry, from the file ----
    for (int phys = 0; phys < NPHYS; ++phys) {
        LayerExperts& L = layers_[(size_t) phys];
        size_t sh_gu = 0, sh_dn = 0;
        const strata::TensorInfo* tgu = gm.find(layer_name(phys, "ffn_gate_up_exps.weight"), &sh_gu);
        const strata::TensorInfo* tdn = gm.find(layer_name(phys, "ffn_down_exps.weight"), &sh_dn);
        if (!tgu || !tdn) {
            L.where = Residency::Missing;
            continue;
        }
        L.gu_type = (int) tgu->type;
        L.dn_type = (int) tdn->type;
        L.row_gu = row_bytes(L.gu_type, (int64_t) tgu->shape[0]);
        L.row_dn = row_bytes(L.dn_type, (int64_t) tdn->shape[0]);
        // An expert tensor is [n_in, n_out_per_expert, n_expert]: `elements()` counts every expert, so the whole
        // tensor is `row_bytes * (elements()/shape[0])`.  The product kernels, however, take `n_out` = ONE expert's
        // row count (2*NFF for gate/up, NE for down), which is what MR-7a's `stage_experts` passed as `shape[1]`.
        const uint64_t rows_all_gu = tgu->elements() / (uint64_t) tgu->shape[0];
        const uint64_t rows_all_dn = tdn->elements() / (uint64_t) tdn->shape[0];
        L.gu_bytes = L.row_gu * (size_t) rows_all_gu;
        L.dn_bytes = L.row_dn * (size_t) rows_all_dn;
        L.gu_out = (int) (rows_all_gu / (uint64_t) NEXP);
        L.dn_out = (int) (rows_all_dn / (uint64_t) NEXP);
        L.where = Residency::Pinned;
        L.s_dev = false;
    }

    // ---- 2. the loop core, resident and budgeted before anything else ----
    size_t used = 0;
    for (int phys = CORE0; phys < CORE1; ++phys) {
        const LayerExperts& L = layers_[(size_t) phys];
        if (L.where == Residency::Missing) continue;
        used += L.gu_bytes + L.dn_bytes;
    }
    if (room < used) {
        why = "the loop core alone needs " + std::to_string(used >> 20) + " MiB of expert VRAM, the budget has " +
              std::to_string(room >> 20) + " MiB";
        return false;
    }
    for (int phys = CORE0; phys < CORE1; ++phys) {
        LayerExperts& L = layers_[(size_t) phys];
        if (L.where == Residency::Missing) continue;
        void* p = nullptr;
        const size_t need = L.gu_bytes + L.dn_bytes;
        if (cudaMalloc(&p, need) != cudaSuccess) {
            (void) cudaGetLastError();
            why = "the loop core's layer " + std::to_string(phys) + " (" + std::to_string(need >> 20) +
                  " MiB) was refused by the driver";
            return false;
        }
        L.dev = p;
        L.where = Residency::Vram;
        vram_experts_ += need;
        vram_layers_.push_back(phys);
    }

    // ---- 3. the staging buffers, reserved before the outer layers so prefill never has to negotiate ----
    // During decode, P8 Step 4 lends 100% of `stage_[0..1]` back to the hot-expert cache (Prompt Loan!).
    size_t staging_pair_bytes = kStageMiB << 20;
    if (used + 2 * staging_pair_bytes > room) {
        if (used + (256ULL << 20) <= room) staging_pair_bytes = 128ULL << 20;
        else if (used + (128ULL << 20) <= room) staging_pair_bytes = 64ULL << 20;
        else staging_pair_bytes = 0;
    }
    if (staging_pair_bytes > 0 && used + 2 * staging_pair_bytes <= room) {
        if (cudaMalloc(&stage_base_, 2 * staging_pair_bytes) == cudaSuccess) {
            stage_[0] = stage_base_;
            stage_[1] = stage_base_ + staging_pair_bytes;
            vram_staging_ = 2 * staging_pair_bytes;
        } else {
            (void) cudaGetLastError();
            stage_base_ = nullptr;
            for (int i = 0; i < 2; ++i) {
                if (cudaMalloc(&stage_[i], staging_pair_bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    stage_[i] = nullptr;
                }
            }
            vram_staging_ = (size_t) ((stage_[0] != nullptr) + (stage_[1] != nullptr)) * staging_pair_bytes;
        }
        used += vram_staging_;
    }

    // ---- 4. the outer layers, in priority order, each one whole ----
    for (int i = 0; i < kOuterCount; ++i) {
        const int phys = kOuterOrder[i];
        LayerExperts& L = layers_[(size_t) phys];
        if (L.where == Residency::Missing) continue;
        const size_t need = L.gu_bytes + L.dn_bytes;
        if (used + need > room) continue;
        void* p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;                     // this one spills; a smaller one later may still fit
        }
        L.dev = p;
        L.where = Residency::Vram;
        used += need;
        vram_experts_ += need;
        vram_layers_.push_back(phys);
    }

    // ---- 4b. MR-7c P8 Step 4: permanent per-expert VRAM cache pool from any sub-layer VRAM slack ----
    {
        int total_pinned_nvfp4_experts = 0;
        bool uniform_nvfp4 = true;
        for (int phys = 0; phys < NPHYS; ++phys) {
            const LayerExperts& L = layers_[(size_t) phys];
            if (L.where != Residency::Pinned) continue;
            if (L.gu_type == 40 && L.dn_type == 40) {
                const size_t eb = (L.gu_bytes + L.dn_bytes) / (size_t) NEXP;
                if (nvfp4_expert_bytes_ == 0) nvfp4_expert_bytes_ = eb;
                else if (nvfp4_expert_bytes_ != eb) uniform_nvfp4 = false;
                total_pinned_nvfp4_experts += NEXP;
            }
        }
        if (!uniform_nvfp4) nvfp4_expert_bytes_ = 0;
        if (nvfp4_expert_bytes_ > 0 && total_pinned_nvfp4_experts > 0 && room > used) {
            const size_t slack = room - used;
            int want_slots = (int) std::min<size_t>((size_t) total_pinned_nvfp4_experts, slack / nvfp4_expert_bytes_);
            if (want_slots > 0) {
                const size_t bytes = (size_t) want_slots * nvfp4_expert_bytes_;
                if (cudaMalloc(&pool_dev_, bytes) == cudaSuccess) {
                    pool_slots_ = want_slots;
                    pool_bytes_ = bytes;
                    used += bytes;
                    vram_experts_ += bytes;
                } else {
                    (void) cudaGetLastError();
                    pool_dev_ = nullptr;
                }
            }
        }
    }

    // ---- 5. the pinned arena, for exactly what is left ----
    size_t pinned_bytes = 0;
    for (int phys = 0; phys < NPHYS; ++phys) {
        const LayerExperts& L = layers_[(size_t) phys];
        if (L.where == Residency::Pinned) pinned_bytes += L.gu_bytes + L.dn_bytes;
    }
    if (const char* cap = std::getenv("STRATA_INK2_PIN_MIB")) {
        const size_t lim = (size_t) std::strtoul(cap, nullptr, 10) << 20;
        if (lim > 0 && lim < pinned_bytes) {
            // a deliberate cap (a smaller machine, or an A/B): the tail layers stay Missing and refuse to run
            pinned_bytes = lim;
            note_ += "pinned arena capped by STRATA_INK2_PIN_MIB; ";
        }
    }
    if (pinned_bytes > 0) {
        void* arena = pin(pinned_bytes);
        if (!arena) {
            why = "cudaHostAllocMapped of " + std::to_string(pinned_bytes >> 20) +
                  " MiB failed: the driver will not pin that much host memory";
            return false;
        }
        pinned_arena_ = pinned_bytes;
        uint8_t* at = (uint8_t*) arena;
        size_t placed = 0;
        for (int phys = 0; phys < NPHYS; ++phys) {
            LayerExperts& L = layers_[(size_t) phys];
            if (L.where != Residency::Pinned) continue;
            const size_t need = L.gu_bytes + L.dn_bytes;
            if (placed + need > pinned_arena_) {
                // past the cap: this layer is not placed at all, and its pointers stay null so a reader cannot
                // silently walk off the arena
                L.where = Residency::Missing;
                L.host = nullptr;
                L.devmap = nullptr;
                continue;
            }
            L.host = at;
            at += need;
            placed += need;
            pinned_experts_ += need;
            pinned_layers_.push_back(phys);
        }
        pinned_arena_ = placed;
        arena_base_ = (const uint8_t*) arena;
        arena_base_ = (const uint8_t*) arena;
        // the GPU's address for the same memory.  cudaHostAlloc(Mapped) with UVA makes this the host pointer, but the
        // runtime is asked rather than assumed: a kernel that used the host value where the two differ reads garbage.
        for (int phys = 0; phys < NPHYS; ++phys) {
            LayerExperts& L = layers_[(size_t) phys];
            if (L.host == nullptr) continue;
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) L.host, 0) != cudaSuccess || d == nullptr) {
                (void) cudaGetLastError();
                why = "the pinned expert arena is not mapped into the device's address space (cudaHostGetDevicePointer "
                      "failed); the driver cannot reach it";
                return false;
            }
            L.devmap = (const uint8_t*) d;
        }
    }

    std::sort(vram_layers_.begin(), vram_layers_.end());
    std::sort(pinned_layers_.begin(), pinned_layers_.end());
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "placement: %zu MiB resident (%zu layers%s%d pool slots), %zu MiB pinned (%zu layers), arena %zu MiB, "
                  "staging %zu MiB%s (%d Prompt-Loan slots)",
                  vram_experts_ >> 20, vram_layers_.size(), pool_slots_ > 0 ? " + " : " + ", pool_slots_,
                  pinned_experts_ >> 20, pinned_layers_.size(), pinned_arena_ >> 20, vram_staging_ >> 20,
                  stage_[1] ? " double-buffered" : stage_[0] ? " single" : " none", loan_slots_cap());
    note_ = std::string(buf) + (note_.empty() ? "" : "; " + note_);
    return true;
}

void ResidencyMap::stage_layer(int phys, int which, void* stream) const {
    const LayerExperts& L = layers_[(size_t) phys];
    uint8_t* dst = stage_[which];
    if (!dst || !L.host) return;
    const size_t n = L.gu_bytes + L.dn_bytes;
    CK(cudaMemcpyAsync(dst, L.host, n, cudaMemcpyHostToDevice, (cudaStream_t) stream));
}

void ResidencyMap::close() {
    for (LayerExperts& L : layers_)
        if (L.dev) {
            cudaFree(L.dev);
            L.dev = nullptr;
        }
    if (stage_base_) {
        cudaFree(stage_base_);
        stage_base_ = nullptr;
        stage_[0] = stage_[1] = nullptr;
    } else {
        for (int i = 0; i < 2; ++i) {
            if (stage_[i]) {
                cudaFree(stage_[i]);
                stage_[i] = nullptr;
            }
        }
    }
    if (pool_dev_) {
        cudaFree(pool_dev_);
        pool_dev_ = nullptr;
        pool_slots_ = 0;
        pool_bytes_ = 0;
    }
    if (pinned_arena_ > 0) {
        void* base = nullptr;
        for (const LayerExperts& L : layers_)
            if (L.host && (base == nullptr || (const void*) L.host < base)) base = (void*) L.host;
        if (base) unpin(base, pinned_arena_);
        pinned_arena_ = 0;
    }
    layers_.clear();
    vram_experts_ = pinned_experts_ = vram_staging_ = 0;
    vram_layers_.clear();
    pinned_layers_.clear();
}

}  // namespace strata::ink2gpu
