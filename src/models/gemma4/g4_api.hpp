// src/models/gemma4/g4_api.hpp - the Gemma 4 26B-A4B engine handle, for the runtime backend, the tool wrappers and the
// parity harness (MM2b-3, G1a).  Everything is a plain C++ function on an opaque handle so a test binary can drive the
// forward without the serve loop, and so the arithmetic stays in one place.
#pragma once

#include <cstdint>
#include <string>

#include "g4_common.hpp"
#include "g4_kv.hpp"

namespace strata::models::gemma4 {

/// What a run may choose.  The defaults are the exact lane: fp32 activations and cache, the reference's attention kernel,
/// g4ref's placement rule.  Each deviation is a named switch a gate can compare, never a silent change.
struct G4Opts {
    int ctx = 4096;                   // positions the cache is sized for
    KvType kv = KvType::F32;          // cache element type: F32 (exact lane), F16, Fp8 (unit scale, normed k/v)
    int attn = 0;                     // 0 the exact lane (g4ref's kernel), 1 the row-invariant split lane, 2 mma
    bool kv_derive = true;            // the k_eq_v layers: K derived per read from the one stored cell (no key cache)
    double host_cap_gib = 7.5;        // pinned host memory the off-card experts may take
    int gpu_exp_layers = -1;          // < 0: place by free VRAM; >= 0: the first N layers' experts on the card
    size_t reserve_bytes = (size_t) 1024 << 20;   // VRAM that must stay free (1 GiB: below it WDDM spilled, 0.30 tok/s)
};

struct G4Engine;

/// Opens and places the model.  nullptr on failure, with `err` filled.
G4Engine* g4_open(const std::string& path, const G4Opts& o, std::string& err);
void g4_close(G4Engine* e);
int g4_vocab(const G4Engine* e);
int g4_n_layers(const G4Engine* e);
int64_t g4_position(const G4Engine* e);
void g4_reset(G4Engine* e);

/// One position: the token's embedding through all layers; the logits are ready when this returns.
void g4_step(G4Engine* e, int tok);
int g4_argmax(const G4Engine* e);
bool g4_copy_logits(const G4Engine* e, float* dst, int64_t n);
const float* g4_logits(const G4Engine* e);

/// cudaMemGetInfo and the pinned host bytes the experts hold (the 12 GB card's two safety numbers).
void g4_memory(const G4Engine* e, size_t* free_bytes, size_t* total_bytes, double* pinned_gib);

/// Debug/gate only: copy the last step's residual stream (`n_layers * n_embd` floats, one layer after another) to the
/// host.  This is g4ref's `--dump-layers` shape, so a divergence can be located layer by layer instead of at the logits.
bool g4_copy_layer_states(const G4Engine* e, float* dst);
int g4_n_embd(const G4Engine* e);

}  // namespace strata::models::gemma4
