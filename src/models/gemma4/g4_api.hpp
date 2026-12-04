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
    // ---- G1b-2: the fast lane, the per-expert tier and the router
    bool tier = true;                 // per-expert hot/cold placement (h from both budgets) instead of whole layers
    int tier_h = -1;                  // -1: size h from the budgets; > 0: the plan's h (the budgets still gate it)
    std::string profile;              // a G4P1 / basalt expert profile; empty = the built-in layer order
    // `fast` / `fast_experts_only` are TWO LANES and the difference is measured, not stylistic:
    //
    //   fast_experts_only  dp4a for the routed experts, the exact GEMV for the dense set and the head.  On the p1 gate this
    //                      is BIT-IDENTICAL to the exact lane (KL 0.000, max 0, top-1 1.000 over 24 rows): the experts are
    //                      the one place where dp4a's 1e-4 block rounding does not move the answer, because their output is
    //                      a weighted sum of 8 and the weights renormalise.
    //   fast               dp4a for the dense set and the 262,144-row head too.  Measured KL 2.37, max 15.98, top-1 0.750
    //                      against the exact lane - the head's single-row GEMV has no 8-term sum to average the error out.
    //                      It is 1.6x faster than the experts-only lane and it FAILS Q-STD, so it stays opt-in.
    bool fast = false;                // the whole lane (dense + head dp4a too): FAILS Q-STD, opt-in only
    bool fast_experts_only = true;    // dp4a experts, exact dense GEMV and head: the Q-STD-clean lane, the default
    // ---- G1b-3a: the FP32-activation Q8_0 GEMV for the dense set and the 262,144-row tied head.
    //
    // `gemv_fast` routes every Q8_0 dense projection and the head through `g4_gemv_fast`, which reproduces `k_gemv`'s
    // summation tree exactly (bit-identical: max|d| 0.0) while sharing a block across several rows.  It is a pure
    // speed change with no quality cost, so it is ON by default for every lane that is not the `--exact` oracle.  The
    // oracle lane keeps `k_gemv` because g4_test_parity's E2 asserts the module's own kernel byte for byte.
    bool gemv_fast = true;            // the exact-tree fast GEMV on the Q8_0 dense set + head
    // `gemv_turbo` swaps in the warp-butterfly tree: 448 GB/s on the head, but a DIFFERENT summation order, measured
    // KL 0.07686 / top-1 0.917 / 22-of-24 against a bit-exact f32 oracle (mr0b-audit/g1b3-runs/ab-gemv-order.txt:22)
    // because 30 layers and the 30-tanh softcap amplify a 1e-7 per-row difference.  It FAILS Q-STD as the prompt
    // defines it, so it is opt-in only and never a silent default.
    bool gemv_turbo = false;          // the 448 GB/s butterfly tree: faster, NOT bit-exact, opt-in only
    // ---- G1b-3b: the 30-layer decode CUDA graph.
    //
    // `graph` captures the whole resident decode step (embed -> 30 x [dense, attention, device router, device expert
    // pointers, grouped experts] -> tied head -> device argmax) into ONE graph and replays it with a single 4-byte
    // readback.  It needs the tier, the device router and the exact attention lane; `--no-graph` is the A/B reference
    // and stays byte-identical either way (the graph runs the same sequence, only the launch mechanism differs).
    bool graph = true;                // capture the resident decode step into a CUDA graph
    size_t graph_margin_bytes = (size_t) 48 << 20;   // VRAM the capture is given before the tier plans `h`
    /// `--dump-layers`: the per-layer state capture is a debug readout, and it keeps the eager path (the graph reads its
    /// own buffers on the device).  Set by the tools that can dump, never a default.
    bool dump_layers = false;
    bool dev_router = false;          // the router's top-k on the device (opt-in: a 1-ulp exp gap vs the host's libm)
    bool fast_attn = false;           // lane 1's split attention (row-invariant; a different summation tree)
    int threads = 256;                // the paged attention's block width
    size_t bench_staging_bytes = (size_t) 32 << 20;   // the scratch a chunked prefill stages into (never the arena's tail)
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
/// Debug/gate only: append one (layer, expert) two-byte record an expert pick to `path`, so a routing profile can be
/// fitted from a real run.  Called before the first step; an empty path is a no-op.
void g4_set_picks_file(G4Engine* e, const char* path);
int g4_argmax(const G4Engine* e);
bool g4_copy_logits(const G4Engine* e, float* dst, int64_t n);
const float* g4_logits(const G4Engine* e);

/// cudaMemGetInfo and the pinned host bytes the experts hold (the 12 GB card's two safety numbers).
void g4_memory(const G4Engine* e, size_t* free_bytes, size_t* total_bytes, double* pinned_gib);

/// The tier's measured numbers: the share of the step's expert picks that hit a VRAM slot (`rho`), the pick and cold
/// counts, and the bytes the cold lane DMAd.  false when no tier is open.
bool g4_tier_stats(const G4Engine* e, double* rho, long long* picks, long long* cold, double* wire_gib);
/// G1b-3b: what the decode graph did - its node count, the steps it served in one launch, and the steps a cold expert
/// forced onto the eager path.  Returns false when the lane never captured (no tier / --no-graph / another attention).
bool g4_graph_stats(const G4Engine* e, int* nodes, long long* replays, long long* cold_fallbacks);
/// The open's tier line (`h`, resident/cold, both footprints); "" without a tier.
const char* g4_tier_line(const G4Engine* e);

/// Debug/gate only: copy the last step's residual stream (`n_layers * n_embd` floats, one layer after another) to the
/// host.  This is g4ref's `--dump-layers` shape, so a divergence can be located layer by layer instead of at the logits.
bool g4_copy_layer_states(const G4Engine* e, float* dst);
int g4_n_embd(const G4Engine* e);

}  // namespace strata::models::gemma4
