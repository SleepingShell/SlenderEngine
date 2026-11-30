// include/strata/runtime/cli.hpp - the command line every model backend's entry path shares (MR-4).
//
// These flags mean the same thing whichever family runs: the model file, the context, the prompt chunk, the plain
// modes (--tokens / --bench-*), serve, graph/warm-up switches.  A backend reads the ones it knows and ignores the
// rest; the family-specific ones (--expert-vram, --hybrid-rows, --mtp, --vision, --batch, ...) are parsed here too
// and simply not used by a backend that has no such concept.
//
// The semantics are the q36 engine's, moved verbatim (MR-4): the same names, the same defaults, the same messages,
// the same "serve ignores what it does not know" rule.  A second parser would be a second set of defaults.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::runtime {

struct EngineOpts {
    std::string model, tokens, force, dump_full, emb_file;
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    double expert_vram = -1.0;
    bool warm = true;
    int expert_slots = 0, batch = 0, draft_vocab = -1;
    bool serve_mode = false, graph = true, vision = false, batch_mtp = false;
    /// MR-6: run Inkling's whole-sequence replay per call instead of the stateful token step (the internal oracle).
    bool inkling_replay = false;
    /// MR-7a: run Inkling's host (CPU) forward instead of the GPU one.  The host forward is the oracle the GPU path is
    /// gated against, so this is also how a gate's reference is reproduced.
    bool inkling_cpu = false;
    /// MR-7b: Inkling's KV cache storage: "q8_0" (default), "q4_0" or "f32".  Empty means the environment's
    /// (STRATA_INK2_KV) or q8_0.
    std::string inkling_kv;
    /// MR-7b: Inkling's accumulator width: "float" (default) or "double" (the host forward's, the oracle).  Empty means
    /// the environment's (STRATA_INK2_ACC_DOUBLE) or float.
    std::string inkling_acc;
};

/// 0 = parsed, 2 = usage (printed).  `--tokens @file` reads the ids from the file.
int parse_engine_args(int argc, char** argv, EngineOpts& o);

/// The argument range checks that are family-independent.  0 = ok, 2 = bad (printed).
int check_engine_args(const EngineOpts& o);

/// "12,34,56" or "@file" -> ids.  Empty on an empty string.
std::vector<int32_t> parse_ids(const std::string& s);

/// The value after `--max-context` / `--ctx`: the cells the engine answers READY with, and what a backend allocates its
/// state for.  `dflt` when the command line names none (the flag is read here, so a backend gets the same number and
/// the same default as the q36 engine always gave it, without depending on its parser's ordering).
int64_t context_from_args(int argc, char** argv, int64_t dflt);

/// The value after `--model` (or `--native`), and nothing else: the file the registry's architecture lookup reads.
/// MR-5: moved here verbatim from the q36 engine's entry path (it was qwen_model_path), because the Inkling 2 backend
/// asked qwen35::detail for it - a seam between families that had no reason to exist.
std::string model_path(int argc, char** argv);

}  // namespace strata::runtime
