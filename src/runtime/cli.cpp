// src/runtime/cli.cpp - the shared command line.  Moved verbatim out of the q36 engine's entry path (MR-4): same
// names, same defaults, same messages, so a run behaves exactly as it did before the move.
#include "strata/runtime/cli.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace strata::runtime {

int parse_engine_args(int argc, char** argv, EngineOpts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-q36: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // strata's names where they mean the same thing (the family switch passes strata's command line on)
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--max-new") o.n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") o.graph = false;
        else if (a == "--pool-workers") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--gpu") (void) next();   // applied by strata before the switch (CUDA/HIP_VISIBLE_DEVICES)
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") o.serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") o.ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); o.chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") {   // ids, or @file with the ids (long prompts past the command line's limit)
            o.tokens = next();
            if (!o.tokens.empty() && o.tokens[0] == '@') {
                std::ifstream tf(o.tokens.substr(1));
                o.tokens.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
            }
        }
        else if (a == "--n") o.n_gen = std::atoi(next().c_str());
        else if (a == "--force") o.force = next();
        else if (a == "--emb") o.emb_file = next();   // --tokens with pictures: a strata-vision file (the ids carry <|image_pad|> runs)
        else if (a == "--dump-full-logits") o.dump_full = next();
        else if (a == "--bench-pp") o.bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") o.bench_tg = std::atoi(next().c_str());
        else if (a == "--no-graph") o.graph = false;
        else if (a == "--no-warmup") o.warm = false;
        else if (a == "--mtp") {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) o.mtp_d = std::atoi(v.c_str());
            else std::fprintf(stderr, "strata-q36: ignoring --mtp %s (this family's MTP is the GGUF's own block: --mtp N "
                                      "drafts)\n", v.c_str());
        }
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(next().c_str());   // the MTP drafts pick among the first N token ids
        else if (a == "--vision") o.vision = true;                                  // pictures (GENI): the encoder is strata-vision's
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(next().c_str());   // sessions decoding together
        else if (a == "--batch-mtp") o.batch_mtp = true;                                  // ... each verifying an MTP proposal
        else if (a == "--expert-vram") o.expert_vram = std::atof(next().c_str());   // GiB for the routed experts
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") o.expert_slots = std::atoi(next().c_str());
        else if (a == "--hybrid-rows") o.hybrid_rows = std::atoi(next().c_str());
        // MR-6: Inkling's whole-sequence replay, kept as the internal oracle the stateful decode is gated against.
        // No other family has this path, so it is parsed here and simply unused by them.
        else if (a == "--inkling-replay") o.inkling_replay = true;
        // MR-7a: the host forward, kept as the oracle the GPU path is gated against (STRATA_INK2_CPU=1 is the same
        // switch from the environment, which is how a gate script reaches it without editing a command line).
        else if (a == "--inkling-cpu") o.inkling_cpu = true;
        // MR-7b: the KV storage and the accumulator width (both also settable from the environment, which is how
        // a gate script pins them; the flag is the more specific request, so it wins).
        else if (a == "--inkling-kv" && i + 1 < argc) o.inkling_kv = argv[++i];
        else if (a == "--inkling-acc" && i + 1 < argc) o.inkling_acc = argv[++i];
        // MR-7c P5: the paged-sparse full-attention KV, its format/top-K/hot budget, the block-sparse prefill's
        // threshold, and the Split-K kernel (default on; STRATA_INK2_NO_FLASH_ATTN=1 is its oracle).  Parsed here so
        // the shared command line accepts them in every mode, serve included; the Inkling 2 factory reads them.
        else if (a == "--inkling-sparse-kv") o.inkling_sparse_kv = true;
        else if (a == "--inkling-sparse-topk" && i + 1 < argc) o.inkling_sparse_topk = argv[++i];
        else if (a == "--inkling-sparse-kv-fmt" && i + 1 < argc) o.inkling_sparse_kv_fmt = argv[++i];
        else if (a == "--inkling-sparse-hot-mib" && i + 1 < argc) o.inkling_sparse_hot_mib = std::atoi(argv[++i]);
        else if (a == "--inkling-sparse-prefill-threshold" && i + 1 < argc)
            o.inkling_sparse_prefill_threshold = std::atoll(argv[++i]);
        else if (a == "--inkling-no-flash-attn") o.inkling_no_flash_attn = true;
        else if (o.serve_mode && a.rfind("--", 0) == 0) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said and skipped
            // (with its value), not fatal
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-q36: ignoring %s%s%s (not an option of this engine)\n", a.c_str(),
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-q36 --model GGUF [--max-context 32768] [--chunk 512] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (o.model.empty()) { std::fprintf(stderr, "strata-q36: --model is required\n"); return 2; }
    return 0;
}

int check_engine_args(const EngineOpts& o) {
    if (o.mtp_d < 0 || o.mtp_d > 7) { std::fprintf(stderr, "strata-q36: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (o.chunk < 0 || o.chunk > 4096 || o.ctx < 256) { std::fprintf(stderr, "strata-q36: bad --chunk / --max-context\n"); return 2; }
    return 0;
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    for (const char* p = s.c_str(); *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) break;
        out.push_back((int32_t) v);
        p = (*end == ',') ? end + 1 : end;
    }
    return out;
}

int64_t context_from_args(int argc, char** argv, int64_t dflt) {
    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--max-context") == 0 || std::strcmp(argv[i], "--ctx") == 0) && i + 1 < argc)
            return std::strtoll(argv[i + 1], nullptr, 10);
    }
    return dflt;
}

std::string model_path(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--model") || !std::strcmp(argv[i], "--native")) return argv[i + 1];
    return {};
}

}  // namespace strata::runtime
