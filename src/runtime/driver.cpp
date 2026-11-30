// src/runtime/driver.cpp - the plain modes over the contract.  The loops and their prints are the q36 engine's,
// moved verbatim (MR-4): same random bench prompt (seed 1234), same three reps, same "gen:"/"bench" lines, same
// "prompt N tokens in ..." summary, so a run's output is comparable across the move.
#include "strata/runtime/driver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace strata::runtime {
namespace {

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct NoopSink final : ChunkSink {
    bool on_chunk(int64_t) override { return true; }
};

std::string arg(int argc, char** argv, const char* name) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return {};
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

int run_bench(ModelBackend& be, int bench_pp, int bench_tg) {
    NoopSink sink;
    Session* s = be.session(0);
    if (!s) { std::fprintf(stderr, "strata-q36: the backend has no session\n"); return 1; }
    std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
    std::mt19937 rng(1234);
    for (auto& t : toks) t = (int32_t) (rng() % 200000u);
    for (int rep = 0; rep < 3; ++rep) {
        be.reset_all();
        const auto t0 = std::chrono::steady_clock::now();
        s->prefill(toks.data(), (int64_t) toks.size(), sink);
        be.sync();
        const double pp_ms = ms_since(t0);
        const auto t1 = std::chrono::steady_clock::now();
        int nx = s->pick(0);
        for (int i = 0; i < bench_tg; ++i) {
            const Row r{0, {nx, 0}, 1};
            s->step(&r, 1);
            nx = s->pick(0);
        }
        be.sync();
        const double tg_ms = ms_since(t1);
        std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                    (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                    bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
        std::fflush(stdout);
    }
    return 0;
}

int run_tokens(ModelBackend& be, std::string tokens, std::string force, std::string dump, int n_gen) {
    const std::vector<int32_t> prompt = parse_ids(tokens), forced = parse_ids(force);
    if (prompt.empty()) {
        std::fprintf(stderr, "strata-q36: --tokens, --serve or --bench-pp is required\n");
        return 2;
    }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
    Session* s = be.session(0);
    if (!s) { std::fprintf(stderr, "strata-q36: the backend has no session\n"); if (ff) std::fclose(ff); return 1; }
    NoopSink sink;
    std::vector<float> lg((size_t) be.vocab());
    std::vector<int32_t> gen;
    const auto t0 = std::chrono::steady_clock::now();
    if (!s->prefill(prompt.data(), (int64_t) prompt.size(), sink)) {
        std::fprintf(stderr, "strata-q36: the prompt read failed\n");
        if (ff) std::fclose(ff);
        return 1;
    }
    const double pp_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_gen; ++i) {
        const int a = (int) s->pick(0);
        gen.push_back(a);
        if (ff) {
            s->logits(0, lg.data(), (int64_t) lg.size());
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : (int32_t) a;
        const Row r{0, {nx, 0}, 1};
        if (!s->step(&r, 1)) {
            std::fprintf(stderr, "strata-q36: the decode step failed\n");
            if (ff) std::fclose(ff);
            return 1;
        }
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "strata-q36: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    be.print_profile();   // M2: nothing unless the backend was asked for its ledger
    return 0;
}

}  // namespace

bool has_flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return true;
    return false;
}

int run_plain(ModelBackend& be, int argc, char** argv) {
    const int bench_pp = std::atoi(arg(argc, argv, "--bench-pp").c_str());
    const int bench_tg = std::atoi(arg(argc, argv, "--bench-tg").c_str());
    if (bench_pp > 0 || bench_tg > 0) return run_bench(be, bench_pp, bench_tg);
    if (!has_flag(argc, argv, "--tokens")) return kNoPlainMode;
    std::string tokens = arg(argc, argv, "--tokens");
    if (!tokens.empty() && tokens[0] == '@') {
        std::ifstream tf(tokens.substr(1));
        tokens.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
    }
    const int n = has_flag(argc, argv, "--n") ? std::atoi(arg(argc, argv, "--n").c_str()) : 64;
    return run_tokens(be, tokens, arg(argc, argv, "--force"), arg(argc, argv, "--dump-full-logits"), n);
}

}  // namespace strata::runtime
