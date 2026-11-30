// tests/runtime/cli_test.cpp - the shared command line's context flag (MR-7c).
//
// `--max-context` is the number the engine answers READY with, and the cells the server plans every request against.
// It is parsed here so that any backend can read it without depending on its own parser (a backend's factory runs
// before the parser, and the Inkling 2 backend's session had no way to see it at all: it answered READY with the
// model's own 1M ceiling while the config passed --max-context 32768).  The default matters as much as the flag: a
// command line without one gets the q36 engine's 32768, never "whatever the model could hold".
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/runtime/cli.hpp"

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int main() {
    using strata::runtime::context_from_args;

    // the flag, both spellings the engine accepts, wherever it sits on the line
    {
        char a0[] = "strata-q36", a1[] = "--model", a2[] = "m.gguf", a3[] = "--max-context", a4[] = "32768";
        char* argv[] = {a0, a1, a2, a3, a4};
        check(context_from_args(5, argv, 4096) == 32768, "--max-context is read");
    }
    {
        char a0[] = "strata-q36", a1[] = "--ctx", a2[] = "8192", a3[] = "--serve";
        char* argv[] = {a0, a1, a2, a3};
        check(context_from_args(4, argv, 4096) == 8192, "--ctx is the same flag");
    }
    {
        char a0[] = "strata-q36", a1[] = "--model", a2[] = "m.gguf", a3[] = "--serve", a4[] = "--max-context",
             a5[] = "131072";
        char* argv[] = {a0, a1, a2, a3, a4, a5};
        check(context_from_args(6, argv, 4096) == 131072, "a flag after the mode switch is read too");
    }

    // no flag: the caller's default (the q36 engine's 32768), not the model's ceiling
    {
        char a0[] = "strata-q36", a1[] = "--model", a2[] = "m.gguf", a3[] = "--serve";
        char* argv[] = {a0, a1, a2, a3};
        check(context_from_args(4, argv, 32768) == 32768, "no flag: the default stands");
    }
    {
        char a0[] = "strata-q36";
        char* argv[] = {a0};
        check(context_from_args(1, argv, 32768) == 32768, "an empty line: the default stands");
    }

    // a value is never taken from thin air at the end of the line
    {
        char a0[] = "strata-q36", a1[] = "--max-context";
        char* argv[] = {a0, a1};
        check(context_from_args(2, argv, 32768) == 32768, "a flag with no value leaves the default");
    }

    std::fprintf(stderr, "runtime cli: %d checks passed\n", checks);
    return 0;
}
