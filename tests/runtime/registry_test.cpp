// tests/runtime/registry_test.cpp - MR-3: the architecture -> backend table, CPU only, no model, no GPU.
//
// The runtime finds a model family by its GGUF architecture.  These checks pin the table's contract: registration is
// idempotent and first-wins, an unknown or empty architecture never matches, an incomplete entry is rejected, and a
// factory that cannot open reports it through `err` rather than throwing.
#include "strata/runtime/registry.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

std::unique_ptr<strata::runtime::ModelBackend> not_openable(const strata::runtime::OpenRequest&, std::string& err) {
    err = "test factory: not openable";
    return nullptr;
}

}  // namespace

int main() {
    using namespace strata::runtime;   // NOLINT(google-build-using-namespace) - a test of these names

    clear_backends();
    check(find_backend("qwen35moe") == nullptr, "an empty table finds nothing");
    check(find_backend("") == nullptr, "an empty architecture never matches");

    register_backend({{"qwen35moe", "Qwen3.6-35B-A3B"}, &not_openable});
    register_backend({{"qwen35moe", "the second registration is ignored"}, &not_openable});
    register_backend({{"inkling2", "Inkling 2 Mini"}, &not_openable});
    check(backends().size() == 2, "one entry per architecture");

    const BackendEntry* q = find_backend("qwen35moe");
    check(q != nullptr && std::strcmp(q->info.title, "Qwen3.6-35B-A3B") == 0, "the first registration wins");
    check(find_backend("gemma4") == nullptr, "an unregistered architecture finds nothing");

    std::string err;
    check(q != nullptr && q->open(OpenRequest{0, nullptr}, err) == nullptr, "a factory that cannot open returns nullptr");
    check(!err.empty(), "and says why");

    register_backend({{nullptr, "no arch"}, &not_openable});
    register_backend({{"no-factory", "no factory"}, nullptr});
    check(backends().size() == 2, "incomplete entries are rejected");

    clear_backends();
    check(backends().empty(), "clear empties the table");

    std::printf("runtime registry: %d checks passed\n", checks);
    return 0;
}
