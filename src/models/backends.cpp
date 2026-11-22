// src/models/backends.cpp - the manifest of model families this build runs.
//
// One line per family.  A family's backend implements strata::runtime::ModelBackend/Session and exports a factory;
// this file names the GGUF architecture it answers to.  Nothing else in the runtime or in another backend changes
// when a family is added (MR-8's test asserts it).
#include "strata/models/backends.hpp"

#include "strata/models/inkling2.hpp"
#include "strata/models/qwen36.hpp"
#include "strata/runtime/registry.hpp"

namespace strata::models {

void register_backends() {
    strata::runtime::register_backend({{"qwen35moe", "Qwen3.6-35B-A3B"}, &qwen36_open});
    strata::runtime::register_backend({{"inkling2", "Inkling 2 Mini"}, &inkling2_open});
    // The next families: gemma4 (when MM2b-3 resumes).  Each is one line here plus its module.
}

}  // namespace strata::models
