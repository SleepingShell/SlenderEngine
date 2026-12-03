// src/models/backends.cpp - the manifest of model families this build runs.
//
// One line per family.  A family's backend implements strata::runtime::ModelBackend/Session and exports a factory;
// this file names the GGUF architecture it answers to.  Nothing else in the runtime or in another backend changes
// when a family is added (MR-8's test asserts it).
//
// MR-5: the factories moved with their code - qwen36_open to src/models/qwen36/qwen36_engine.cu, inkling2_open to
// src/models/inkling2/inkling2.cu, each in its own library.  This file is still the only place that says a family is
// in the build; the sentinel both factories return (kNeedsLegacyPath) now lives in the manifest header, so neither
// family's library has to link the other's.
#include "strata/models/backends.hpp"

#include "strata/models/inkling2.hpp"
#include "strata/models/minicpm5.hpp"
#include "strata/models/qwen36.hpp"
#include "strata/runtime/registry.hpp"

namespace strata::models {

void register_backends() {
    strata::runtime::register_backend({{"qwen35moe", "Qwen3.6-35B-A3B"}, &qwen36_open});
    strata::runtime::register_backend({{"inkling2", "Inkling 2 Mini"}, &inkling2_open});
    strata::runtime::register_backend({{"minicpm5_moe", "MiniCPM5-15B-A2.5B"}, &minicpm5_open});
    // The next families: gemma4 (when MM2b-3 resumes).  Each is one line here plus its module.
}

}  // namespace strata::models
