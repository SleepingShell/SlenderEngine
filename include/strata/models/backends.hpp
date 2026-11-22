// include/strata/models/backends.hpp - the one place that says which model families this build runs (MR-3).
//
// Every entry point calls register_backends() before dispatching (strata-q36 and `strata` both reach it through
// strata::qwen35::run).  Adding a family adds one line to src/models/backends.cpp - no runtime file and no other
// backend changes; tests/runtime/registry_test.cpp and the MR-8 echo backend are the proof.
#pragma once

namespace strata::models {

/// Registers every backend this build links.  Idempotent; safe to call from any entry point.
void register_backends();

}  // namespace strata::models
