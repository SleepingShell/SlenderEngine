// src/models/inkling2/ink2_native_load_api.hpp - the native checkpoint loader the engine calls (P8's Step 1).
//
// A declared-here/documented-there split, from the same "declare where both sides see it" rule the rest of the tree
// follows: the engine's factory and the diagnostic tools include THIS header, and the implementation lives in
// ink2_native_load.cpp.  The GPU build links it through strata_inkling2; the CPU-only tools link it directly with no
// CUDA, because the loader reads files and repacks bytes and touches no device.
#pragma once

#include <memory>
#include <string>

#include "strata/artifact/gguf_reader.hpp"

namespace strata::inkling2native {

/// Convert the native (safetensors NVFP4) checkpoint at `dir` into the tensors a GGUF pack carries, in the engine's
/// types, assembled as one in-memory model.  `dense_bf16` keeps the trunk BF16 (the parity oracle) instead of the
/// default Q8_0.  nullptr with `err` on any failure; every refusal names the tensor and the reason.
std::shared_ptr<const strata::GgufModel> open(const std::string& dir, bool dense_bf16, std::string& err);

}  // namespace strata::inkling2native
