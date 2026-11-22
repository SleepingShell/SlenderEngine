// include/strata/models/qwen36.hpp - the Qwen3.6-35B-A3B backend's factory (MR-3).
//
// The backend itself lives in src/qwen35/q36_engine.cu: it wraps the existing Model + Engine, so its Session is the
// engine's own process/greedy/host_logits path and its state layout is untouched.  This header is the seam the
// registry needs; everything else about the backend stays internal.
#pragma once

#include <memory>
#include <string>

#include "strata/runtime/backend.hpp"

namespace strata::models {

/// Opens a qwen35moe file from the process's command line (`--model`, then the q36 engine's own flags).
std::unique_ptr<strata::runtime::ModelBackend> qwen36_open(const strata::runtime::OpenRequest& req, std::string& err);

/// The error a factory returns when a requested capability has no hook in the runtime contract yet and the caller
/// should take the model's own direct path instead (MR-3: MTP drafting, vision, checkpoints).
extern const char* const kNeedsLegacyPath;

}  // namespace strata::models
