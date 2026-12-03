// include/strata/models/minicpm5.hpp - MiniCPM5-15B-A2.5B backend factory.
//
// The backend lives beside the loader and host FP32 reference oracle in src/models/minicpm5/minicpm5.cu
// (namespace strata::mcpm5 + Mcpm5Backend/Mcpm5Session).
#pragma once

#include <memory>
#include <string>

#include "strata/runtime/backend.hpp"

namespace strata::models {

/// Opens a MiniCPM5 MoE GGUF file (`general.architecture == "minicpm5_moe"`) from `--model`.
std::unique_ptr<strata::runtime::ModelBackend> minicpm5_open(const strata::runtime::OpenRequest& req, std::string& err);

}  // namespace strata::models
