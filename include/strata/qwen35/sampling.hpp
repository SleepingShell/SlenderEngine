// include/strata/qwen35/sampling.hpp - the q36 engine's include path for the host sampler, kept as a shim after MR-2
// moved the implementation to include/strata/runtime/sampling.hpp (one sampler for every model backend).
//
// Nothing in this file is qwen35-specific any more; it exists so src/models/qwen36/qwen36_engine.cu,
// src/qwen35/sampling_test.cpp and any out-of-tree caller keep compiling without an include change at the same time
// as the move.
#pragma once

#include "strata/runtime/sampling.hpp"

namespace strata::qwen35 {

using strata::runtime::Sampling;
using strata::runtime::apply_penalties;
using strata::runtime::penalty_history_start;
using strata::runtime::draw_cands;
using strata::runtime::sample;

}  // namespace strata::qwen35
