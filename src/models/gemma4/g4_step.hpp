// src/models/gemma4/g4_step.hpp - the decode step's device-side arguments and the one stream every launch uses
// (G1b-3b).
//
// WHY A STEP-ARGS STRUCT.  A CUDA graph re-reads its INPUT BUFFERS at replay time, but not its KERNEL ARGUMENTS: the
// values a kernel was launched with are frozen into the graph.  Everything a decode step changes - the token, the
// position, the KV slot it writes, the key range it attends over, the argmax - therefore has to be DATA in a device
// buffer that the kernels dereference, never a scalar argument (include/strata/core/graph.hpp:18-23 states the same
// rule for the Inkling 2 graphs, and ink2_kernels.hpp:97-102 is the precedent: a small `StepArgs` struct in device
// memory, one pinned mirror, one async copy each way).
//
// `pos` stays in device memory on purpose: G1d's paged KV needs a device-resident position to index top-K pages, and
// keeping it here means that work plugs into this graph without changing the contract.
#pragma once

#include <cstdint>

namespace strata::models::gemma4 {

/// One decode step's mutable state, in DEVICE memory (one allocation, one pinned mirror).  Every kernel that used to
/// take `tok` or a `pos`-derived scalar reads this instead, so one captured graph is valid for every position.
struct G4StepArgs {
    int32_t tok = 0;         // the token this step embeds
    int32_t pos = 0;         // the position it writes / attends from
    int32_t miss_flag = 0;   // 1 when a picked expert was cold (rho < 1): the host must redo this step eagerly
    int32_t argmax_id = 0;   // the step's greedy token, written by the device argmax
};

}  // namespace strata::models::gemma4
