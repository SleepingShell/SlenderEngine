// include/strata/runtime/backend.hpp - the model-backend contract (MR-3).
//
// Three layers: this contract (A), the model backends (B: src/models/<family>), and the shared execution
// infrastructure (C: src/runtime, src/memory, kernels, prefill, artifact).  The contract exists so the runtime can
// drive any model without knowing its mathematics:
//
//   * a backend identifies itself by the GGUF architecture it runs (`general.architecture`), loads and places the
//     model, and hands the runtime `Session`s;
//   * a Session owns every architecture-specific byte of state - the attention cache, the recurrent state, the loop
//     bank, whatever the model needs - and offers prompt prefill, stateful token steps and a logit row;
//   * nothing else.  There is no layer list, no graph DSL and no universal step order here: a backend builds its own
//     order (Inkling's prelude/loop/post-loop, Qwen's GDN/attention stack) and the runtime only coordinates.
//
// Cost rule (MR amendment 3): the virtual surface is O(1) per prompt chunk and per decode window, never per layer,
// per expert or per kernel.  A backend's hot path must not cross these calls.
//
// The signatures mirror the q36 engine's existing shapes on purpose (Engine::Group is Row; Engine::process is
// prefill/step; Engine::greedy and rows_pick are pick; host_logits_row is logits), so the Qwen adapter is a rename
// rather than a redesign and can be proven bitwise.
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace strata::runtime {

struct BackendInfo {
    const char* arch;    ///< GGUF general.architecture, e.g. "qwen35moe", "inkling2"
    const char* title;   ///< the model family's name, for logs and --families
};

struct BackendCaps {
    int max_slots = 1;          ///< sessions that can decode together
    bool batching = false;      ///< step() may carry rows of several sessions in one window
    bool speculative = false;   ///< the backend has draft/verify hooks of its own
    bool vision = false;        ///< image rows may be fed
    bool prompt_cancel = true;  ///< a prefill sink may return false to stop the read
};

/// One decode row: a session and the 1..2 tokens it consumes (2 only inside a draft-verification window).
struct Row {
    int session = 0;
    int32_t tok[2] = {0, 0};
    int n = 1;
};

/// A prompt chunk boundary.  Return false to stop the read; the tokens read so far stay in the session.
class ChunkSink {
public:
    virtual ~ChunkSink() = default;
    virtual bool on_chunk(int64_t done) = 0;
};

class Session {
public:
    virtual ~Session() = default;
    /// The backend's slot index this session represents.
    virtual int slot() const = 0;
    /// Tokens the session holds (its next step's position).
    virtual int64_t position() const = 0;
    /// Read `n` prompt tokens from `position()`, reporting each chunk to `sink`; false on a load/step failure.
    virtual bool prefill(const int32_t* ids, int64_t n, ChunkSink& sink) = 0;
    /// One window over `rows` (all on this session's backend); the picks are in pick().
    virtual bool step(const Row* rows, int n_rows) = 0;
    /// The greedy pick of row `row` from the last step / prefill (the device argmax, no host logits needed).
    virtual int32_t pick(int row) const = 0;
    /// Copy row `row` of the last step's logits to `dst` (n floats; the vocabulary's size when n >= vocab()).
    virtual bool logits(int row, float* dst, int64_t n) const = 0;
    /// This session's state to a fresh sequence; the weights stay.
    virtual void reset() = 0;
};

class ModelBackend {
public:
    virtual ~ModelBackend() = default;
    virtual const BackendInfo& info() const = 0;
    /// What the scheduler may assume (a small value: five fields, read once per request, never per step).
    virtual BackendCaps caps() const = 0;
    virtual int64_t vocab() const = 0;
    virtual int slots() const = 0;
    /// A session handle for `slot` (0 <= slot < slots()); owned by the backend, stable for its life.
    virtual Session* session(int slot) = 0;
    /// Every session to a fresh sequence (a new request on any slot).
    virtual void reset_all() = 0;
    /// Waits until the backend's queued work is done (the plain modes' timings; a host-only backend does nothing).
    virtual void sync() {}
    /// The backend's own counters, for the gates (`report(stderr)` before exit).
    virtual void report(std::FILE*) {}
};

/// What a factory gets: the process's command line (a backend reads the flags it knows; the q36 path already parses
/// its own).  A factory that cannot open the model returns nullptr and fills `err`.
struct OpenRequest {
    int argc = 0;
    char** argv = nullptr;
};

using BackendFactory = std::unique_ptr<ModelBackend> (*)(const OpenRequest&, std::string& err);

}  // namespace strata::runtime
