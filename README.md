# SlenderEngine

**High-throughput local MoE and hybrid-attention LLM inference on consumer NVIDIA GPUs (8–16 GB VRAM).**

SlenderEngine is a performance-focused fork of [Strata](https://github.com/Niko1221/Strata) built for Ada (`sm_89`, RTX 40 series) and Blackwell (`sm_120`, RTX 50 series) GPUs. One unified `strata` binary runs **five model families** directly from standard GGUF and native NVFP4 `safetensors` checkpoints — without modifying model weights or silently trading away answer quality.

[Supported Models](#supported-models) · [Measured Benchmarks](#measured-benchmarks) · [Build from Source](#building-from-source) · [Quick Start (`strata`)](#quick-start-unified-strata-cli) · [Windows Easy Setup](#windows-one-click-setup) · [Quality Discipline (Q-STD)](#quality--verification-discipline-q-std)

---

## Highlights

- **One binary, five model families:** `strata --model <file-or-dir>` inspects checkpoint metadata and dispatches automatically to `qwen35moe`, `inkling2`, `minicpm5_moe`, `gemma4`, or the legacy `qwen4exp` (Qwen3.8-Flash-Next) pack path.
- **Consumer-GPU memory engineering:** Per-expert hot/cold tiering, Prompt-Arena Lending, committed-only expert caches, CPU/GPU hybrid execution, and strict VRAM/RAM reserves — verified down to **8 GB VRAM** with zero OOM and near-zero page-file writes.
- **Zero-loss speculative decoding:** DSpark and MTP drafters gated at **0-ULP `PASS-EXACT`** — every accepted draft token is bit-for-bit identical to plain target decoding (`--spec 1`).
- **Long context up to 262K:** PagedSparseKV (`q8_q4`), Split-K FlashDecoding, and Tensor-Core prompt attention (`sm_89` FP16-TC & `sm_120a` `mxf4nvf4` NVFP4-TC).
- **Strict Q-STD verification:** Every speed optimization is gated against bit-exact oracles and determinism checks; any option that alters output stays strictly opt-in and labeled.

---

## Supported Models

| Family (`--families`) | Model | Format / Quantization | Speculation | Max Verified Context | Placement |
|---|---|---|---|---|---|
| **`qwen35moe`** | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | GGUF `UD-Q4_K_M` (+ MTP) | MTP (`--mtp 2`) | **262K** (`q8_0` KV, 12 GB GPU + 32 GB RAM) | GPU expert pool + AVX2 CPU experts from mapped RAM |
| **`inkling2`** | Inkling-2-Mini | Native NVFP4 `safetensors` (or GGUF `UD-IQ4_XS`) | DSpark (`--spec 8`) | **262K** (PagedSparseKV `q8_q4`) | 8 / 10 / 12 / 16 GB VRAM tiers + Prompt-Arena Lending |
| **`minicpm5_moe`** | MiniCPM5-15B-A2.5B | GGUF **Pure Q8_0** (no lossy requant) | DSpark (`--spec 8`) | 32K native (512K RoPE), `q8_0` KV | Whole layers in VRAM + Prompt Loan + expert cache |
| **`gemma4`** | Gemma 4 26B-A4B | GGUF `UD-Q4_K_M` | — | **64K** (`q8_0` KV, 12 GB GPU) | Per-expert hot/cold tier + `dp4a` experts, exact dense/head |
| **`qwen4exp`** | Qwen3.8-Flash-Next | IQ3_S pack (SSD-streamed) | DFlash2 / MTP | **262K** (`int8` KV, 12 GB GPU + 32 GB RAM) | GPU expert cache + 10 GiB RAM cache + optional 2nd SSD |

---

## Measured Benchmarks

Every number below is **measured** and tagged with its exact GPU, OS, context, and flags. No estimates are mixed into benchmark tables. Where an opt-in lane fails our quality gate, it is explicitly marked as failing and kept off by default.

### 1. Inkling-2-Mini — RTX 5060 Ti 16 GB (`sm_120`, Linux, 1 GPU isolated, `SwapTotal: 0`)

Native NVFP4 `safetensors`, `3,072/3,072` experts resident at 16 GB, **12/12 `0-ULP PASS-EXACT`** (`--spec 8 == --spec 1`).

| Workload | Prompt | Prefill (`--spec 1`) | Plain (`--spec 1`) | DSpark (`--spec 8`) | Parity |
|---|---:|---:|---:|---:|---|
| `THINK` (`n=256`) | 29 | 185.0 tok/s | 73.7 tok/s | **114.8 tok/s** | `PASS-EXACT` |
| `CODE` (`n=256`) | 35 | 424.4 tok/s | 74.8 tok/s | **130.4 tok/s** | `PASS-EXACT` |
| `STRUCT` (`n=256`) | 39 | 468.8 tok/s | 74.8 tok/s | **156.9 tok/s** | `PASS-EXACT` |
| `PROSE` (`n=256`) | 26 | 176.1 tok/s | 75.1 tok/s | **107.9 tok/s** | `PASS-EXACT` |
| `LONG` (`n=128`) | 1,455 | **5,329.3 tok/s** | 68.0 tok/s | **80.4 tok/s** | `PASS-EXACT` |
| `4K` (`n=64`) | 4,096 | **5,513.6 tok/s** | 67.5 tok/s | **126.4 tok/s** | `PASS-EXACT` |
| `50K-COPY` (`n=128`) | 49,500 | **3,943.3 tok/s** | 52.8 tok/s | **62.3 tok/s** | `PASS-EXACT` |
| `50K-REASON` (`n=128`) | 49,452 | **3,900.2 tok/s** | 52.8 tok/s | **51.1 tok/s** | `PASS-EXACT` |

**8 / 10 / 12 GB VRAM Tiers** (RTX 5060 Ti simulated via `--expert-vram 9.0 / 7.0 / 5.0`, zero OOM, `4/4 PASS-EXACT`):

| VRAM Tier | Total VRAM | Workload | Plain (`--spec 1`) | DSpark (`--spec 8`) | Parity |
|---|---:|---|---:|---:|---|
| **12 GB** (`--expert-vram 9.0`) | 10.33 GiB | `CODE` 4K (`n=128`) | 27.8 tok/s | **40.3 tok/s** (+45%) | `PASS-EXACT` |
| **12 GB** (`--expert-vram 9.0`) | 10.33 GiB | `CODE` 32K (`n=64`) | — | **35.2 tok/s** (zero OOM) | — |
| **10 GB** (`--expert-vram 7.0`) | 8.33 GiB | `CODE` 4K (`n=128`) | 19.1 tok/s | **28.7 tok/s** (+50%) | `PASS-EXACT` |
| **8 GB** (`--expert-vram 5.0`) | 6.33 GiB | `CODE` 4K (`n=64`) | 10.4 tok/s | **14.9 tok/s** (+43%) | `PASS-EXACT` |

### 2. MiniCPM5-15B-A2.5B — RTX 5060 Ti 16 GB (`sm_120`, Linux, 1 GPU isolated)

Pure `Q8_0` GGUF (zero lossy on-load requantization) + `q8_0` KV + DSpark, **5/5 `0-ULP PASS-EXACT`**:

| Workload | Plain (`--spec 1`) | DSpark (`--spec 8`) | Notes |
|---|---:|---:|---|
| `THINK` (short) | 109.7 tok/s | **142.8 tok/s** | `PASS-EXACT` |
| `CODE` (short) | 109.5 tok/s | **145.7 tok/s** | `PASS-EXACT` |
| `4K` context | — | **92.6 tok/s** | `PASS-EXACT` |
| `4K` prefill (4,080 tokens) | **7,351.5 tok/s** | — | 555 ms total |
| 12 GB tier simulation | 12.9 tok/s | **32.0 tok/s** | 2.48× speedup |

### 3. Qwen3.6-35B-A3B — RTX 4070 Ti 12 GB (`sm_89`, Windows 11, i7-14700KF, 32 GB DDR5)

Unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, **262K context**, `q8_0` RAM-resident KV cache, thinking on. Full switch details in [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md).

| Metric | SlenderEngine (`--mtp 2`) | SlenderEngine (Plain) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers (decode) | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Decode after 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |
| Follow-up turn (after 50K) | **~0.2 s** (new tokens only) | 77.9–82.7 tok/s | 42 tok/s |
| Page-file writes | 0.00 GB/h | 0.00–0.01 GB/h (quiet PC) | 0.5–4.2 GB/h |

### 4. Gemma 4 26B-A4B — RTX 4070 Ti 12 GB (`sm_89`, Windows 11, CUDA 13.4)

Unsloth `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`, `--kv q8_0`, per-expert hot/cold tier (`>= 1,024 MiB` free VRAM & `<= 7.5 GiB` pinned host RAM enforced across all contexts up to 64K):

| Lane | Decode tok/s | Free VRAM | Pinned Host | Q-STD Verdict |
|---|---:|---:|---:|---|
| Baseline (whole-layer, exact GEMV, ctx 1K) | 13.9 | 1,099 MiB | 6.72 GiB | `PASS` (`KL 0.000`) |
| **Default (per-expert tier + `dp4a` experts, exact dense/head, ctx 1K)** | **25.2** | 1,103 MiB | 6.65 GiB | **`PASS` (`KL 0.000`, top-1 `1.000`, 24/24)** |
| Default lane at ctx 4K / 16K / **64K** | **20.0 / 20.6 / 14.6** | ≥ 1,039 MiB | ≤ 7.20 GiB | `PASS` |
| Opt-in `--fast` (`dp4a` dense + 262K tied head) | 39.9 | 1,023 MiB | 6.63 GiB | **`FAIL` (`KL 2.37`, top-1 `0.750`) — opt-in only** |
| llama.cpp on the same PC (reference) | 43.8–46.1 | — | — | — |

> **Current open gap on Gemma 4:** Prompt prefill is still single-row (`19.5 tok/s` at 1K vs llama.cpp's `2,898 tok/s` at 8K). Chunked prefill and fast FP32-activation Q8_0 dense/head GEMV are the next milestones for this family.

### 5. Qwen3.8-Flash-Next (Legacy Pack Path) — RTX 4070 Ti 12 GB (Windows 11, 32 GB DDR5)

IQ3_S, `--kv int8`, 262K context, 10 GiB RAM cache, thinking on, expert skipping off (3 runs each; full history in [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md)):

| Metric | Measured Speed |
|---|---:|
| Short answers | **42.8–44.1 tok/s** |
| After a 50K-token prompt | **36.6–43.0 tok/s** |
| Follow-up question | **34.1–39.6 tok/s** |
| Reading a 50K prompt | **2,864–2,881 tok/s** (2,064–2,145 with fork defaults) |
| Page-file writes / lowest free RAM | 0.00–0.01 GB/h · 2.7–2.8 GB free |

---

## Building from Source

Requires **CMake 3.24+**, **Ninja**, a C++20 compiler (MSVC 2022 on Windows, GCC/Clang on Linux), and **CUDA Toolkit** (13.0+ for `sm_120a`).

### Using `CMakePresets.json` (Recommended)

All presets build cleanly into `build/<preset-name>/` inside the repository (already git-ignored):

| Preset | Platform | CUDA Arch | Target Hardware |
|---|---|---|---|
| `win-sm89` | Windows | `89` | RTX 40 series (Ada) — run from **x64 Native Tools Command Prompt for VS 2022** |
| `linux-sm120` | Linux | `120a` | RTX 50 series (Blackwell, enables native `mxf4nvf4` Tensor Cores) |
| `multi-arch` | Windows / Linux | `89;120a` | Single binary supporting both RTX 40 and RTX 50 GPUs |

```bash
git clone --branch refactor/mm-runtime https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

cmake --list-presets

# Windows (inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-sm89
cmake --build --preset win-sm89

# Linux (RTX 50 series)
cmake --preset linux-sm120
cmake --build --preset linux-sm120
```

### Manual CMake Build (Other NVIDIA Architectures)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build
```

Run tests with:

```bash
ctest --test-dir build/win-sm89 --output-on-failure
```

---

## Quick Start: Unified `strata` CLI

The single `strata` binary auto-detects the model family from checkpoint metadata (`general.architecture` in GGUF or `config.json` in `safetensors` directories). `strata-q36` is also kept as a backwards-compatible wrapper.

```bash
# Check version and compiled model families
strata --version
strata --families
# -> qwen4exp qwen35moe inkling2 minicpm5_moe gemma4

# 1. Qwen3.6-35B-A3B (262K ctx + MTP on 12 GB GPU + 32 GB RAM)
strata --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --kv q8_0 --mtp 2 --serve

# 2. Inkling-2-Mini (Native NVFP4 + DSpark + PagedSparseKV 262K)
strata --model models/inkling2-mini-native --max-context 262144 --sparse-kv --drafter auto --spec 8 --serve

# 3. MiniCPM5-15B-A2.5B (Pure Q8_0 + DSpark)
strata --model models/MiniCPM5-15B-A2.5B-Q8_0.gguf --drafter auto --spec 8 --serve

# 4. Gemma 4 26B-A4B (Q-STD-clean default: q8_0 KV, per-expert tier, dp4a experts)
strata --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --max-context 65536 --kv q8_0 --serve
```

### Benchmarking without Starting a Server

```bash
strata --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --bench-pp 8 --bench-tg 48 --ctx 4096 --kv q8_0
```

### Model-Agnostic CLI Flags

All legacy/family-specific flags (`--inkling-kv`, `--inkling-sparse-kv`, `--expert-vram`, `--mtp`, `--spec`) remain fully supported. The unified aliases below work across families:

| Flag | Description |
|---|---|
| `--model <path>` | GGUF file or native `safetensors` checkpoint directory |
| `--config <file.json>` | Load flat JSON flag defaults (CLI arguments always override file values; unknown keys fail fast by name) |
| `--kv <fmt>` | KV cache format (`q8_0` / `int8`, `q4_0`, `q4_k`, `k8v4`, `fp16`, `f32`) |
| `--sparse-kv`, `--sparse-topk <N>` | Enable PagedSparseKV full-attention cache (default top-K: `16384`) |
| `--drafter <auto\|none\|mtp\|dspark\|path>` | Configure speculative drafter (`auto` discovers companion MTP/DSpark weights) |
| `--vram-budget <auto\|GiB>` | Routed-expert VRAM budget (`auto` sizes safely for the active card) |
| `--families` | List all model architectures compiled into this binary |

### Ready-to-Use Config Files (`examples/`)

Copy any starter config from [`examples/`](examples/) and override any flag on the command line:

- [`examples/strata.example.json`](examples/strata.example.json) — Qwen3.6-35B-A3B (262K + MTP)
- [`examples/strata.inkling2.json`](examples/strata.inkling2.json) — Inkling-2-Mini (NVFP4 + DSpark + PagedSparseKV)
- [`examples/strata.minicpm5.json`](examples/strata.minicpm5.json) — MiniCPM5-15B-A2.5B (Pure Q8_0 + DSpark)
- [`examples/strata.gemma4.json`](examples/strata.gemma4.json) — Gemma 4 26B-A4B (`q8_0` KV + 12 GB safe tier)

```bash
strata --config examples/strata.inkling2.json --model /path/to/inkling2-mini-native --vram-budget 9.0
```

---

## Windows One-Click Setup

For Windows users who want guided download, compilation, and launcher generation (requires Git for Windows, NVIDIA driver, 32 GB RAM):

- **Qwen3.6-35B-A3B:** Run `.\FAST-SETUP-35B.bat`, then launch with `.\run-qwen36-fast.bat`.
- **Qwen3.8-Flash-Next (IQ3_S):** Run `.\FAST-SETUP.bat` (recommend **10 GiB** RAM cache on 32 GB RAM, **No** for expert skipping), then launch with `.\run-fast.bat`.

The web chat UI opens at [http://127.0.0.1:8080](http://127.0.0.1:8080).

---

## Quality & Verification Discipline (Q-STD)

SlenderEngine separates **speed changes** from **output changes** using Q-STD ([docs/fork/QUALITY.md](docs/fork/QUALITY.md)):

- **`PASS-EXACT` (0 ULP):** Speculative decode must match plain target decoding token-for-token and bit-for-bit.
- **`PASS-NUMERICAL`:** Regrouped/Tensor-Core prompt paths are gated against reference controls on mean KL, KL99, worst-1% KL, and strict zero top-1 flips at `p_top >= 0.90`.
- **Opt-in only for quality-moving flags:** Any optimization that fails Q-STD (such as Gemma 4's `--fast` `dp4a` head at `KL 2.37`) is never enabled by default.
- **Bit-exact oracles & determinism:** Reference paths (`strata-g4ref`, Inkling host forward) act as permanent regression gates; repeated runs are verified for byte-identical logit SHA-256.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `cmake --preset win-sm89` cannot find `cl.exe` | Run from **x64 Native Tools Command Prompt for VS 2022** (or call `vcvars64.bat` first). |
| `strata` rejects a key in `--config` | The error names the invalid key; every key in `strata.json` must be a real CLI flag without leading `--` (keys starting with `//` or `_` are ignored as comments). |
| Model architecture not recognized | Run `strata --families` to verify the architecture is compiled into your build. |
| Port `8080` already in use | Pass `--port 8081` (or `--serve-port 8081`). |
| System paging / slowdown on 32 GB RAM | Close heavy background apps and lower `--vram-budget` or RAM cache size; more cache is not faster once Windows starts paging. |

---

## Documentation

- [FORK.md](FORK.md) — Fork architecture overview and engine changes
- [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md) — Flash-Next measurements and test conditions
- [docs/fork/QUALITY.md](docs/fork/QUALITY.md) — Q-STD verification method and verdicts
- [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md) — Qwen3.6-35B-A3B 12 GB tuning guide
- [docs/fork/MODEL-BACKENDS.md](docs/fork/MODEL-BACKENDS.md) — Multi-model backend contract and registry
- [docs/WEB_APP.md](docs/WEB_APP.md) · [docs/TAILSCALE.md](docs/TAILSCALE.md) · [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md)

---

## Credits & License

SlenderEngine is built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (forked from commit `c62d5e3`). Upstream credits for ggml / llama.cpp and foundational components are in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). Model weights belong to their respective authors (Qwen, Thinking Machines, OpenBMB, Google) and quantizers ([Unsloth](https://huggingface.co/unsloth)).

Code is [MIT licensed](LICENSE). Model weights and third-party components carry their own licenses.
