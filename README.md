# SlenderEngine

**High-throughput local MoE & hybrid-attention LLM inference for consumer NVIDIA GPUs (8–16 GB VRAM).**

Run large Mixture-of-Experts models locally at full speed on a single consumer PC — **RTX 40 series (`sm_89`)** and **RTX 50 series (`sm_120`)** — using one unified `slenderengine` CLI. Standard GGUF and native NVFP4 `safetensors` checkpoints work out of the box without modifying your model files or silently degrading answer quality.

[Supported Models](#supported-models) · [Quick Start](#quick-start) · [Benchmarks](#measured-benchmarks) · [Setup & Config](#setup--configuration-guide) · [CLI Reference](#cli-reference) · [Troubleshooting](#troubleshooting)

---

## Supported Models

One `slenderengine` binary auto-detects the model family from your checkpoint metadata:

| Model | Architecture (`--families`) | Format | Speculative Drafting | Verified Context |
|---|---|---|---|---|
| **[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** | `qwen35moe` | GGUF (`UD-Q4_K_M` + MTP) | MTP (`--mtp 2`) | **262K** (`q8_0` KV, 12 GB GPU + 32 GB RAM) |
| **Inkling-2-Mini** | `inkling2` | Native NVFP4 `safetensors` / GGUF | DSpark (`--spec 8`) | **262K** (PagedSparseKV, 8–16 GB GPUs) |
| **MiniCPM5-15B-A2.5B** | `minicpm5_moe` | GGUF (**Pure Q8_0**) | DSpark (`--spec 8`) | **32K** native / 512K RoPE (`q8_0` KV) |
| **Gemma 4 26B-A4B** | `gemma4` | GGUF (`UD-Q4_K_M`) | — | **64K** (`q8_0` KV, 12 GB GPU) |
| **Qwen3.8-Flash-Next** | `qwen4exp` | IQ3_S pack (SSD-streamed) | DFlash2 / MTP | **262K** (`int8` KV, 12 GB GPU + 32 GB RAM) |

---

## Quick Start

### Option A — Windows One-Click Setup (Easiest for Beginners)

Requires **Windows 10/11**, an **NVIDIA GPU (8–16 GB)**, **32 GB RAM**, and [Git for Windows](https://git-scm.com/download/win). Setup automatically installs build tools, downloads the model, and generates a ready-to-click launcher:

```powershell
git clone --branch refactor/mm-runtime https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

# For Qwen3.6-35B-A3B (recommended for 12 GB GPU + 32 GB RAM):
.\FAST-SETUP-35B.bat
.\run-qwen36-fast.bat

# Or for Qwen3.8-Flash-Next (IQ3_S, SSD-streamed):
.\FAST-SETUP.bat
.\run-fast.bat
```

Open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser to start chatting.

### Option B — Build & Run with `slenderengine` CLI (Windows & Linux)

```bash
git clone --branch refactor/mm-runtime https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

# Build (Windows: run inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-sm89 && cmake --build --preset win-sm89        # RTX 40 series (Windows)
# cmake --preset linux-sm120 && cmake --build --preset linux-sm120 # RTX 50 series (Linux)

# Run any supported GGUF file or safetensors directory:
./build/win-sm89/slenderengine --model path/to/model.gguf --kv q8_0 --drafter auto --serve
```

Or copy [`examples/config.example.json`](examples/config.example.json) to `config.json`, edit `"model"`, and run:

```bash
./build/win-sm89/slenderengine --config config.json
```

---

## Measured Benchmarks

All numbers below are **measured** on real hardware (zero estimates mixed in) and gated under [Q-STD](docs/fork/QUALITY.md). Click any dropdown to inspect full tables.

<details>
<summary><strong>⚡ Inkling-2-Mini — RTX 5060 Ti 16 GB & 8 / 10 / 12 GB Tiers (156.9 tok/s decode · 5,513 tok/s 4K prefill)</strong></summary>

<br>

Measured on **RTX 5060 Ti 16 GB (`sm_120`, Linux, 1 GPU isolated, `SwapTotal: 0`)**, native NVFP4 `safetensors`, **12/12 `0-ULP PASS-EXACT`** (`--spec 8` bit-identical to `--spec 1`):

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

**8 / 10 / 12 GB VRAM Tiers** (`--vram-budget 9.0 / 7.0 / 5.0`, zero OOM, `4/4 PASS-EXACT`):

| VRAM Tier | Total VRAM | Workload | Plain (`--spec 1`) | DSpark (`--spec 8`) | Parity |
|---|---:|---|---:|---:|---|
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | `CODE` 4K (`n=128`) | 27.8 tok/s | **40.3 tok/s** (+45%) | `PASS-EXACT` |
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | `CODE` 32K (`n=64`) | — | **35.2 tok/s** (zero OOM) | — |
| **10 GB** (`--vram-budget 7.0`) | 8.33 GiB | `CODE` 4K (`n=128`) | 19.1 tok/s | **28.7 tok/s** (+50%) | `PASS-EXACT` |
| **8 GB** (`--vram-budget 5.0`) | 6.33 GiB | `CODE` 4K (`n=64`) | 10.4 tok/s | **14.9 tok/s** (+43%) | `PASS-EXACT` |

</details>

<details>
<summary><strong>⚡ MiniCPM5-15B-A2.5B Pure Q8_0 — RTX 5060 Ti 16 GB (145.7 tok/s decode · 7,351 tok/s 4K prefill)</strong></summary>

<br>

Measured on **RTX 5060 Ti 16 GB (`sm_120`, Linux, 1 GPU isolated)**, Pure `Q8_0` GGUF (zero lossy on-load requantization) + `q8_0` KV + DSpark, **5/5 `0-ULP PASS-EXACT`**:

| Workload | Plain (`--spec 1`) | DSpark (`--spec 8`) | Notes |
|---|---:|---:|---|
| `THINK` (short) | 109.7 tok/s | **142.8 tok/s** | `PASS-EXACT` |
| `CODE` (short) | 109.5 tok/s | **145.7 tok/s** | `PASS-EXACT` |
| `4K` context | — | **92.6 tok/s** | `PASS-EXACT` |
| `4K` prefill (4,080 tokens) | **7,351.5 tok/s** | — | 555 ms total |
| 12 GB tier simulation | 12.9 tok/s | **32.0 tok/s** | 2.48× speedup |

</details>

<details>
<summary><strong>⚡ Qwen3.6-35B-A3B (262K Context) — RTX 4070 Ti 12 GB (134 tok/s MTP · ~4,500 tok/s 50K prefill)</strong></summary>

<br>

Measured on **RTX 4070 Ti 12 GB (`sm_89`, Windows 11, i7-14700KF, 32 GB DDR5)**, Unsloth `UD-Q4_K_M`, **262K context**, `q8_0` RAM-resident KV cache, thinking on. Full details in [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md):

| Metric | SlenderEngine (`--mtp 2`) | SlenderEngine (Plain) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers (decode) | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Decode after 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |
| Follow-up turn (after 50K) | **~0.2 s** (new tokens only) | 77.9–82.7 tok/s | 42 tok/s |
| Page-file writes | 0.00 GB/h | 0.00–0.01 GB/h (quiet PC) | 0.5–4.2 GB/h |

</details>

<details>
<summary><strong>⚡ Gemma 4 26B-A4B (64K Context) — RTX 4070 Ti 12 GB (25.2 tok/s Q-STD clean · KL 0.000)</strong></summary>

<br>

Measured on **RTX 4070 Ti 12 GB (`sm_89`, Windows 11, CUDA 13.4)**, Unsloth `UD-Q4_K_M`, `--kv q8_0`, per-expert hot/cold tier (`>= 1,024 MiB` free VRAM & `<= 7.5 GiB` pinned RAM enforced up to 64K):

| Lane | Decode tok/s | Free VRAM | Pinned Host | Q-STD Verdict |
|---|---:|---:|---:|---|
| Baseline (whole-layer, exact GEMV, ctx 1K) | 13.9 | 1,099 MiB | 6.72 GiB | `PASS` (`KL 0.000`) |
| **Default (per-expert tier + `dp4a` experts, exact dense/head)** | **25.2** | 1,103 MiB | 6.65 GiB | **`PASS` (`KL 0.000`, top-1 `1.000`, 24/24)** |
| Default lane at ctx 4K / 16K / **64K** | **20.0 / 20.6 / 14.6** | ≥ 1,039 MiB | ≤ 7.20 GiB | `PASS` |
| Opt-in `--fast` (`dp4a` dense + 262K tied head) | 39.9 | 1,023 MiB | 6.63 GiB | **`FAIL` (`KL 2.37`, top-1 `0.750`) — opt-in only** |
| llama.cpp on the same PC (reference) | 43.8–46.1 | — | — | — |

> *Note:* Gemma 4 prompt prefill is currently single-row (`19.5 tok/s` at 1K vs llama.cpp's `2,898 tok/s` at 8K); chunked prefill and fast FP32-act Q8_0 dense/head GEMV are in progress.

</details>

<details>
<summary><strong>⚡ Qwen3.8-Flash-Next (262K Context, SSD-Streamed) — RTX 4070 Ti 12 GB (43–44 tok/s · 2,864 tok/s 50K prefill)</strong></summary>

<br>

Measured on **RTX 4070 Ti 12 GB (Windows 11, 32 GB DDR5)**, IQ3_S, `--kv int8`, 262K context, 10 GiB RAM cache, thinking on, expert skipping off (3 runs each; full history in [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md)):

| Metric | Measured Speed |
|---|---:|
| Short answers | **42.8–44.1 tok/s** |
| After a 50K-token prompt | **36.6–43.0 tok/s** |
| Follow-up question | **34.1–39.6 tok/s** |
| Reading a 50K prompt | **2,864–2,881 tok/s** (2,064–2,145 with defaults) |
| Page-file writes / lowest free RAM | 0.00–0.01 GB/h · 2.7–2.8 GB free |

</details>

---

## Setup & Configuration Guide

<details>
<summary><strong>1. Prerequisites & Building from Source (CMake Presets)</strong></summary>

<br>

You need **CMake 3.24+**, **Ninja**, a C++20 compiler (Visual Studio 2022 Build Tools on Windows, GCC/Clang on Linux), and **CUDA Toolkit** (13.0+ for RTX 50 / `sm_120a`).

| Preset | Platform | CUDA Arch | Best For |
|---|---|---|---|
| `win-sm89` | Windows | `89` | RTX 40 series (Ada) — run from **x64 Native Tools Command Prompt for VS 2022** |
| `linux-sm120` | Linux | `120a` | RTX 50 series (Blackwell, native NVFP4 Tensor Cores) |
| `multi-arch` | Windows / Linux | `89;120a` | Single binary supporting both RTX 40 and RTX 50 GPUs |

```bash
cmake --list-presets

# Windows (inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-sm89
cmake --build --preset win-sm89

# Linux (RTX 50 series)
cmake --preset linux-sm120
cmake --build --preset linux-sm120
```

Builds go cleanly into `build/<preset-name>/` inside the repository (already git-ignored). For other NVIDIA architectures (e.g. RTX 30 / `sm_86`):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build
```

Run tests with:

```bash
ctest --test-dir build/win-sm89 --output-on-failure
```

</details>

<details>
<summary><strong>2. Using <code>config.json</code> (Recommended for Daily Use)</strong></summary>

<br>

Instead of typing long commands every time, copy [`examples/config.example.json`](examples/config.example.json) to `config.json`:

```json
{
  "//": "Keys are CLI flags without leading '--'. Keys starting with '//' or '_' are comments.",
  "model": "models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
  "max-context": 32768,
  "kv": "q8_0",
  "drafter": "auto",
  "vram-budget": "auto",
  "serve": true,
  "gpu": "0"
}
```

Then run:

```bash
slenderengine --config config.json
```

- **Command-line flags always override `config.json`** (e.g. `slenderengine --config config.json --max-context 262144`).
- **Typo protection:** Unknown keys in `config.json` are refused immediately by name instead of being silently ignored.

</details>

<details>
<summary><strong>3. Choosing Settings for Your GPU (8 GB / 10 GB / 12 GB / 16 GB)</strong></summary>

<br>

- **16 GB VRAM (e.g. RTX 5060 Ti / 4080):** Leave `"vram-budget": "auto"` — Inkling-2-Mini NVFP4 and MiniCPM5-15B-A2.5B fit completely in VRAM.
- **12 GB VRAM (e.g. RTX 4070 Ti / 4070):** Leave `"vram-budget": "auto"` (or pass `--vram-budget 9.0` for Inkling-2-Mini to keep desktop headroom on Windows). Use `--kv q8_0` and close heavy background apps when running 262K context on 32 GB RAM.
- **8–10 GB VRAM (e.g. RTX 4060 / 3080 10 GB):** Pass `--vram-budget 7.0` (10 GB) or `--vram-budget 5.0` (8 GB) with `--kv q8_0` and `--max-context 4096` to `32768`.

</details>

---

## CLI Reference

<details>
<summary><strong>💻 Unified <code>slenderengine</code> Flags & Per-Model Examples</strong></summary>

<br>

### Common Flags

| Flag | Description |
|---|---|
| `--model <path>` | Path to a GGUF file or native `safetensors` checkpoint folder |
| `--config <file.json>` | Load default flags from JSON (CLI flags always override) |
| `--serve` | Start the local server (logs prefixed with `[server]`) |
| `--max-context <N>` | Context length (e.g. `32768`, `65536`, `262144`) |
| `--kv <fmt>` | KV cache format: `q8_0` / `int8`, `q4_0`, `q4_k`, `k8v4`, `fp16`, `f32` |
| `--sparse-kv`, `--sparse-topk <N>` | Enable PagedSparseKV full-attention cache (default top-K: `16384`) |
| `--drafter <auto\|none\|mtp\|dspark\|path>` | Enable or locate speculative drafter weights |
| `--vram-budget <auto\|GiB>` | Expert VRAM budget (`auto` sizes safely for your GPU) |
| `--bench-pp <N> --bench-tg <N>` | Run a quick prefill/decode benchmark without starting a server |
| `--families` / `--version` | List supported architectures / print engine version |

### Per-Model Examples

```bash
# Check compiled families
slenderengine --families
# -> qwen4exp qwen35moe inkling2 minicpm5_moe gemma4

# Qwen3.6-35B-A3B (262K ctx + MTP on 12 GB GPU + 32 GB RAM)
slenderengine --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --kv q8_0 --mtp 2 --serve

# Inkling-2-Mini (Native NVFP4 + DSpark + PagedSparseKV 262K)
slenderengine --model models/inkling2-mini-native --max-context 262144 --sparse-kv --drafter auto --spec 8 --serve

# MiniCPM5-15B-A2.5B (Pure Q8_0 + DSpark)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q8_0.gguf --drafter auto --spec 8 --serve

# Gemma 4 26B-A4B (Q-STD-clean default: q8_0 KV, per-expert tier, dp4a experts)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --max-context 65536 --kv q8_0 --serve

# Quick benchmark (no server)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --bench-pp 8 --bench-tg 48 --ctx 4096 --kv q8_0
```

</details>

<details>
<summary><strong>✅ Quality & Verification Discipline (Q-STD)</strong></summary>

<br>

SlenderEngine separates **speed changes** from **output changes** ([docs/fork/QUALITY.md](docs/fork/QUALITY.md)):

- **`PASS-EXACT` (0 ULP):** Speculative decode must match plain target decoding token-for-token and bit-for-bit.
- **`PASS-NUMERICAL`:** Regrouped/Tensor-Core prompt paths are gated on mean KL, KL99, worst-1% KL, and zero top-1 flips at `p_top >= 0.90`.
- **Opt-in only for quality-moving flags:** Any option that fails Q-STD (e.g. Gemma 4 `--fast`) is never enabled by default.
- **Bit-exact oracles & determinism:** Reference forwards act as permanent regression gates; repeated runs are verified for byte-identical logit SHA-256.

</details>

---

## Troubleshooting

<details>
<summary><strong>❓ Common Issues & Fixes</strong></summary>

<br>

| Problem | Fix |
|---|---|
| `cmake --preset win-sm89` cannot find `cl.exe` | Run from **x64 Native Tools Command Prompt for VS 2022** (or run `vcvars64.bat` first). |
| `slenderengine` rejects a key in `config.json` | The error names the bad key. Only valid CLI flag names (without `--`) are allowed; prefix comments with `//` or `_`. |
| Model architecture not recognized | Run `slenderengine --families` to confirm the architecture is compiled into your build. |
| Port `8080` is already in use | Pass `--port 8081` (or `--serve-port 8081`). |
| PC slows down or pages on 32 GB RAM | Close heavy background apps and lower `--vram-budget` or RAM cache size; more cache slows down once Windows starts paging. |

</details>

---

## Documentation & Credits

- **Docs:** [FORK.md](FORK.md) · [PERFORMANCE.md](docs/fork/PERFORMANCE.md) · [QUALITY.md](docs/fork/QUALITY.md) · [QWEN36-12GB.md](docs/fork/QWEN36-12GB.md) · [MODEL-BACKENDS.md](docs/fork/MODEL-BACKENDS.md) · [WEB_APP.md](docs/WEB_APP.md) · [SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md)
- **Credits:** SlenderEngine originally forked from [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (commit `c62d5e3`) and has since evolved into an independent multi-model engine. Model weights belong to their respective authors (Qwen, Thinking Machines, OpenBMB, Google) and quantizers ([Unsloth](https://huggingface.co/unsloth)).
- **License:** [MIT](LICENSE) (model weights carry their own licenses).
