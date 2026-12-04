# SlenderEngine

**Run big local AI models fast on a normal NVIDIA graphics card (8–16 GB VRAM).**

SlenderEngine lets you run large open-weight AI models right on your own PC — no cloud subscription, no giant workstation required. It works with standard GGUF and `safetensors` model files directly, keeps your model files untouched, and focuses on giving you **real speed without quietly hurting answer quality**.

[Supported Models](#supported-models) · [Quick Start](#quick-start) · [Speed & Benchmarks](#speed--benchmarks) · [Setup & Config](#setup--config-guide) · [Commands](#commands) · [Troubleshooting](#troubleshooting)

---

## Supported Models

You only need one program (`slenderengine`). Point it at a model file and it figures out the rest automatically:

| Model | File Format | Draft Speedup | Max Tested Context |
|---|---|---|---|
| **[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** | GGUF (`UD-Q4_K_M`) | Built-in (`--mtp 2`) | **262K tokens** (12 GB GPU + 32 GB RAM) |
| **Inkling-2-Mini** | Native NVFP4 `safetensors` / GGUF | DSpark (`--spec 8`) | **262K tokens** (works on 8–16 GB GPUs) |
| **MiniCPM5-15B-A2.5B** | GGUF (Pure `Q8_0`) | DSpark (`--spec 8`) | **32K** native / 512K extended |
| **Gemma 4 26B-A4B** | GGUF (`UD-Q4_K_M`) | — | **64K tokens** (12 GB GPU) |
| **Qwen3.8-Flash-Next** | IQ3_S (streamed from SSD) | Built-in | **262K tokens** (12 GB GPU + 32 GB RAM) |

---

## Quick Start

### Option 1 — Windows One-Click Setup (Easiest)

If you're on **Windows 10/11** with an **NVIDIA GPU (8–16 GB)**, **32 GB RAM**, and [Git for Windows](https://git-scm.com/download/win), the setup script handles everything for you (downloading the model, installing build tools, compiling, and creating a double-click launcher):

```powershell
git clone --branch refactor/mm-runtime https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

# Recommended for 12 GB GPU + 32 GB RAM (Qwen3.6-35B-A3B):
.\FAST-SETUP-35B.bat
.\run-qwen36-fast.bat

# Or for Qwen3.8-Flash-Next (streams from SSD):
.\FAST-SETUP.bat
.\run-fast.bat
```

Once it finishes loading, open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser and start chatting.

### Option 2 — Build & Run Yourself (Windows & Linux)

```bash
git clone --branch refactor/mm-runtime https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

# Build for your GPU:
# Windows (open "x64 Native Tools Command Prompt for VS 2022" first):
cmake --preset win-sm89 && cmake --build --preset win-sm89          # RTX 40 series (Windows)
# Linux:
# cmake --preset linux-sm120 && cmake --build --preset linux-sm120 # RTX 50 series (Linux)

# Start chatting with any supported model:
./build/win-sm89/slenderengine --model path/to/model.gguf --kv q8_0 --drafter auto --serve
```

Want to save your favorite settings so you don't type them every time? Copy [`examples/config.example.json`](examples/config.example.json) to `config.json`, change `"model"` to your file path, and run:

```bash
./build/win-sm89/slenderengine --config config.json
```

---

## Speed & Benchmarks

All numbers below were **measured on real consumer PCs** (no estimates). Click any model below to see the full numbers.

<details>
<summary><strong>⚡ Inkling-2-Mini — RTX 5060 Ti 16 GB & 8 / 10 / 12 GB GPUs (up to 156.9 tok/s · 5,513 tok/s prompt read)</strong></summary>

<br>

Tested on an **RTX 5060 Ti 16 GB (Linux)** using native NVFP4 weights:

| Task | Prompt Length | Prompt Read Speed | Normal Writing Speed | With Draft Speedup (`--spec 8`) | Answer Quality |
|---|---:|---:|---:|---:|---|
| Reasoning (`THINK`) | 29 | 185.0 tok/s | 73.7 tok/s | **114.8 tok/s** | Bit-exact |
| Coding (`CODE`) | 35 | 424.4 tok/s | 74.8 tok/s | **130.4 tok/s** | Bit-exact |
| JSON (`STRUCT`) | 39 | 468.8 tok/s | 74.8 tok/s | **156.9 tok/s** | Bit-exact |
| Writing (`PROSE`) | 26 | 176.1 tok/s | 75.1 tok/s | **107.9 tok/s** | Bit-exact |
| Medium Context (`1.5K`) | 1,455 | **5,329.3 tok/s** | 68.0 tok/s | **80.4 tok/s** | Bit-exact |
| `4K` Context | 4,096 | **5,513.6 tok/s** | 67.5 tok/s | **126.4 tok/s** | Bit-exact |
| `50K` Copy | 49,500 | **3,943.3 tok/s** | 52.8 tok/s | **62.3 tok/s** | Bit-exact |
| `50K` Reasoning | 49,452 | **3,900.2 tok/s** | 52.8 tok/s | **51.1 tok/s** | Bit-exact |

**Smaller GPUs (8 GB / 10 GB / 12 GB VRAM)** — tested with strict memory limits, zero out-of-memory crashes:

| GPU Size | Memory Used | Task | Normal Speed | With Draft Speedup | Answer Quality |
|---|---:|---|---:|---:|---|
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`4K`) | 27.8 tok/s | **40.3 tok/s** | Bit-exact |
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`32K`) | — | **35.2 tok/s** | Bit-exact |
| **10 GB** (`--vram-budget 7.0`) | 8.33 GiB | Coding (`4K`) | 19.1 tok/s | **28.7 tok/s** | Bit-exact |
| **8 GB** (`--vram-budget 5.0`) | 6.33 GiB | Coding (`4K`) | 10.4 tok/s | **14.9 tok/s** | Bit-exact |

</details>

<details>
<summary><strong>⚡ MiniCPM5-15B-A2.5B — RTX 5060 Ti 16 GB (up to 145.7 tok/s · 7,351 tok/s prompt read)</strong></summary>

<br>

Tested on an **RTX 5060 Ti 16 GB (Linux)** using full `Q8_0` weights (no extra compression on load):

| Task | Normal Speed | With Draft Speedup (`--spec 8`) | Answer Quality |
|---|---:|---:|---|
| Reasoning (`THINK`) | 109.7 tok/s | **142.8 tok/s** | Bit-exact |
| Coding (`CODE`) | 109.5 tok/s | **145.7 tok/s** | Bit-exact |
| `4K` Context | — | **92.6 tok/s** | Bit-exact |
| Reading a `4K` prompt | **7,351.5 tok/s** | — | 0.55 s total |
| 12 GB GPU limit | 12.9 tok/s | **32.0 tok/s** | Bit-exact |

</details>

<details>
<summary><strong>⚡ Qwen3.6-35B-A3B (262K Context) — RTX 4070 Ti 12 GB (134 tok/s · ~4,500 tok/s 50K prompt read)</strong></summary>

<br>

Tested on **Windows 11 (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5)** with thinking on and 262K context. Full details in [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md):

| Task | SlenderEngine (Draft On) | SlenderEngine (Normal) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Answering after a 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |
| Follow-up question (after 50K) | **~0.2 s** | 77.9–82.7 tok/s | 42 tok/s |
| Disk paging | 0.00 GB/h | 0.00–0.01 GB/h | 0.5–4.2 GB/h |

</details>

<details>
<summary><strong>⚡ Gemma 4 26B-A4B (64K Context) — RTX 4070 Ti 12 GB (25.2 tok/s · bit-exact)</strong></summary>

<br>

Tested on **Windows 11 (RTX 4070 Ti 12 GB)** with `q8_0` memory cache (always leaves at least 1 GB VRAM free for Windows):

| Mode | Writing Speed | Free VRAM | Answer Quality |
|---|---:|---:|---|
| Baseline | 13.9 tok/s | 1,099 MiB | Bit-exact |
| **Default mode (`1K` context)** | **25.2 tok/s** | 1,103 MiB | **Bit-exact** |
| Default mode (`4K` / `16K` / `64K` context) | **20.0 / 20.6 / 14.6 tok/s** | ≥ 1,039 MiB | Bit-exact |
| Opt-in `--fast` mode | 39.9 tok/s | 1,023 MiB | **Changes answers — off by default** ([details](docs/fork/QUALITY.md)) |
| llama.cpp on the same PC (for reference) | 43.8–46.1 tok/s | — | — |

> *Work in progress:* Gemma 4 prompt reading is currently single-token (`19.5 tok/s` at 1K vs llama.cpp's `2,898 tok/s`); fast batched prompt reading is coming next.

</details>

<details>
<summary><strong>⚡ Qwen3.8-Flash-Next (262K Context, SSD-Streamed) — RTX 4070 Ti 12 GB (43–44 tok/s · 2,864 tok/s 50K read)</strong></summary>

<br>

Tested on **Windows 11 (RTX 4070 Ti 12 GB, 32 GB DDR5)** with a 10 GiB RAM cache and thinking on (more in [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md)):

| Task | Measured Speed |
|---|---:|
| Short answers | **42.8–44.1 tok/s** |
| Answering after a 50K prompt | **36.6–43.0 tok/s** |
| Follow-up question | **34.1–39.6 tok/s** |
| Reading a 50K prompt | **2,864–2,881 tok/s** (2,064–2,145 with defaults) |
| Disk paging / lowest free RAM | 0.00–0.01 GB/h · 2.7–2.8 GB free |

</details>

---

## Setup & Config Guide

<details>
<summary><strong>🛠️ Building from Source (Step-by-Step)</strong></summary>

<br>

You need **CMake 3.24+**, **Ninja**, **CUDA Toolkit** (13.0+ for RTX 50 cards), and a C++ compiler (Visual Studio 2022 Build Tools on Windows, GCC/Clang on Linux).

Pick the build preset that matches your GPU:

| Preset | OS | GPU |
|---|---|---|
| `win-sm89` | Windows | RTX 40 series (run from **x64 Native Tools Command Prompt for VS 2022**) |
| `linux-sm120` | Linux | RTX 50 series |
| `multi-arch` | Windows / Linux | Builds one binary that works on both RTX 40 and RTX 50 cards |

```bash
# Windows (inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-sm89
cmake --build --preset win-sm89

# Linux (RTX 50 series)
cmake --preset linux-sm120
cmake --build --preset linux-sm120
```

Your compiled program appears in `build/<preset-name>/slenderengine`. For older NVIDIA GPUs (like RTX 30 series, arch `86`):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build
```

</details>

<details>
<summary><strong>⚙️ Using <code>config.json</code> (Save Your Settings)</strong></summary>

<br>

Copy [`examples/config.example.json`](examples/config.example.json) to `config.json`:

```json
{
  "//": "Lines starting with '//' or '_' are comments.",
  "model": "models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
  "max-context": 32768,
  "kv": "q8_0",
  "drafter": "auto",
  "vram-budget": "auto",
  "serve": true,
  "gpu": "0"
}
```

Then just run:

```bash
slenderengine --config config.json
```

- Any flag you type on the command line overrides `config.json` (for example: `slenderengine --config config.json --max-context 262144`).
- If you make a typo in a setting name, `slenderengine` tells you immediately instead of silently ignoring it.

</details>

<details>
<summary><strong>🎮 Recommended Settings by GPU Size (8 GB / 10 GB / 12 GB / 16 GB)</strong></summary>

<br>

- **16 GB GPU (RTX 5060 Ti, 4080, etc.):** Leave `"vram-budget": "auto"` — Inkling-2-Mini and MiniCPM5-15B fit completely in VRAM.
- **12 GB GPU (RTX 4070 Ti, 4070, 3060 12 GB):** Leave `"vram-budget": "auto"` (or `--vram-budget 9.0` for Inkling-2-Mini so Windows stays smooth). Keep `"kv": "q8_0"` and close heavy browser tabs when using huge contexts on 32 GB RAM.
- **8–10 GB GPU (RTX 4060, 3080 10 GB, etc.):** Set `--vram-budget 7.0` (10 GB) or `--vram-budget 5.0` (8 GB), `"kv": "q8_0"`, and start with `--max-context 4096` to `32768`.

</details>

---

## Commands

<details>
<summary><strong>💻 Common Flags & Copy-Paste Examples</strong></summary>

<br>

| Flag | What it does |
|---|---|
| `--model <path>` | Path to your `.gguf` file or `safetensors` model folder |
| `--config <file.json>` | Load saved settings from a JSON file |
| `--serve` | Start the local chat/API server (logs show `[server]`) |
| `--max-context <N>` | How much conversation memory to allow (e.g. `32768`, `65536`, `262144`) |
| `--kv <fmt>` | Memory compression for conversation history (`q8_0` is the recommended default) |
| `--sparse-kv` | Long-memory mode for Inkling-2-Mini (keeps 262K fast on small GPUs) |
| `--drafter <auto\|none\|path>` | Turn draft speedup on (`auto`), off (`none`), or point to a drafter folder |
| `--vram-budget <auto\|GiB>` | Limit how much GPU memory the model uses (`auto` sizes safely for your card) |
| `--bench-pp <N> --bench-tg <N>` | Run a quick speed test without starting the web server |
| `--families` / `--version` | Show supported models / engine version |

### Copy-Paste Examples

```bash
# Qwen3.6-35B-A3B (262K context on 12 GB GPU + 32 GB RAM)
slenderengine --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --kv q8_0 --mtp 2 --serve

# Inkling-2-Mini (Native NVFP4 + draft speedup + 262K long-memory mode)
slenderengine --model models/inkling2-mini-native --max-context 262144 --sparse-kv --drafter auto --spec 8 --serve

# MiniCPM5-15B-A2.5B (Pure Q8_0 + draft speedup)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q8_0.gguf --drafter auto --spec 8 --serve

# Gemma 4 26B-A4B (up to 64K on 12 GB GPU)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --max-context 65536 --kv q8_0 --serve

# Quick speed test (no server)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --bench-pp 8 --bench-tg 48 --ctx 4096 --kv q8_0
```

</details>

<details>
<summary><strong>✅ How We Protect Answer Quality</strong></summary>

<br>

Speed tricks are only worth using if the model still gives the right answers:

- **Bit-exact by default:** Our draft speedups are tested token-for-token so every accepted token is bit-for-bit identical to running without them.
- **Rounding-level loss only when clearly tested:** Where fast math changes floating-point addition order (such as fast prompt reading), we verify it stays at rounding-level loss with no accuracy drop. Read [docs/fork/QUALITY.md](docs/fork/QUALITY.md) for the full technical methodology and numbers.
- **No sneaky shortcuts:** Anything that noticeably changes answers (like Gemma 4's `--fast` mode) is turned **off by default** and clearly labeled.

</details>

---

## Troubleshooting

<details>
<summary><strong>❓ Quick Fixes for Common Problems</strong></summary>

<br>

| Problem | Fix |
|---|---|
| `cmake --preset win-sm89` can't find `cl.exe` | Open **x64 Native Tools Command Prompt for VS 2022** instead of plain PowerShell. |
| `slenderengine` rejects a line in `config.json` | Check the spelling of the setting name shown in the error (or start comments with `//`). |
| Model not recognized | Run `slenderengine --families` to check which models are included in your build. |
| Port `8080` is already in use | Add `--port 8081` to your command. |
| PC feels sluggish on 32 GB RAM | Close heavy apps (browsers/games) or lower `--vram-budget` / `--max-context`. |

</details>

---

## Deep-Dive Docs & Credits

- **Technical Docs:** [Architecture & Changes](FORK.md) · [Quality Testing Methodology](docs/fork/QUALITY.md) · [Qwen3.6 12 GB Tuning](docs/fork/QWEN36-12GB.md) · [Full Performance History](docs/fork/PERFORMANCE.md) · [Model Backends](docs/fork/MODEL-BACKENDS.md) · [Web App](docs/WEB_APP.md) · [Manual Build Guide](docs/SOURCE_INSTALL.md)
- **Credits:** SlenderEngine originally forked from [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (`c62d5e3`) and has since grown into an independent multi-model engine. Model weights belong to their respective creators (Qwen, Thinking Machines, OpenBMB, Google) and quantizers ([Unsloth](https://huggingface.co/unsloth)).
- **License:** [MIT](LICENSE) (model weights carry their own licenses).
