# SlenderEngine

**Run big local AI models fast on a normal NVIDIA graphics card (8–16 GB VRAM).**

SlenderEngine runs large open-weight AI models directly on your own PC — no cloud subscription, no workstation required. It loads standard GGUF and `safetensors` files directly without modifying your weights, and gives you real speed without quietly hurting answer quality.

[Supported Models](#supported-models) · [Quick Start](#quick-start) · [Speed & Benchmarks](#speed--benchmarks) · [Answer Quality](#answer-quality) · [Configuration & CLI](#configuration--cli) · [Troubleshooting](#troubleshooting)

---

## Supported Models

One program (`slenderengine`) runs all six models — point it at a model file and it handles the rest automatically:

| Model | Recommended PC | Max Tested Context | Top Measured Speed |
|---|---|---|---|
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** | 8–16 GB GPU · 32 GB RAM · SSD (vision + multi-GPU) | **1M tokens** (256K in VRAM · 128K on 8 GB) | **130–144 tok/s** (Q4) · **72.3 tok/s** (Q8) · **320 tok/s** 4× GPU (RTX 5060 Ti 16 GB) |
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** | 12 GB+ GPU · 32 GB RAM | **262K tokens** | **134 tok/s** (RTX 4070 Ti 12 GB) |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/inkling-dark.png"><source media="(prefers-color-scheme: light)" srcset="docs/media/models/inkling-light.png"><img src="docs/media/models/inkling-light.png" width="16" height="16" align="absmiddle" alt=""></picture> **Inkling-2-Mini** | 8–16 GB GPU | **262K tokens** | **156.9 tok/s** (RTX 5060 Ti 16 GB) |
| <img src="docs/media/models/minicpm.png" width="16" height="16" align="absmiddle" alt=""> **MiniCPM5-15B-A2.5B** | 12–16 GB GPU | **32K** (512K extended) | **145.7 tok/s** (RTX 5060 Ti 16 GB) |
| <img src="docs/media/models/gemma4.png" width="16" height="16" align="absmiddle" alt=""> **Gemma 4 26B-A4B** | 12 GB+ GPU | **64K tokens** | **25.2 tok/s** (RTX 4070 Ti 12 GB) |
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **Qwen3.8-Flash-Next** | 12 GB+ GPU · 32 GB RAM · SSD | **262K tokens** | **44.1 tok/s** (RTX 4070 Ti 12 GB) |

---

## Quick Start

Requires an **NVIDIA GPU (8–16 GB)** and [Git](https://git-scm.com/downloads). Run the interactive setup wizard — it detects your GPU and RAM, lets you pick any model above, builds the engine if needed, and creates a ready-to-run launcher:

```powershell
git clone https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

.\SETUP.bat                      # Windows
# python3 tools/slender_setup.py  # Linux
```

Run the launcher setup created (for example `.\run-qwen36-fast.bat` or `./run-inkling2.sh`) and open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser to start chatting.

**Picking settings for your GPU:**
- **16 GB GPU** (RTX 5060 Ti, 4080, etc.): Leave `--vram-budget auto` — Inkling-2-Mini and MiniCPM5-15B fit completely in VRAM.
- **12 GB GPU** (RTX 4070 Ti, 4070, 3060 12 GB): Leave `--vram-budget auto` (or `9.0` for Inkling-2-Mini so Windows stays smooth) with `--kv q8_0`.
- **8–10 GB GPU** (RTX 4060, 3080 10 GB, etc.): Use `--vram-budget 7.0` (10 GB) or `5.0` (8 GB) with `--kv q8_0` and `4K–32K` context.

<details>
<summary><strong>Manual build from source (CMake presets for Windows & Linux)</strong></summary>

<br>

Requires **CMake 3.24+**, **Ninja**, **CUDA Toolkit** (13.0+ for RTX 50 cards), and a C++ compiler (Visual Studio 2022 Build Tools on Windows, GCC/Clang on Linux).

| Preset | OS | GPU |
|---|---|---|
| `win-sm89` | Windows | RTX 40 series (open **x64 Native Tools Command Prompt for VS 2022** first) |
| `linux-sm120` | Linux | RTX 50 series |
| `multi-arch` | Windows / Linux | Builds one binary for both RTX 40 and RTX 50 cards |

```bash
# Windows (inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-sm89 && cmake --build --preset win-sm89

# Linux (RTX 50 series)
cmake --preset linux-sm120 && cmake --build --preset linux-sm120
```

The compiled binary is at `build/<preset-name>/slenderengine`. For older NVIDIA cards (e.g. RTX 30 series, arch `86`):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build
```

</details>

---

## Speed & Benchmarks

All numbers below were **measured on real consumer PCs** (no estimates). *Higher `tok/s` (tokens per second) means faster reading and writing — ~15–20 tok/s is already faster than most people read.* Click any model to expand its full table.

<details>
<summary><img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> <strong>Qwen4-35B-A3B (1M Context · Vision · Multi-User & Multi-GPU)</strong> — RTX 5060 Ti 16 GB (up to 144 tok/s Q4 · 72.3 tok/s Q8 · 5,005 tok/s prompt read · 320 tok/s on 4 GPUs)</summary>

<br>

Tested on **RTX 5060 Ti 16 GB (Linux)** with fast SSD lookup-table streaming (`5.3 s` load vs `185 s`), overlapped expert fetching, and built-in image reading:

| Mode | Measured Speed | vs llama.cpp (Q8: 29.2 tok/s) | Answer Quality |
|---|---:|---:|---|
| Single user (`UD-Q4_K_M` + draft speedup) | **130–144 tok/s** | — | Bit-exact final output |
| Prompt read (`UD-Q4_K_M`, `4K` tokens) | **3,710 tok/s** (3,828 pure) | — | Bit-exact |
| Single user (`Q8_0` normal, `4K` context) | **43.4 tok/s** | 1.49× | Bit-exact |
| Single user (`Q8_0` + `Q8` draft speedup) | **57.7–58.6 tok/s** | 2.01× | Bit-exact |
| Single user (`Q8_0` + compact `Q4` draft speedup) | **65.6 tok/s** | 2.25× | Bit-exact final output |
| `12 GB` GPU memory limit (`Q8_0`, RTX 4070 Ti equiv.) | **53.0 tok/s** | 1.82× | Bit-exact final output |
| Prompt read (`Q8_0`, `4K` tokens) | **2,129 tok/s** (2,156 pure) | — | Bit-exact |
| Multi-user server (`1×` GPU, `Q8_0`, `4` / `8` / `12` chats) | **95.0 / 178.3 / 187.4 tok/s** (219+ shared prefix) | — | Bit-exact |
| Multi-GPU (`4×` RTX 5060 Ti, `Q8_0`, single / 12 chats / 4K read) | **141.5 / 703.4 / 3,393 tok/s** | — | Bit-exact |
| **`4×` GPUs, `Q8_0`, split across cards (1 user + draft)** | **287.3 tok/s** (first token `33.0 ms`) | — | Bit-exact |
| **`4×` GPUs, `UD-Q4_K_M`, split across cards (1 user + draft)** | **320.4 tok/s** (first token `30.9 ms`) | — | Bit-exact |
| **`4×` GPUs, `UD-Q4_K_M` prompt read (split across cards, 4K tokens)** | **5,005 tok/s** (5,041 pure) | — | Bit-exact |
| **`2×` GPUs, `UD-Q4_K_M`, split across cards (1 user + draft)** | **245.6 tok/s** | — | Bit-exact |
| **`4×` GPUs, `UD-Q4_K_M`, 8 chats** | **501.0 tok/s** | — | Bit-exact |
| **Prompt read, `UD-Q4_K_M` (`4K` tokens, faster prompt path)** | **3,875 tok/s** (3,973 pure, +42% vs before) | — | Bit-exact |
| **Short prompt, `Q8_0`, first answer (fast start)** | **86.8 tok/s** (was 56.0, +55%) | — | Bit-exact |
| Image reading (`mmproj-F16` on GPU) | **23 ms** (256 px) / **216 ms** (1024 px) | — | Verified end-to-end |

- **Long context with `int8` memory:** Up to **256K tokens** fits completely inside 16 GB VRAM. Full **1M native context** runs smoothly using 10.3 GiB of system RAM while leaving ~3,000 expert slots in VRAM (~1,770 on 12 GB GPUs).
- **Use a different lookup table (engram):** every quant keeps its big n-gram lookup table in its second file. Unsloth also offers that table on its own at a few precisions, so you can give the model a better or smaller one without downloading it twice. Point `--ple-gguf` at the file you downloaded and the engine reads it, even when the quant's own second file is missing. If you would rather put it in the quant's place, `tools/stamp_gguf_split.py` marks it as the second part of the model for you.
- **8 GB / 12 GB & Multi-GPU presets:** Ready-to-run configs at [`config.qwen4-8gb-128k.json`](examples/config.qwen4-8gb-128k.json), [`config.qwen4-12gb-16gb.json`](examples/config.qwen4-12gb-16gb.json), [`config.qwen4-2gpu.json`](examples/config.qwen4-2gpu.json), and [`config.qwen4-4gpu.json`](examples/config.qwen4-4gpu.json). Passing `--gpu 0,1` automatically splits across cards (even without direct P2P links, keeping 98.6% speed). Supports RTX 30 / 40 / 50 GPUs and `Q2–Q8`, `IQ1–IQ4`, `NVFP4`, and `FP8` weights.

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/inkling-dark.png"><source media="(prefers-color-scheme: light)" srcset="docs/media/models/inkling-light.png"><img src="docs/media/models/inkling-light.png" width="16" height="16" align="absmiddle" alt=""></picture> <strong>Inkling-2-Mini</strong> — RTX 5060 Ti 16 GB & 8 / 10 / 12 GB GPUs (up to 156.9 tok/s · 5,513 tok/s prompt read)</summary>

<br>

Tested on an **RTX 5060 Ti 16 GB (Linux)** using native NVFP4 weights:

| Task | Prompt Length | Prompt Read | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---:|---:|---:|---|
| Reasoning | 29 | 185.0 tok/s | 73.7 tok/s | **114.8 tok/s** | Bit-exact |
| Coding | 35 | 424.4 tok/s | 74.8 tok/s | **130.4 tok/s** | Bit-exact |
| JSON | 39 | 468.8 tok/s | 74.8 tok/s | **156.9 tok/s** | Bit-exact |
| Writing | 26 | 176.1 tok/s | 75.1 tok/s | **107.9 tok/s** | Bit-exact |
| `1.5K` Context | 1,455 | **5,329.3 tok/s** | 68.0 tok/s | **80.4 tok/s** | Bit-exact |
| `4K` Context | 4,096 | **5,513.6 tok/s** | 67.5 tok/s | **126.4 tok/s** | Bit-exact |
| `50K` Copy | 49,500 | **3,943.3 tok/s** | 52.8 tok/s | **62.3 tok/s** | Bit-exact |
| `50K` Reasoning | 49,452 | **3,900.2 tok/s** | 52.8 tok/s | **51.1 tok/s** | Bit-exact |

**Smaller GPUs (8 GB / 10 GB / 12 GB VRAM)** — tested with strict memory limits, zero crashes:

| GPU Limit | Memory Used | Task | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---|---:|---:|---|
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`4K`) | 27.8 tok/s | **40.3 tok/s** | Bit-exact |
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`32K`) | — | **35.2 tok/s** | Bit-exact |
| **10 GB** (`--vram-budget 7.0`) | 8.33 GiB | Coding (`4K`) | 19.1 tok/s | **28.7 tok/s** | Bit-exact |
| **8 GB** (`--vram-budget 5.0`) | 6.33 GiB | Coding (`4K`) | 10.4 tok/s | **14.9 tok/s** | Bit-exact |

</details>

<details>
<summary><img src="docs/media/models/minicpm.png" width="16" height="16" align="absmiddle" alt=""> <strong>MiniCPM5-15B-A2.5B</strong> — RTX 5060 Ti 16 GB (up to 145.7 tok/s · 7,351 tok/s prompt read)</summary>

<br>

Tested on an **RTX 5060 Ti 16 GB (Linux)** using full `Q8_0` weights (no extra compression on load):

| Task | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---:|---|
| Reasoning | 109.7 tok/s | **142.8 tok/s** | Bit-exact |
| Coding | 109.5 tok/s | **145.7 tok/s** | Bit-exact |
| `4K` Context | — | **92.6 tok/s** | Bit-exact |
| `12 GB` GPU limit | 12.9 tok/s | **32.0 tok/s** | Bit-exact |
| Prompt Read (`4K` tokens) | **7,351.5 tok/s** (0.55 s) | — | Bit-exact |

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> <strong>Qwen3.6-35B-A3B (262K Context)</strong> — RTX 4070 Ti 12 GB (134 tok/s · ~4,500 tok/s 50K read)</summary>

<br>

Tested on **Windows 11 (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5)** with thinking on and 262K context. Full details in [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md):

| Task | SlenderEngine (Draft On) | SlenderEngine (Normal) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Writing after a 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |
| Follow-up prompt read (after 50K) | **~0.2 s** (new tokens only) | **~0.2 s** (new tokens only) | Re-reads or 42 tok/s gen |
| Disk paging | 0.00 GB/h | 0.00–0.01 GB/h | 0.5–4.2 GB/h |

</details>

<details>
<summary><img src="docs/media/models/gemma4.png" width="16" height="16" align="absmiddle" alt=""> <strong>Gemma 4 26B-A4B (64K Context)</strong> — RTX 4070 Ti 12 GB (25.2 tok/s · rounding-level loss)</summary>

<br>

Tested on **Windows 11 (RTX 4070 Ti 12 GB)** with `q8_0` conversation memory (always keeps at least 1 GB VRAM free for Windows):

| Mode | Writing Speed | Free VRAM | Answer Quality |
|---|---:|---:|---|
| Exact baseline (`f32` memory) | 13.9 tok/s | 1,099 MiB | Bit-exact |
| **Default mode (`1K` context)** | **25.2 tok/s** | 1,103 MiB | **Rounding-level loss** (24/24 greedy match · [more info](docs/fork/QUALITY.md)) |
| Default mode (`4K` / `16K` / `64K` context) | **20.0 / 20.6 / 14.6 tok/s** | ≥ 1,039 MiB | Rounding-level loss ([more info](docs/fork/QUALITY.md)) |
| Opt-in `--fast` mode | 39.9 tok/s | 1,023 MiB | **Changes answers — off by default** ([more info](docs/fork/QUALITY.md)) |
| llama.cpp on the same PC (for reference) | 43.8–46.1 tok/s | — | — |

> *Note:* the numbers above were measured before Gemma 4's chunked prompt reading landed. Reading a long prompt is no longer one token at a time, but the new prompt-reading speed has not been re-measured on this machine yet, so no figure is claimed here. Writing speed is unchanged by that work.

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> <strong>Qwen3.8-Flash-Next (262K Context, SSD-Streamed)</strong> — RTX 4070 Ti 12 GB (43–44 tok/s · 2,864 tok/s 50K read)</summary>

<br>

Tested on **Windows 11 (RTX 4070 Ti 12 GB, 32 GB DDR5)** with a 10 GiB RAM cache and thinking on (more in [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md)):

| Task | Measured Speed |
|---|---:|
| Short answers | **42.8–44.1 tok/s** |
| Writing after a 50K prompt | **36.6–43.0 tok/s** |
| Follow-up question | **34.1–39.6 tok/s** |
| Reading a 50K prompt | **2,864–2,881 tok/s** (2,064–2,145 with defaults) |
| Disk paging / lowest free RAM | 0.00–0.01 GB/h · 2.7–2.8 GB free |

</details>

---

## Answer Quality

- **Bit-exact by default:** Draft speedups are checked token-for-token so every accepted token is bit-for-bit identical to running without them.
- **Rounding-level loss only when verified:** Where fast math changes floating-point addition order (such as fast prompt reading or `q8_0` memory compression), we verify it stays at rounding-level loss with no noticeable accuracy drop. Read [docs/fork/QUALITY.md](docs/fork/QUALITY.md) for the full technical details.
- **No sneaky shortcuts:** Options that noticeably change answers (like Gemma 4's `--fast` mode) are kept **off by default** and clearly labeled.

---

## Configuration & CLI

Save your preferred settings in a JSON file (see [`examples/config.example.json`](examples/config.example.json)) and run:

```bash
slenderengine --config config.json
```

Any flag passed on the command line overrides `config.json`, and typos in setting names are caught and reported immediately.

<details>
<summary><strong>Full CLI flags, <code>config.json</code> example & per-model launch commands</strong></summary>

<br>

### Example `config.json`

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

### Common Flags

| Flag | What it does |
|---|---|
| `--model <path>` | Path to your `.gguf` file or `safetensors` model folder |
| `--config <file.json>` | Load saved settings from a JSON file |
| `--serve` | Start the local chat/API server (logs show `[server]`) |
| `--max-context <N>` | Conversation memory size (e.g. `32768`, `65536`, `262144`) |
| `--kv <fmt>` | Compression for conversation memory (`q8_0` is the recommended default) |
| `--sparse-kv` | Long-memory mode for Inkling-2-Mini (keeps 262K fast on small GPUs) |
| `--drafter <auto\|none\|path>` | Turn draft speedup on (`auto`), off (`none`), or point to a drafter folder |
| `--vram-budget <auto\|GiB>` | Limit GPU memory used by the model (`auto` sizes safely for your card) |
| `--bench-pp <N> --bench-tg <N>` | Run a quick speed test without starting the web server |
| `--families` / `--version` | Show supported models / engine version |

### Per-Model Examples

```bash
# Qwen4-35B-A3B (12–16 GB GPU preset; use config.qwen4-8gb-128k.json on 8 GB GPUs)
slenderengine --config examples/config.qwen4-12gb-16gb.json --native models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Qwen3.6-35B-A3B (262K context on 12 GB GPU + 32 GB RAM)
slenderengine --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --kv q8_0 --mtp 2 --serve

# Inkling-2-Mini (NVFP4 + draft speedup + 262K long-memory mode)
slenderengine --model models/inkling2-mini-native --max-context 262144 --sparse-kv --drafter auto --spec 8 --serve

# MiniCPM5-15B-A2.5B (Pure Q8_0 + draft speedup)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q8_0.gguf --drafter auto --spec 8 --serve

# Gemma 4 26B-A4B (up to 64K on 12 GB GPU)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --max-context 65536 --kv q8_0 --serve

# Quick speed test (no server)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --bench-pp 8 --bench-tg 48 --ctx 4096 --kv q8_0
```

</details>

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `SETUP.bat` says CMake / compiler not found | Open **x64 Native Tools Command Prompt for VS 2022** and run `.\SETUP.bat` from there (or install Visual Studio 2022 Build Tools with C++ + CUDA Toolkit). |
| `slenderengine` rejects a line in `config.json` | Check the spelling of the setting name shown in the error (comments must start with `//` or `_`). |
| Model not recognized | Run `slenderengine --families` to check which models are included in your build. |
| Port `8080` is already in use | Add `--port 8081` when starting the launcher or `slenderengine`. |
| PC feels sluggish on 32 GB RAM | Close heavy apps (browsers/games) or lower `--vram-budget` / `--max-context`. |

---

## Deep-Dive Docs & Credits

- **Technical Docs:** [Architecture & Changes](FORK.md) · [Quality Testing](docs/fork/QUALITY.md) · [Paged Experts](docs/PAGED_EXPERTS.md) · [Qwen3.6 12 GB Tuning](docs/fork/QWEN36-12GB.md) · [Performance History](docs/fork/PERFORMANCE.md) · [Model Backends](docs/fork/MODEL-BACKENDS.md) · [Web App](docs/WEB_APP.md) · [Manual Build Guide](docs/SOURCE_INSTALL.md)
- **Credits:** SlenderEngine originally forked from [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (`c62d5e3`) and has since grown into an independent multi-model engine. Paged-expert overlap design is inspired by [SGLang](https://github.com/sgl-project/sglang) (see [docs/PAGED_EXPERTS.md](docs/PAGED_EXPERTS.md)). Model weights belong to their respective creators (Qwen, Thinking Machines, OpenBMB, Google) and quantizers ([Unsloth](https://huggingface.co/unsloth)).
- **License:** [MIT](LICENSE) (model weights carry their own licenses).
