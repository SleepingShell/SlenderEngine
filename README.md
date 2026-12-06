# SlenderEngine

**Run big local AI models fast on a normal NVIDIA graphics card — 8–16 GB single GPU or 2×–4× multi-GPU.**

SlenderEngine runs large open-weight AI models directly on your own PC across **NVIDIA RTX 30 / 40 / 50 series** on Windows and Linux. Point `slenderengine` at a standard GGUF or `safetensors` file — it detects the model automatically, loads without re-encoding your weights, and preserves answer quality by default.

[Supported Models](#supported-models) · [Quick Start](#quick-start) · [Web UI](#web-ui) · [Configuration & CLI](#configuration--cli) · [Troubleshooting](#troubleshooting) · [Benchmarks](docs/BENCHMARKS.md)

---

## Supported Models

| Model | Recommended PC | Max Tested Context | Benchmarks |
|---|---|---|---|
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Vision) | 8–16 GB GPU · 32 GB RAM · SSD | **1M tokens** (256K in 16 GB VRAM · 128K on 8 GB) | [See results](docs/BENCHMARKS.md#-qwen4-35b-a3b-1m-context--vision--14-gpus) |
| <img src="docs/media/models/gemma4.png" width="16" height="16" align="absmiddle" alt=""> **Gemma 4 26B-A4B** | 12–16 GB GPU | **64K tokens** (256K supported) | [See results](docs/BENCHMARKS.md#-gemma-4-26b-a4b-64k-context--optional-draft-speedup) |
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)** | 12 GB+ GPU · 32 GB RAM | **262K tokens** | [See results](docs/BENCHMARKS.md#-qwen36-35b-a3b-262k-context) |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/inkling-dark.png"><source media="(prefers-color-scheme: light)" srcset="docs/media/models/inkling-light.png"><img src="docs/media/models/inkling-light.png" width="16" height="16" align="absmiddle" alt=""></picture> **Inkling-2-Mini** | 8–16 GB GPU | **262K tokens** | [See results](docs/BENCHMARKS.md#-inkling-2-mini-262k-context) |
| <img src="docs/media/models/minicpm.png" width="16" height="16" align="absmiddle" alt=""> **MiniCPM5-15B-A2.5B** | 12–16 GB GPU (`Q8_0`) | **32K** (512K extended) | [See results](docs/BENCHMARKS.md#-minicpm5-15b-a25b-pure-q8_0) |
| <img src="docs/media/models/qwen.svg" width="16" height="16" align="absmiddle" alt=""> **Qwen3.8-Flash-Next** | 12 GB+ GPU · 32 GB RAM · SSD | **262K tokens** | [See results](docs/BENCHMARKS.md#-qwen38-flash-next-262k-context-ssd-streamed) |

> **Quality promise:** Every speedup is verified to keep answers bit-exact or within rounding-level loss by default — quality-changing shortcuts stay off unless you explicitly enable them. See [Quality Testing](docs/fork/QUALITY.md).

---

## Quick Start

Requires an **NVIDIA RTX 30 / 40 / 50 GPU (8–16 GB+)** and [Git](https://git-scm.com/downloads). Run the interactive setup wizard — it detects your GPU and RAM, lets you pick a model, builds `slenderengine` if needed, and creates a ready-to-run launcher:

```bash
git clone https://github.com/rafid-dev/SlenderEngine.git
cd SlenderEngine

python3 tools/slender_setup.py   # Linux & Windows (Python 3)
# .\SETUP.bat                    # Windows guided setup
```

Run the launcher it creates (for example `./run-qwen4.sh` or `.\run-qwen36.bat`) and open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser to start chatting.

**Which model & preset should I pick?**
- **16 GB GPU** (RTX 5060 Ti, 4080, etc.): Any model above runs at full speed with `--vram-budget auto`. Start with **Qwen4-35B-A3B** or **Gemma 4 26B-A4B**.
- **12 GB GPU + 32 GB RAM** (RTX 4070 Ti, 4070, 3060 12 GB): Start with **Qwen4-35B-A3B** ([`examples/config.qwen4-12gb-16gb.json`](examples/config.qwen4-12gb-16gb.json)), **Gemma 4 26B-A4B**, or **Qwen3.6-35B-A3B**. Windows automatically reserves VRAM headroom so your desktop stays smooth without paging.
- **8–10 GB GPU** (RTX 4060, 3080 10 GB, etc.): Use **Qwen4-35B-A3B** with [`examples/config.qwen4-8gb-128k.json`](examples/config.qwen4-8gb-128k.json) or **Inkling-2-Mini** with `--vram-budget 5.0` (8 GB) / `7.0` (10 GB).
- **2× / 4× Multi-GPU:** Pass `--gpu 0,1` or `--gpu 0,1,2,3` (see [`examples/config.qwen4-2gpu.json`](examples/config.qwen4-2gpu.json) and [`examples/config.qwen4-4gpu.json`](examples/config.qwen4-4gpu.json)). Works automatically with or without direct GPU-to-GPU links.

<details>
<summary><strong>Manual build from source (CMake presets for Windows & Linux)</strong></summary>

<br>

Requires **CMake 3.24+**, **Ninja**, **CUDA Toolkit** (13.0+ for RTX 50 cards), and a C++20 compiler (Visual Studio 2022 Build Tools on Windows, GCC/Clang on Linux).

| Preset | OS | CUDA Arch | Best For |
|---|---|---|---|
| `win-sm89` | Windows | `89` | RTX 40 series (open **x64 Native Tools Command Prompt for VS 2022** first) |
| `linux-sm120` | Linux | `120a` | RTX 50 series |
| `multi-arch` | Windows / Linux | `89;120a` | Single binary supporting both RTX 40 and RTX 50 GPUs |

```bash
# Windows (inside "x64 Native Tools Command Prompt for VS 2022")
cmake --preset win-sm89 && cmake --build --preset win-sm89

# Linux (RTX 50 series)
cmake --preset linux-sm120 && cmake --build --preset linux-sm120

# RTX 30 series (arch 86 — Windows or Linux)
cmake -S . -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/sm86
```

The compiled binary is at `build/<preset-name>/slenderengine` (with a backwards-compatible `strata` copy alongside it). Run unit tests with `ctest --test-dir build/<preset-name> --output-on-failure`.

</details>

---

## Web UI

Starting with `--serve` launches a local browser chat app at **[http://127.0.0.1:8080](http://127.0.0.1:8080)** alongside OpenAI- and Anthropic-compatible API endpoints:

- **Live speed & context ring:** Shows real-time writing speed (`tok/s`) and context usage (`%`) in the chat footer.
- **Thinking effort selector:** Automatically detects the model's reasoning levels (e.g. `Off`, `Low`, `High`, `XHigh` on Qwen4-35B-A3B).
- **`/analytics` dashboard:** Live writing and prompt-reading speedometers, 60-second sparklines, and active/recent request cancellation.
- **Image support:** Drop images directly into chat when running vision-capable models like Qwen4-35B-A3B (`mmproj-F16.gguf` / `mmproj-BF16.gguf`).

---

## Configuration & CLI

Save your preferred settings in a JSON file (see [`examples/config.example.json`](examples/config.example.json)) and launch with:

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

### Common Flags

| Flag | What it does |
|---|---|
| `--model <path>` | Path to your `.gguf` file or `safetensors` model folder |
| `--config <file.json>` | Load saved settings from a JSON file (CLI flags override) |
| `--serve` | Start the local Web UI & OpenAI/Anthropic API server (`[server]` logs) |
| `--gpu <ids>` | GPU selection: `0` for single GPU, or `0,1` / `0,1,2,3` for automatic multi-GPU split |
| `--max-context <N>` | Conversation memory size (e.g. `32768`, `65536`, `131072`, `262144`, `1048576`) |
| `--kv <fmt>` | Conversation memory format (`int8` for Qwen4 / Flash-Next; `q8_0` for Gemma 4 / Qwen3.6 / Inkling / MiniCPM) |
| `--ple-gguf <path>` | Point Qwen4 at a separate Unsloth `engram/*.gguf_file` (works even without shard 2) |
| `--ple-io <direct\|mmap\|ram>` | How Qwen4 reads its lookup table (`direct` keeps it off RAM on 32 GB PCs) |
| `--resident-experts`, `--ram-keep-gib <N>` | Keep non-GPU Qwen4 experts in RAM while leaving `N` GiB free (avoids SSD paging on 32 GB PCs) |
| `--ssd-stripe <dir1,dir2>` | Spread cold Qwen4 experts across two NVMe SSDs |
| `--sparse-kv`, `--sparse-topk <N>` | Long-memory mode for Inkling-2-Mini (keeps 262K fast on 8–16 GB GPUs) |
| `--drafter <auto\|none\|path>` / `--mtp <path\|N>` | Turn draft speedup on (on Qwen4, pass `--mtp <shard1.gguf>` to activate its built-in draft layer) |
| `--vram-budget <auto\|GiB>` | Limit GPU memory used by the model (`auto` sizes safely for your card) |
| `--bench-pp <N> --bench-tg <N>` | Run a quick speed test without starting the web server |
| `--families` / `--version` | Show supported models / engine version |

### Per-Model Launch Examples

```bash
# Qwen4-35B-A3B (12–16 GB preset; use config.qwen4-8gb-128k.json on 8 GB GPUs)
# Add --ple-gguf <engram.gguf_file> if using a separate Unsloth engram file.
slenderengine --config examples/config.qwen4-12gb-16gb.json \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Qwen4-35B-A3B on 2 or 4 GPUs (automatic multi-GPU split)
slenderengine --config examples/config.qwen4-2gpu.json --gpu 0,1 \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf

# Gemma 4 26B-A4B (64K context + optional Q8_0 draft model)
slenderengine --model models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mtp models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --max-context 65536 --kv q8_0 --serve

# Qwen3.6-35B-A3B (262K context on 12 GB GPU + 32 GB RAM)
slenderengine --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --kv q8_0 --mtp 2 --serve

# Inkling-2-Mini (NVFP4 + draft speedup + 262K long-memory mode)
slenderengine --model models/inkling2-mini-native --max-context 262144 --sparse-kv --drafter auto --spec 8 --serve

# MiniCPM5-15B-A2.5B (Pure Q8_0 + draft speedup)
slenderengine --model models/MiniCPM5-15B-A2.5B-Q8_0.gguf --drafter auto --spec 8 --serve
```

> *Qwen4 first-time pack note:* If you are running Qwen4-35B-A3B manually without `slender_setup.py`, build its lightweight metadata pack (~772 MB; experts stay in-place in the GGUF) once with `python3 tools/iq_pack.py --gguf <shard1.gguf> --out pack/qwen4 --compat-bf16` (requires `pip install gguf`).

</details>

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Setup / CMake says compiler not found on Windows | Open **x64 Native Tools Command Prompt for VS 2022** and run setup or `cmake --preset win-sm89` from there. |
| `slenderengine` rejects a key in `config.json` | Check the spelling shown in the error — only valid CLI flag names (without `--`) are accepted, and comments must start with `//` or `_`. |
| Missing shard 2 on Unsloth Qwen4 split | Pass `--ple-gguf path/to/engram.gguf_file` directly, or stamp your engram file with `python3 tools/stamp_gguf_split.py`. |
| Model not recognized | Run `slenderengine --families` to confirm the model family is included in your build. |
| Port `8080` is already in use | Add `--port 8081` when launching `slenderengine` or your generated launcher script. |
| PC feels sluggish or Qwen4 streams from SSD on 32 GB RAM | Close heavy apps (browsers/games), run `tools/windows/prep_ram.ps1` on Windows, and pass `--ple-io direct --resident-experts --ram-keep-gib 4`. |
| Qwen4 draft speedup shows ~0–2% acceptance | Pass `--mtp <shard1.gguf>` alongside `--spec 4` so Qwen4's built-in draft layer is loaded. |
| First Qwen4 run pauses ~10–18 s before the first token | Cold startup warms up the GPU cache once at launch. Subsequent turns in `--serve` mode skip this. |

---

## Docs & Credits

- **Docs:** [Benchmarks](docs/BENCHMARKS.md) · [Quality Testing](docs/fork/QUALITY.md) · [Architecture & Changes](FORK.md) · [Paged Experts](docs/PAGED_EXPERTS.md) · [Qwen3.6 12 GB Tuning](docs/fork/QWEN36-12GB.md) · [Performance History](docs/fork/PERFORMANCE.md) · [Model Backends](docs/fork/MODEL-BACKENDS.md) · [Web App](docs/WEB_APP.md) · [Manual Build Guide](docs/SOURCE_INSTALL.md)
- **Credits:** SlenderEngine originally forked from [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors (`c62d5e3`) and has since grown into an independent multi-model engine. Multi-GPU split execution (`src/split/`) builds on **sFNX**; GGUF format, quantization definitions, and reference parity follow [llama.cpp](https://github.com/ggml-org/llama.cpp); paged-expert overlap and cache designs are inspired by [SGLang](https://github.com/sgl-project/sglang) (see [docs/PAGED_EXPERTS.md](docs/PAGED_EXPERTS.md)). Model weights belong to their respective creators (Qwen, Thinking Machines, OpenBMB, Google) and quantizers ([Unsloth](https://huggingface.co/unsloth)).
- **License:** [MIT](LICENSE) (model weights carry their own licenses).
