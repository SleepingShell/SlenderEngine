# SlenderEngine

**Big models, lean hardware.**

SlenderEngine is a high-throughput local inference engine for **mixture-of-experts and hybrid-attention LLMs** on consumer
NVIDIA GPUs — `sm_89` (Ada, 8–16 GB) and `sm_120` (Blackwell, 8–16 GB). It is a speed fork of
[Strata](https://github.com/Niko1221/Strata): one `strata` binary runs five model families, keeps the quality claim of
the upstream engine, and spends VRAM, RAM and SSD bandwidth where a small card needs them.

The model files are unchanged. Nothing in this fork alters what a checkpoint contains; the changes are in how the
engine places it, reads it and adds it up.

**Start here:** [Supported models](#supported-models) · [Benchmarks](#measured-benchmarks) · [Building](#building-from-source) ·
[Quick start](#quick-start-the-unified-strata-cli) · [Quality](#quality--verification-discipline-q-std)

## Overview & highlights

| | |
|---|---|
| **Families in one binary** | `qwen35moe`, `inkling2`, `minicpm5_moe`, `gemma4` — plus the legacy Qwen3.8-Flash-Next pack path. `strata --model <file>` picks the family from the file's own metadata |
| **Placement** | Experts as a per-expert hot/cold tier (VRAM slot XOR pinned host copy), whole-layer placement, CPU expert pools, Prompt Loan and a decode-time expert cache |
| **Attention** | Paged-sparse KV (`q8_q4`), split-K FlashDecoding, row-invariant batched verify, tensor-core prompt attention |
| **Speculation** | DSpark and MTP drafters with **0-ULP PASS-EXACT** verification — an accepted draft is bit-identical to what the target alone would have produced |
| **Formats** | GGUF (Q4_K, Q5_1, Q6_K, Q8_0, IQ-family, NVFP4) and native NVFP4 `safetensors` checkpoints |
| **Platforms** | Windows and Linux, NVIDIA `sm_75`–`sm_120` (Ada and Blackwell measured; AMD HIP and Apple Metal paths come from upstream) |

## Supported models

| Family (`general.architecture`) | Model | Path / quantisation | Speculation | Context on a 12 GB card | Placement |
|---|---|---|---|---|---|
| **`qwen35moe`** | Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` (+ MTP block) | MTP drafter (`--mtp 2`) | **262K** with the `q8_0` cache and 32 GB of RAM | Experts in VRAM as a pool, the rest computed on the CPU from RAM (`--hybrid-rows`) |
| **`inkling2`** | Inkling-2-Mini | Native NVFP4 `safetensors` (or GGUF `UD-IQ4_XS`) | DSpark (`--spec 8`) | **262K** with PagedSparseKV `q8_q4` | Per-expert hot/cold cache; 8 / 10 / 12 / 16 GB VRAM tiers |
| **`minicpm5_moe`** | MiniCPM5-15B-A2.5B | GGUF, **Pure Q8_0** — no lossy on-load requantisation | DSpark (`--spec 8`) | 32K native (512K RoPE), Q8_0 KV | Whole layers in VRAM, Prompt Loan + committed-only expert cache |
| **`gemma4`** | Gemma 4 26B-A4B | GGUF `UD-Q4_K_M` | — | **64K** at `q8_0` (34K+ at `f32`) | Per-expert hot/cold tier + `dp4a` experts, exact dense GEMV and head |
| *(legacy pack)* | Qwen3.8-Flash-Next | IQ3_S pack, experts streamed from SSD | DFlash2 / MTP | 262K | Expert cache in VRAM, 10 GiB RAM cache, second SSD optional |

All five read the same GGUF/`safetensors` files llama.cpp reads. The Qwen3.6 and Gemma 4 rows use Unsloth's GGUF files;
Inkling-2-Mini's native NVFP4 checkpoint is a `safetensors` directory with a `config.json`.

## Measured benchmarks

Every number below is **measured** and carries the hardware, the operating system, the context and the flags it was
measured with. Nothing in these tables is an estimate, and an estimate elsewhere is never called a ceiling. Where a
report measured a **quality-failing** fast lane, it is listed with its failure — it is not a default and not a claim.

### Gemma 4 26B-A4B — RTX 4070 Ti 12 GB, `sm_89`, Windows 11, CUDA 13.4, MSVC 14.44

Unsloth `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`. `--bench-pp 8 --bench-tg 48`, ctx 1,024, `--kv q8_0`, routing profile
`gemma4-p1.prof`, per-expert tier. Source: `g1b2_report.md` §1, §8.

| Lane | Decode tok/s | vs. G1b baseline | Q-STD |
|---|---:|---:|---|
| G1b baseline (whole-layer placement, exact GEMV) | 13.9 | 1.00× | PASS (KL 0.000) |
| **Per-expert tier + `dp4a` experts, exact dense GEMV** (the default) | **25.2** | **1.8×** | **PASS — KL 0.000, top-1 1.000, 24/24 greedy** |
| Tier + `dp4a` experts + `dp4a` dense/head (`--fast`) | 39.9 | 2.9× | **FAIL — KL 2.37, top-1 0.750** — opt-in only |
| llama.cpp on the same PC, for scale | 43.8–46.1 | 3.2× | — |

| Gemma 4, `--kv q8_0`, tier + profile + `dp4a` experts, one row at a time | Decode tok/s | Free VRAM | Pinned host |
|---|---:|---:|---:|
| `p1`, `--n 64`, ctx 1,024 | **25.2** | 1,103 MiB | 6.65 GiB |
| `--bench-pp 8 --bench-tg 48`, ctx 4,096 | **20.0** | 1,068 MiB | 6.69 GiB |
| `--bench-pp 8 --bench-tg 32`, ctx 16,384 | **20.6** | 1,080 MiB | 6.80 GiB |
| `--bench-pp 4 --bench-tg 16`, ctx 65,536 | **14.6** | 1,039 MiB | 7.20 GiB |
| Prefill, 1,024 tokens | 19.5 (prefill tok/s) | 1,052 MiB | 6.68 GiB |

Context 65,536 opens with h = 1,774 (a 6.17 GiB arena and a 7.20 GiB pinned cold set) and keeps 1,039 MiB free. The
1,024 MiB reserve and the 7.5 GiB pinned cap hold at every context measured. **Prefill is this family's open gap:**
19.5 tok/s against llama.cpp's 2,898 tok/s at 8K, because the prefill path is still one row at a time.

### Inkling-2-Mini — RTX 5060 Ti 16 GB, `sm_120`, Linux, CUDA 13.3/13.4

Native NVFP4 `safetensors` checkpoint, one GPU isolated (`CUDA_VISIBLE_DEVICES=0`, other GPUs idle, `SwapTotal: 0`),
3,072/3,072 experts resident in VRAM. Sources: `remote-5060ti/MASTER_QUEUE.md` Queue 3, `p7b_dspark_report.md` §3.

| Workload (256 generated tokens unless noted) | Plain decode tok/s | DSpark `--spec 8` tok/s | Speed-up | Mean accepted |
|---|---:|---:|---:|---:|
| `THINK` (thinking-on proof) | 76.2 | **106.1** | 1.39× | 2.33 tok/step |
| `CODE` (red-black tree) | 76.0 | **119.4** | 1.57× | 3.27 tok/step |
| `STRUCT` (JSON array) | 75.7 | **144.9** | 1.91× | 4.72 tok/step |
| `PROSE` (explanation) | 76.3 | **96.8** | 1.27× | 2.11 tok/step |
| `LONG` (1,455-token context, 128 tokens) | 54.2 | **72.4** | 1.34× | 2.42 tok/step |

| Workload | 16 GB decode tok/s | 12 GB tier (`--expert-vram 9.0`) | 10 GB tier | 8 GB tier |
|---|---:|---:|---:|---:|
| `CODE` | 130.4 (`--spec 8`) | **40.3** (from 27.8) | **28.7** (from 19.1) | **14.9** (`--spec 8`), 10.4 plain |
| Prefill, 4K steady state | **5,236** | 1,549 | — | — |
| Prefill, 50K | 3,902–3,951 | — | — | — |

Every one of those tiers is **0-ULP PASS-EXACT** against its own `--spec 1` run (2,048/2,048 tokens for P7b; 12/12 gates
across 16 / 12 / 10 / 8 GB for Queue 3). The native NVFP4 path also measured a 1K prefill of 404.0 tok/s against BF16's
299.7 (1.35×) with `KL = 0.00702` and the same top-1, and `sm_120a` `mxf4nvf4` against the `sm_89` `mma.f16` fallback at
`KL = 0.00000000` across all 48 layers (`p8_nvfp4_report.md` Steps 3–4).

### MiniCPM5-15B-A2.5B — RTX 5060 Ti 16 GB, `sm_120`, Linux

Pure `Q8_0` GGUF (no lossy on-load requantisation), Q8_0 KV. Source: `remote-5060ti/MASTER_QUEUE.md` Queue 2.

| Measure | Value |
|---|---:|
| Decode, short context, Q8_0, DSpark `--spec 8` | **142.8 tok/s** (`THINK`), **145.7 tok/s** (`CODE`) |
| Decode, plain `--spec 1` | 109.7 tok/s (short), 92.6 tok/s at 4K |
| 12 GB simulation, `--spec 8` | 32.0 tok/s (2.48× its plain run) |
| Prefill | **7,351.5 tok/s** (4,080 tokens in 555 ms) |
| Expert cache hit rate, 27 layers | 99.7% |

Its DSpark gates are 5/5 **0-ULP PASS-EXACT**.

### Qwen3.6-35B-A3B — RTX 4070 Ti 12 GB, `sm_89`, Windows 11, CUDA 13.4

Unsloth `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, 262K context, `STRATA_Q36_KV=q8_0` with the RAM-resident cache, thinking on,
the model card's sampling, server runs, two alternated runs each. Source: `docs/fork/QWEN36-12GB.md`.

| | Before (65K) | Bit-identical switch set | + `DENSE_MMQ` | **The tuned configuration** | llama.cpp (131K) |
|---|---:|---:|---:|---:|---:|
| Short questions, decode (tok/s) | 47.5–48.4 | 99.0–99.3 | 98.0–98.1 | **93.0–97.2** | 43–45 |
| 50K-token prompt read (tok/s) | 1,023–1,028 | 4,208–4,234 | 4,513–4,531 | **4,418–4,522** | 599 (1,588 with `-ub 2048`) |
| Decode after a 50K prompt (tok/s) | 10.9–11.0 | 82.0–82.9 | 81.3–82.3 | **80.5–83.3** | 42 |
| Decode after the follow-up (tok/s) | 10.7–10.9 | 80.7–81.5 | 82.3–82.7 | **77.9–82.1** | 42 |
| Page-file writes | 0.6–1.1 GB/h | 0.00 GB/h | 0.00–0.01 GB/h | 0.00–1.16 GB/h | 0.5–4.2 GB/h |

The tuned configuration's two runs were made with other programs open (0.4–0.6 GiB of RAM free); the two columns before
it were measured on a quiet PC.

### Qwen3.8-Flash-Next (legacy pack path) — RTX 4070 Ti 12 GB, Windows 11

IQ3_S, `--kv int8`, 262K context, a 10 GiB RAM cache, thinking on, expert skipping off. Source:
`docs/fork/PERFORMANCE.md`.

| | Speed | Runs |
|---|---:|---:|
| Short answers | 42.8–44.1 tok/s | 3 |
| An answer after a 50K-token prompt | 36.6–43.0 tok/s | 3 |
| A follow-up question | 34.1–39.6 tok/s | 3 |
| Reading a 50K prompt (this PC's launcher) | 2,864–2,881 tok/s | 3 |
| Reading a 50K prompt (fork defaults only) | 2,064–2,145 tok/s | 2 |
| Lowest free RAM during the decode runs | 2.7–2.8 GB | 3 |
| Written to the page file | 0.0–0.01 GB/h | 3 |

Against upstream Strata at 0.2.11 (2026-11-05, skip 7 on both engines, 10 GiB cache, 3 runs per setting):

| | Strata | This fork, one SSD | This fork, two SSDs |
|---|---:|---:|---:|
| Text generation | 30.0 tok/s | **41.8** (+39%) | **48.9** (+63%) |
| Generating after reading a 26K file | 22.9 tok/s | 33.8 (+48%) | 43.3 (+89%) |
| Follow-up question | 23.4 tok/s | 32.0 (+37%) | 42.2 (+80%) |
| Answering about an image | 15.2 tok/s | 30.5 (+101%) | 38.6 (+154%) |
| Reading a prompt | 945 tok/s | 932 (−1%) | 1,410 (+49%) |

> Decode speed moves with how many drafted tokens are accepted, which is why the ranges are wide, and every number here
> is one PC's. Your numbers will differ. The full test conditions, the older comparisons and the failed experiments are
> in [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md).

## Building from source

`CMakePresets.json` carries three presets. They need CMake 3.24+, Ninja and a CUDA toolkit (13.0+ for `sm_120a`).

| Preset | Host | Architectures | Notes |
|---|---|---|---|
| `win-sm89` | Windows | `89` | RTX 40 / Ada. Run from an **x64 Native Tools** shell (`vcvars64.bat`) with CUDA on `PATH` |
| `linux-sm120` | Linux | `120a` | RTX 50 / Blackwell; the `a` suffix is what the NVFP4 tensor-core path compiles for |
| `multi-arch` | either | `89;120a` | One binary for an RTX 40 and an RTX 50 card. About twice the device code and build time |

```bash
cmake --list-presets

# Windows, from an x64 Native Tools prompt
cmake --preset win-sm89
cmake --build --preset win-sm89

# Linux
cmake --preset linux-sm120
cmake --build --preset linux-sm120
```

Without a preset, the equivalent hand build is:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build
```

The presets build the test suite too (`STRATA_BUILD_TESTS=ON`). Run it with
`ctest --test-dir <build-dir> --output-on-failure`.

On Windows the setup scripts install the build tools for you: see [Easy setup](#easy-setup) below.

## Quick start: the unified `strata` CLI

One binary runs all five families. It reads `general.architecture` from the model file and dispatches to that family's
backend; there is no per-family executable to pick and no per-family flag set to learn.

```bash
strata --version
strata --families                       # qwen4exp qwen35moe inkling2 minicpm5_moe gemma4

# Qwen3.6-35B-A3B at 262K on a 12 GB card + 32 GB RAM
strata --model Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 262144 --mtp 2 --serve

# Inkling-2-Mini, native NVFP4 safetensors, 262K paged-sparse KV
strata --model models/inkling2-mini-native --max-context 262144 --sparse-kv --drafter auto --serve

# MiniCPM5-15B-A2.5B, Pure Q8_0
strata --model MiniCPM5-15B-A2.5B-Q8_0.gguf --spec 8 --serve

# Gemma 4 26B-A4B: the Q-STD-clean default lane (q8_0 KV, per-expert tier, dp4a experts)
strata --model gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --max-context 65536 --serve
```

`--tokens` and `--bench-pp` / `--bench-tg` work the same way without a server:

```bash
strata --model gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --bench-pp 8 --bench-tg 48 --ctx 4096 --kv q8_0
```

### Model-agnostic flags

The family-specific spellings are unchanged and still accepted; the model-agnostic names below are aliases that work
whatever the family, and `strata-q36` remains a backwards-compatible entry point.

| Flag | Meaning |
|---|---|
| `--model <gguf-or-safetensors-dir>` | The model file or checkpoint directory |
| `--kv <f32\|fp16\|q8_0\|q4_0\|q4_k\|k8v4>` | The KV cache format. `q8` / `int8` are spelled `q8_0`; a family that has no such format refuses it with its own message |
| `--sparse-kv`, `--sparse-topk <N>` | The paged-sparse full-attention KV (`--inkling-sparse-kv` / `--inkling-sparse-topk`) |
| `--drafter <auto\|none\|mtp\|dspark\|path>` | The speculative drafter. `auto` finds the model's own draft block; a path names a drafter pack |
| `--vram-budget <auto\|GiB>` | The routed experts' VRAM budget (`--expert-vram`); `auto` lets the engine size it |
| `--config <strata.json>` | A flat JSON file of default flags. The command line always overrides it |

`examples/strata.example.json` is a working `strata.json`:

```json
{
  "model": "models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
  "max-context": 32768,
  "kv": "q8_0",
  "vram-budget": "auto",
  "serve": true
}
```

```bash
strata --config strata.json --max-context 262144    # 262144 wins over the file's 32768
```

Every key is a command-line flag without its leading dashes. A key the engine does not take is **refused by name**, so a
typo in a config cannot silently do nothing.

### Qwen3.8-Flash-Next and the legacy pack path

The original setup is unchanged: `FAST-SETUP.bat` downloads the model and prepares the pack, and `run-fast.bat` serves
it. See [Easy setup](#easy-setup).

## Quality & verification discipline (Q-STD)

The engine changes speed, not answers. The rule is the Q-STD (`docs/fork/QUALITY.md`, `state/QSTD.md`), and a change is
shipped only with the verdict it earned:

- **`PASS-EXACT` — 0 ULP.** A speculative decode is compared token for token with the same target decoding alone. Every
  accepted draft must be bit-identical, not "close". Inkling-2's DSpark measured 2,048/2,048 tokens exact in P7b and
  12/12 gates exact across the 16 / 12 / 10 / 8 GB tiers; MiniCPM5's is 5/5.
- **`PASS-NUMERICAL` — at the regrouping floor.** Where an order of summation genuinely changes (a different chunk size,
  a tensor-core prompt path), the change is measured against prompt-chunk controls on mean KL, KL99, worst-1% KL and
  sampler TV, with **strict zero flips at `p_top ≥ 0.90`**.
- **`HOLD` / `FAIL` — opt-in at most.** Gemma 4's `--fast` lane is the worked example: it is 1.6× faster than the
  default and it scores KL 2.37 with top-1 0.750, so it is documented as a numerical lane behind a flag and is never the
  default. The contrasting lane, `dp4a` experts with an exact dense GEMV and head, measured KL 0.000 and top-1 1.000 —
  that one *is* the default.
- **Bit-exact parity oracles.** The reference forwards (`strata-g4ref`, the Inkling host forward) are gates, not
  suggestions: the device path must reproduce them. Gemma 4's E2 gate is 66/66 checks with `KL 0.000, max 0, top-1
  1.000` and zero floats differing; NVFP4 prefill's `sm_120a` tensor-core path and its `sm_89` fallback agree to
  `max|d| = 0.000000`.
- **Determinism.** Three runs of a gate must produce the same SHA-256 of the logits, not merely the same text.
- **Hardware-honest reporting.** Every number carries its GPU, OS, context and flags, and is tagged measured or
  estimate. A test that was not run is reported as not run. Page-file writes, free VRAM and pinned host RAM are part of
  the result, not an afterthought.

## Easy setup

The original one-click path for Qwen3.8-Flash-Next on Windows is unchanged:

1. Clone the `speed-fork` branch and run setup:

   ```powershell
   git clone --branch speed-fork --single-branch https://github.com/rafid-dev/SlenderEngine.git
   cd SlenderEngine
   .\FAST-SETUP.bat
   ```

2. Answer setup's questions. Press **Enter** for a 10 GiB RAM cache on a 32 GB PC, **No** for expert skipping (skipping
   changes answers), and either one SSD or a listed second physical SSD for the expert copy.

3. Start chatting: `.\run-fast.bat`. The page opens at [http://127.0.0.1:8080](http://127.0.0.1:8080).

For Qwen3.6-35B-A3B, `.\FAST-SETUP-35B.bat` writes `run-qwen36-fast.bat` with settings chosen for your card, RAM and CPU.

**What you need:** Windows, 32 GB of RAM, an NVIDIA card of 8–16 GB (measured on an RTX 4070 Ti 12 GB), about 140 GB free
on an SSD for Flash-Next's files, Git for Windows and a current NVIDIA driver. Setup can install Python, CMake, Ninja,
Visual Studio 2022 Build Tools and the CUDA toolkit if they are missing. Installing build tools may ask for administrator
permission.

## Troubleshooting

| Problem | What to do |
|---|---|
| `git` is not recognized | Install Git for Windows, then open a new terminal. |
| PowerShell cannot find the batch file | Make sure you are inside the source folder and include `.\`, as in `.\FAST-SETUP.bat`. |
| `FAST-SETUP.bat` is missing | Check `git branch --show-current`. This guide needs `speed-fork`. |
| Python could not be installed | Install [64-bit Python 3.12](https://www.python.org/downloads/windows/), enable **Add python.exe to PATH**, and rerun setup. |
| Build tools or CUDA could not be installed | See the manual steps in [source installation](docs/SOURCE_INSTALL.md#from-source-windows), then rerun setup. |
| `cmake --preset win-sm89` cannot find a compiler | Run it from an **x64 Native Tools Command Prompt for VS 2022**, not a plain PowerShell window. |
| `strata` reports an architecture it does not run | `strata --families` lists this build's families. A file whose architecture is not in that list needs a newer build. |
| `--config` is refused | The message names the key. Only real flags are accepted; delete or correct that key. |
| The chat page does not open | Keep the server window open, check it for errors, and open [the local page](http://127.0.0.1:8080) yourself. |
| Port 8080 is already in use | Stop the other server, or run `.\run-fast.bat --port 8081` and use port 8081. |
| The PC slows down or runs out of memory | Close other large apps and rerun setup with a smaller RAM cache. More cache is not always faster. |

## More details

- [FORK.md](FORK.md): engine changes, switches and measurements.
- [docs/fork/PERFORMANCE.md](docs/fork/PERFORMANCE.md): every Flash-Next measurement and its test conditions.
- [docs/fork/QUALITY.md](docs/fork/QUALITY.md): the Q-STD method and the verdicts.
- [docs/fork/QWEN36-12GB.md](docs/fork/QWEN36-12GB.md): Qwen3.6-35B-A3B on a 12 GB card, its switches and quality checks.
- [docs/fork/MODEL-BACKENDS.md](docs/fork/MODEL-BACKENDS.md): the backend contract and how a family joins the registry.
- [The web app](docs/WEB_APP.md), [sharing over Tailscale](docs/TAILSCALE.md) and the [worklog](docs/fork/WORKLOG.md).

## Credits

SlenderEngine is [Strata](https://github.com/Niko1221/Strata), by Niko1221 and the Strata contributors, with speed changes
for small-VRAM PCs on top. The engine, the server, the setup and almost all of the code are theirs. This repository began
on 2026-11-03 as a GitHub fork of Niko1221/Strata, from commit `c62d5e3` (engine 0.1.55); it has since left GitHub's fork
network and kept the full history. [FORK.md](FORK.md) lists what this fork changes.

Upstream's credits for the model, llama.cpp / ggml and the projects Strata learned from are in
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). The models named above belong to their authors: Qwen3.8-Flash-Next
and Qwen3.6-35B-A3B to the Qwen team, Inkling-2-Mini to its authors, MiniCPM5 to OpenBMB, and Gemma 4 to Google; the
GGUFs to [Unsloth](https://huggingface.co/unsloth).

Code is [MIT licensed](LICENSE), keeping Niko1221's copyright alongside this fork's. Model weights and optional
components have their own licenses. SlenderEngine is not made or endorsed by the Strata project.
