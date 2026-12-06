# SlenderEngine Speed & Benchmarks

All numbers below were **measured on real consumer hardware** (no estimates mixed in). *Higher `tok/s` (tokens per second) means faster reading and writing — ~15–20 tok/s is already faster than most people read.*

For the quality-testing methodology behind **Bit-exact** and **Rounding-level loss** labels, see [Quality Testing](fork/QUALITY.md).

---

## <img src="media/models/qwen.svg" width="18" height="18" align="absmiddle" alt=""> Qwen4-35B-A3B (1M Context · Vision · 1–4 GPUs)

Runs with `int8` conversation memory, fast direct-from-SSD lookup streaming (`5.3 s` load vs `185 s`), built-in draft speedup, and GPU image reading. Full kernel and wave history in [Performance History](fork/PERFORMANCE.md).

### Single-GPU Results (1× RTX 5060 Ti 16 GB, Linux)

| Workload | Quant | Measured Speed | Notes / Answer Quality |
|---|---|---:|---|
| Single user, normal | `UD-Q4_K_M` | **81.8 tok/s** | 3.35× llama.cpp (`24.4 tok/s`) · Bit-exact |
| Single user + draft speedup | `UD-Q4_K_M` | **135.7–147.1 tok/s** | 5.56–6.02× llama.cpp · Bit-exact final output |
| `12 GB` / `8 GB` GPU limit + draft | `UD-Q4_K_M` | **120.2 / 86.4 tok/s** | 32 GB RAM budget · zero OOM · Bit-exact final output |
| Prompt read (`4K` tokens) | `UD-Q4_K_M` | **3,519–3,875 tok/s** | Bit-exact |
| Multi-user server (`12` chats, 16 GB / 12 GB) | `UD-Q4_K_M` | **286.8 / 196.3 tok/s** | Continuous batching · Bit-exact |
| Single user, normal (`4K` ctx) | `Q8_0` | **43.4 tok/s** | 1.49× llama.cpp (`29.2 tok/s`) · Bit-exact |
| Single user + draft (`Q8` / compact `Q4`) | `Q8_0` | **58.6 / 75.3 tok/s** | Up to 2.58× llama.cpp · Bit-exact final output |
| `12 GB` GPU limit + draft | `Q8_0` | **53.0 tok/s** | Simulated 12 GB limit · Bit-exact final output |
| Prompt read (`4K` tokens) | `Q8_0` | **2,415.5 tok/s** | Bit-exact |
| Multi-user server (`4` / `8` / `12` chats) | `Q8_0` | **95.0 / 178.3 / 187.4 tok/s** | **219+ tok/s** shared prefix · Bit-exact |
| Image reading (`mmproj-F16` on GPU) | `F16` | **23 ms** (256 px) / **216 ms** (1024 px) | Verified end-to-end |

### 12 GB Windows PC (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5, Windows 11)

- **`UD-Q4_K_M` + draft (`--spec 4`, `16K` ctx, `--kv int8`, warmed server, thinking on):** **140.1 tok/s median** across 12 measured turns (IQR `133.3–147.6 tok/s`, peaking at `156–171 tok/s` on warm prose turns), zero SSD paging.

### Multi-GPU Results (2× & 4× RTX 5060 Ti 16 GB, Linux)

| Setup | Quant | Single User + Draft | `4K` Prompt Read | Multi-User Throughput | Notes |
|---|---|---:|---:|---:|---|
| **2× GPUs (Tensor Split)** | `UD-Q4_K_M` | **245.6 tok/s** | **4,666 tok/s** | — | Without P2P: `217.7 tok/s` |
| **4× GPUs (Tensor Split)** | `Q8_0` | **287.3 tok/s** | **4,870 tok/s** | **400.4 tok/s** (`8` chats) | 3.97× 1-GPU · Bit-exact |
| **4× GPUs (Tensor Split)** | `UD-Q4_K_M` | **320.4 tok/s** | **5,005 tok/s** | **501.0 tok/s** (`8` chats) | Bit-exact |
| **4× GPUs (Pipeline, 100% VRAM)** | `Q8_0` | **141.5–143.0 tok/s** | **3,393 tok/s** | **703.4 tok/s** (`12` chats) | 256K full-VRAM · Bit-exact |

- **1M context with `int8` memory:** Up to **256K tokens** fits completely in 16 GB VRAM; full **1M (`1,048,576`)** native context runs cleanly using host RAM while keeping ~3,000 VRAM expert slots.

---

## <img src="media/models/gemma4.png" width="18" height="18" align="absmiddle" alt=""> Gemma 4 26B-A4B (64K Context · Optional Draft Speedup)

Runs `UD-Q4_K_M` with `q8_0` conversation memory, fast batched prompt reading, and an optional `Q8_0` draft model (`--mtp`), while always keeping at least 1 GB VRAM free.

| Hardware | Mode | Writing Speed (`1K–2K` / `64K`) | Prompt Read (`2K` / `8K` / `16K`) | Answer Quality |
|---|---|---:|---:|---|
| **RTX 5060 Ti 16 GB (Linux)** | Default (normal) | **96.7 / 94.0 tok/s** | **3,021 / 2,822 / 2,593 tok/s** | Rounding-level loss ([more info](fork/QUALITY.md)) |
| **RTX 5060 Ti 16 GB (Linux)** | Default + `Q8_0` draft (`--mtp`) | **127.5 / 113.9 tok/s** | **3,021 tok/s** | Bit-exact vs default |
| **RTX 4070 Ti 12 GB (Windows 11)** | Default (`serve`, `64K`) | **97.8 tok/s** | — | Rounding-level loss ([more info](fork/QUALITY.md)) |
| **RTX 4070 Ti 12 GB (Windows 11)** | Default + `Q8_0` draft (`serve`, `64K`) | **107.5 tok/s** | — | Bit-exact vs default |
| **RTX 4070 Ti 12 GB (Windows 11)** | llama.cpp (reference, same PC) | 43.8–46.1 tok/s | 2,898 tok/s (`8K`) | Reference |

> *Quality note:* Opt-in `--fast` mode is **off by default** because it noticeably changes answers on Gemma 4.

---

## <img src="media/models/qwen.svg" width="18" height="18" align="absmiddle" alt=""> Qwen3.6-35B-A3B (262K Context)

Measured on **Windows 11 (RTX 4070 Ti 12 GB, i7-14700KF, 32 GB DDR5)** with thinking on and 262K context (`q8_0` RAM-resident memory). Full details in [Qwen3.6 12 GB Tuning](fork/QWEN36-12GB.md):

| Task | SlenderEngine (Draft On) | SlenderEngine (Normal) | llama.cpp (131K, same PC) |
|---|---:|---:|---:|
| Short answers | **134 tok/s** | 93.0–99.3 tok/s | 43–45 tok/s |
| Writing after a 50K prompt | **~98 tok/s** | 80.5–83.3 tok/s | 42 tok/s |
| Reading a 50K prompt | **~4,500 tok/s** | 4,418–4,531 tok/s | 599 tok/s (`1,588` w/ `-ub 2048`) |
| Follow-up prompt read (after 50K) | **~0.2 s** (new tokens only) | **~0.2 s** (new tokens only) | Re-reads or 42 tok/s gen |
| Disk paging | 0.00 GB/h | 0.00–0.01 GB/h | 0.5–4.2 GB/h |

---

## <picture><source media="(prefers-color-scheme: dark)" srcset="media/models/inkling-dark.png"><source media="(prefers-color-scheme: light)" srcset="media/models/inkling-light.png"><img src="media/models/inkling-light.png" width="18" height="18" align="absmiddle" alt=""></picture> Inkling-2-Mini (262K Context)

Measured on **RTX 5060 Ti 16 GB (Linux)** using native NVFP4 weights:

| Task | Prompt Length | Prompt Read | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---:|---:|---:|---|
| Reasoning | 29 | 185.0 tok/s | 73.7 tok/s | **114.8 tok/s** | Bit-exact |
| Coding | 35 | 424.4 tok/s | 74.8 tok/s | **130.4 tok/s** | Bit-exact |
| JSON / Structured | 39 | 468.8 tok/s | 74.8 tok/s | **156.9 tok/s** | Bit-exact |
| Writing | 26 | 176.1 tok/s | 75.1 tok/s | **107.9 tok/s** | Bit-exact |
| `1.5K` Context | 1,455 | **5,329.3 tok/s** | 68.0 tok/s | **80.4 tok/s** | Bit-exact |
| `4K` Context | 4,096 | **5,513.6 tok/s** | 67.5 tok/s | **126.4 tok/s** | Bit-exact |
| `50K` Copy | 49,500 | **3,943.3 tok/s** | 52.8 tok/s | **62.3 tok/s** | Bit-exact |
| `50K` Reasoning | 49,452 | **3,900.2 tok/s** | 52.8 tok/s | **51.1 tok/s** | Bit-exact |

**Smaller GPUs (8 / 10 / 12 GB VRAM)** — strict memory limits, zero crashes:

| GPU Limit | VRAM Used | Task | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---|---:|---:|---|
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`4K`) | 27.8 tok/s | **40.3 tok/s** | Bit-exact |
| **12 GB** (`--vram-budget 9.0`) | 10.33 GiB | Coding (`32K`) | — | **35.2 tok/s** | Bit-exact |
| **10 GB** (`--vram-budget 7.0`) | 8.33 GiB | Coding (`4K`) | 19.1 tok/s | **28.7 tok/s** | Bit-exact |
| **8 GB** (`--vram-budget 5.0`) | 6.33 GiB | Coding (`4K`) | 10.4 tok/s | **14.9 tok/s** | Bit-exact |

---

## <img src="media/models/minicpm.png" width="18" height="18" align="absmiddle" alt=""> MiniCPM5-15B-A2.5B (Pure Q8_0)

Measured on **RTX 5060 Ti 16 GB (Linux)** using full `Q8_0` weights (no extra compression on load):

| Task | Normal Writing | With Draft Speedup | Answer Quality |
|---|---:|---:|---|
| Reasoning | 109.7 tok/s | **142.8 tok/s** | Bit-exact |
| Coding | 109.5 tok/s | **145.7 tok/s** | Bit-exact |
| `4K` Context | — | **92.6 tok/s** | Bit-exact |
| `12 GB` GPU limit | 12.9 tok/s | **32.0 tok/s** | Bit-exact |
| Prompt Read (`4K` tokens) | **7,351.5 tok/s** (0.55 s) | — | Bit-exact |

---

## <img src="media/models/qwen.svg" width="18" height="18" align="absmiddle" alt=""> Qwen3.8-Flash-Next (262K Context, SSD-Streamed)

Measured on **Windows 11 (RTX 4070 Ti 12 GB, 32 GB DDR5)**, `IQ3_S`, `--kv int8`, 10 GiB RAM cache, thinking on (more in [Performance History](fork/PERFORMANCE.md)):

| Task | Measured Speed |
|---|---:|
| Short answers | **42.8–44.1 tok/s** |
| Writing after a 50K prompt | **36.6–43.0 tok/s** |
| Follow-up question | **34.1–39.6 tok/s** |
| Reading a 50K prompt | **2,864–2,881 tok/s** (`2,064–2,145` with defaults) |
| Disk paging / lowest free RAM | 0.00–0.01 GB/h · 2.7–2.8 GB free |
