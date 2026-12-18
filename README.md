English | [简体中文](README.zh-CN.md)

# DeepSeek-V4.1-Flash on 2× RTX PRO 6000 (1214 & 1017 · 1M context · up to 143 tok/s · no Docker, no root)

End-to-end quantization, rootless serving (`crane` + `bubblewrap` + `vLLM`/`EXL3`, plus `llama.cpp` GGUF), and
benchmarks for running **[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** and
**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** with the **full 1M-token
context** on **2× RTX PRO 6000 Blackwell Max-Q** (96 GB VRAM each, PCIe PHB, no NVLink) and 245 GiB host RAM.

## At a glance: 1214 (Recommended) vs 1017

| Track | Quantization & Placement | Single-stream Decode | Aggregate Decode | Prefill | Quality / Accuracy | VRAM / Host RAM |
|---|---|---:|---:|---:|---|---:|
| **1214 Smart-YAQA Balanced-RD** *(flagship)* | **2.729 bpw** (11,200 hot 3-bit VRAM + 4,160 cold 2-bit RAM + int4 Engram + 3-bit DSpark) | **143.4 tok/s** (short) · 80–91 tok/s (13K–46K) | **194.8** (c=4) · **233.4** (c=8) · **280.3 tok/s** (c=16) | **10.8–11.0K tok/s** | KL vs official FP8: **Agentic 0.00882** (ΔPPL +0.11%, Top-1 98.2%), Code 0.03844, Neutral 0.05820 | 90.8 idle / 94.95 peak GiB · **160.4 GiB** RAM |
| **1214 GGUF (`LM Studio` / `llama.cpp`)** *(zero-setup desktop)* | **`UD-IQ2_S`** (271.6 GiB · 168.6 GiB non-Engram + Q4_0 Engram) & **`UD-IQ2_XS`** (217.9 GiB · 157.8 GiB non-Engram + Q2_K Engram) + `mmproj` + `dspark` | Stock mainline `llama.cpp` (`e13eac1`) · **zero custom binary** | — | — | Smart-YAQA 40-layer tiers + `LLAMA_QUANT_DITHER_ZEROS=1` + 100% control-tensor protection; see [1214/gguf/README.md](1214/gguf/README.md) | 2× 96 GB VRAM (`-ts 48,52`) or **256 GB Mac Studio** |
| **1017 EXL3 3bpw** *(legacy)* | **3.000 bpw** (70% VRAM / 30% RAM, uncalibrated PixelML + int4 Engram + MXFP4 DSpark) | **89–112 tok/s** (2K–890K) | 117–141 (c=2) · 132–162 tok/s (c=4) | ~5,000 tok/s | 15/15 needle to 1.0M; GSM8K 99%, MATH-500 88% (96% think), HumanEval 98%, MMLU-Pro 75%, C-Eval 93%, tools 10/10 | 89.9 idle / 95.4 peak GiB · ~186 GiB RAM |
| **1017 GGUF (`llama.cpp`)** | IQ2_XS / IQ1_S (+ REAP/count pruned variants) | ~45 tok/s (16K, Q2_K w/ 7 patches) | — | — | See [docs/LLAMACPP-FIXES.md](docs/LLAMACPP-FIXES.md) | Fits 2× 96 GB + RAM |

Full measurements:
- **1214 (vLLM EXL3 flagship)**: [1214/results/README.md](1214/results/README.md) ([中文](1214/results/REPORT.zh-CN.md))
- **1214 (LM Studio / mainline GGUF)**: [1214/gguf/README.md](1214/gguf/README.md) ([中文](1214/gguf/README.zh-CN.md))
- **1017**: [results/README.md](results/README.md) ([中文](results/REPORT.zh.md))
- **Architecture, memory layout & PCIe communication**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ([中文](docs/ARCHITECTURE.zh-CN.md))

---

## Quickstart: ready-to-run packs on Hugging Face

Both EXL3 releases ship with a prebuilt sm_120 runtime overlay (~50 MB of added/patched files only — `run.sh` pulls the
official `vllm/vllm-openai` image by digest with `crane`, so no NVIDIA libraries are redistributed) and a one-command
launcher. **No Docker, no root, no compiling.**

### DeepSeek-V4.1-Flash-1214 (Smart-YAQA Balanced-RD, 2.729 bpw — Recommended)

```bash
hf download cliecy/DeepSeek-V4.1-Flash-1214-EXL3-2.73bpw-2xRTXPRO6000 --local-dir dsv41-1214
bash dsv41-1214/run.sh        # checks host, sets up runtime once, serves http://127.0.0.1:8000/v1
```

### DeepSeek-V4.1-Flash-1214 — One-Click LM Studio (GGUF, No Custom Binary)

1. Update LM Studio's `llama.cpp` runtime to latest (*Discover → Runtimes → `llama.cpp`*).
2. Search **`cliecy/DeepSeek-V4.1-Flash-1214-GGUF`** in LM Studio and pick:
   - **`UD-IQ2_S`** (`271.61 GiB` total · `168.61 GiB` non-Engram) — quality-first for 2× RTX PRO 6000 (`Tensor Split = 48,52`).
   - **`UD-IQ2_XS`** (`217.91 GiB` total · `157.83 GiB` non-Engram) — fits **256 GB Mac Studio** or leaves ~34 GiB VRAM on 2× RTX PRO 6000.
3. Load directly: mainline `llama.cpp` natively keeps Engram (`per_layer_token_embd`) lazy-mmap'd on CPU RAM and auto-detects `mmproj-BF16.gguf` for vision. Full LM Studio & `llama-server` guide: [1214/gguf/README.md](1214/gguf/README.md).

### DeepSeek-V4.1-Flash-1017 (EXL3 3 bpw)

```bash
hf download cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000 --local-dir dsv41-1017
bash dsv41-1017/run.sh        # checks host, sets up runtime once (~4 min on NVMe), serves http://127.0.0.1:8000/v1
```

---

## Hugging Face Model Zoo (`cliecy/*`)

All quantized DeepSeek-V4.1-Flash releases published under [`cliecy`](https://huggingface.co/cliecy):

| Release | Base | Format / Stack | Disk Size | Notes & Best For |
|---|---|---|---:|---|
| **[DeepSeek-V4.1-Flash-1214-EXL3-2.73bpw-2xRTXPRO6000](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1214-EXL3-2.73bpw-2xRTXPRO6000)** | 1214 | EXL3 Balanced-RD (3b hot / 2b cold) · vLLM | **292 GiB** | **Flagship.** Calibrated Smart-YAQA, 143/280 tok/s, 1M ctx, Agentic KL 0.00882, ready-to-run `run.sh` |
| **[DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1214-GGUF)** | 1214 | GGUF `UD-IQ2_S` + `UD-IQ2_XS` · **LM Studio** / `llama.cpp` | **272 / 218 GiB** | **One-click LM Studio.** Stock mainline `llama.cpp` (PLE lazy Engram), `mmproj-BF16` + `dspark-Q8_0`, Smart-YAQA tiers + zero-dither fix |
| **[DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000)** | 1017 | EXL3 3 bpw · vLLM | 311 GiB | Ready-to-run 1017 pack + sm_120 overlay + `run.sh`; 89–112 tok/s, 15/15 1M needle |
| **[DeepSeek-V4.1-Flash-1017-UD-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-UD-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · `llama.cpp` | 263 GiB | Full 384-expert dynamic imatrix GGUF (no expert pruning) |
| **[DeepSeek-V4.1-Flash-1017-V2-reap288-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V2-reap288-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · REAP-288 | 224 GiB | 25% experts pruned via REAP (288/384 kept) |
| **[DeepSeek-V4.1-Flash-1017-V1b-count288-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V1b-count288-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Count-288 | 224 GiB | 288/384 kept by routing count (updated imatrix) |
| **[DeepSeek-V4.1-Flash-1017-V1-count288-oldimatrix-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V1-count288-oldimatrix-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Count-288 | 224 GiB | Ablation baseline with earlier imatrix |
| **[DeepSeek-V4.1-Flash-1017-V3-IQ1S-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V3-IQ1S-GGUF)** | 1017 | GGUF IQ1_S · 384 experts | 208 GiB | Ultra-compact full-expert IQ1_S |
| **[DeepSeek-V4.1-Flash-1017-V3-320-IQ1S-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V3-320-IQ1S-GGUF)** | 1017 | GGUF IQ1_S · 320 experts | 192 GiB | Compact 320-expert IQ1_S |
| **[DeepSeek-V4.1-Flash-1017-V3-304-IQ1S-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V3-304-IQ1S-GGUF)** | 1017 | GGUF IQ1_S · 304 experts | 188 GiB | Compact 304-expert IQ1_S |
| **[DeepSeek-V4.1-Flash-1017-V6-codezh-reap192-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6-codezh-reap192-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · REAP-192 (Code+ZH) | 186 GiB | 50% pruned (192/384) calibrated for code + Chinese |
| **[DeepSeek-V4.1-Flash-1017-V6e-codezh-reap176gen16-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6e-codezh-reap176gen16-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · REAP-176+Gen16 | 186 GiB | 192/384 hybrid code/ZH + general protection |
| **[DeepSeek-V4.1-Flash-1017-V6d-codezh-mixed192-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6d-codezh-mixed192-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Mixed-192 | 186 GiB | 192/384 mixed REAP + count scoring |
| **[DeepSeek-V4.1-Flash-1017-V6c-codezh-count192-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6c-codezh-count192-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Count-192 | 186 GiB | 192/384 routing-count baseline |

---

## Architecture: 1214 Smart-YAQA Balanced-RD (`2.729 bpw`)

![DeepSeek-V4.1-Flash-1214 Smart-YAQA Balanced-RD serving architecture](docs/architecture-1214.en.svg)

What changed from 1017 to **1214 Smart-YAQA Balanced-RD**:

1. **Multi-domain activation-aware dual-bitrate EXL3 quantization (`1214/quantize/`):**
   - Instead of uncalibrated uniform 3-bit, we capture 320 × 4,096 (= 1.31M tokens) of real multi-domain MoE activations
     (`Neutral / Code / Agentic`) from official `deepseek-ai/DeepSeek-V4.1-Flash-1214`, and quantize all 15,360 routed
     experts (40 layers × 384 experts) at **both K=3 and K=2** (`quantize_smart_yaqa.py`), measuring exact SwiGLU output
     MSE `ΔMSE` for every expert.
2. **Balanced Per-Expert Rate-Distortion allocator (`assemble_balanced_rd.py`):**
   - Unconstrained global RD (`hybrid10064`) saturated `L00–L19` near 384/384 and starved deep layers (`L21`: 5, `L24`: 3,
     `L36–39`: 5–23 hot experts), forcing >95% of deep-layer routing across PCIe at 2-bit and starving the final layers.
   - `balanced11200` enforces structural **anchor floors (`≥320/384` on `L00–L03` and `L36–L39`)** and a **base floor
     (`≥240/384` on every layer)**, filling the remaining budget up to **11,200 hot 3-bit VRAM experts** (`~69.6 GiB/GPU`)
     by normalized `ΔMSE / total_y_energy`. The remaining **4,160 cold experts** are stored at **EXL3 2-bit in pinned Host
     RAM (`~34.5 GiB`, -48% vs 3-bit cold)**, backed by a **512-slot GPU LRU cache**.
   - Result: **88.0%** global routed traffic hits 3-bit VRAM (worst layer **76.8%**), **97.5%** mean layer RD error
     closed (`100.0%` on `L36–L39`), cutting KL by **22–26%** vs pure global RD and **43–51%** vs all-VRAM 2-bit.
3. **Decoupled Blackwell pure-GPU speedups (`1214/runtime/serve_opt.sh`, `GPU_SPEEDUPS=3`):**
   - Built on top of the updated `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000` recipe (`xmoe_bulk`,
     `sparse_mla_epilogue`, `mxfp8_pingpong`, `DSpark N219`, compact 2.81 GiB 1M FP8 KV pool `N197_F=3`, custom PCIe IPC
     FP8 AllReduce `DS41_CAR_PCIE_IPC=1` + `DS41_FP8AR=1`), decoupled from `CPU_EXPERTS=1` so standard workstation CPUs get
     the full speedup (`143.4 tok/s` c=1, `280.3 tok/s` c=16, `11.0K tok/s` prefill).
4. **Two critical mixed-bit production guardrails discovered during bring-up:**
   - **`EXL3_HOST_CACHE_HOT=0` (mandatory when cold experts are 2-bit):** leaving the default `1` routes cached 2-bit cold
     experts through the 3-bit hot flat kernel, causing silent output corruption.
   - **`EXL3_HOST_THP=0` (mandatory on systemd-oomd hosts):** 2 MiB transparent hugepage compaction on large pinned host
     allocations triggers memory PSI stalls that cause `systemd-oomd` to kill user scopes around ~122 GiB; disabling THP
     keeps 160.4 GiB peak RAM rock-solid.

Full breakdown of memory, PCIe PHB inter-GPU AllReduce coupling, and 1214 vs 1017 tuning: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Rebuilding 1214 from scratch

### Requirements
- 2× `sm_120` GPUs with 96 GB VRAM each (RTX PRO 6000 Blackwell), CUDA 13 driver (tested: 595.x / CUDA 13.2).
- **Host RAM:** ~245 GiB (1214 `balanced11200` peaks at **160.4 GiB**, leaving ~85 GiB free).
- **Disk:** ~314 GB for the final 1214 pack + ~30 GB for the rootless runtime (more during quantization if holding official FP8 weights + activations).
- Linux with unprivileged `bwrap` (bubblewrap ≥ 0.8), `curl`, `git`, `python3`, `zstd`, and `hf` CLI.

### 1. Build rootless runtime (`1214/runtime/build_runtime.sh`)

Fetches `crane`, exports the pinned `vllm/vllm-openai` image, applies the 1214 vLLM patches (`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000` @ `f39eeeba`), installs `vllm-exl3` + `ExLlamaV3`, and compiles all 8 custom `sm_120a` kernels:

```bash
export PROJ_ROOT=/fast/disk/dsv41-1214
# Fetch the diffbot 1214 recipe into $PROJ_ROOT/upstream-diffbot-1214 first:
hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 \
  --revision f39eeeba84861e62350d19ed7f9152e7db93fd4a --include "recipe/*" \
  --local-dir "$PROJ_ROOT/upstream-diffbot-1214"
bash 1214/runtime/build_runtime.sh
```

### 2. Quantize & assemble `balanced11200` (`1214/quantize/`)

```bash
# (a) Build multi-domain calibration corpus (Neutral / Code / Agentic)
python3 1214/quantize/build_multidomain_calib.py --out "$PROJ_ROOT/calib/calib_1214_multidomain.txt"

# (b) Capture MoE activations from official-1214, then run dual-bitrate Smart-YAQA (K=3,2) across layers L00..L39
1214/runtime/ctr.sh -b "$PROJ_ROOT:$PROJ_ROOT" -- \
  python3 "$PROJ_ROOT/quantize/quantize_smart_yaqa.py" --bits 3,2 ...

# (c) Assemble balanced11200 pack (11,200 hot 3-bit, anchor>=320, base>=240) + -drafter pack
python3 1214/quantize/assemble_balanced_rd.py \
  --src "$PROJ_ROOT/models/official-1214" \
  --quant-dir "$PROJ_ROOT/models/yaqa_dual" \
  --drafter "$PROJ_ROOT/models/drafter-q3" \
  --engram "$PROJ_ROOT/models/engram-int4" \
  --out "$PROJ_ROOT/models/dsv41-1214-yaqa-rd-balanced11200" \
  --num-3bit-experts 11200 --base-floor 240 --anchor-floor 320
```

### 3. Serve (`1214/runtime/serve_opt.sh`)

```bash
PACK="$PROJ_ROOT/models/dsv41-1214-yaqa-rd-balanced11200" \
PLAN="$PACK/plan-rd-cold2.json" \
DRAFT_PACK="${PACK}-drafter" \
PRESET=balanced GPU_SPEEDUPS=3 CPU_EXPERTS=0 EXL3_COLD_ON_GPU=0 \
HOST_CACHE=512 EXL3_HOST_CACHE_HOT=0 EXL3_HOST_THP=0 \
VLLM_ENGINE_READY_TIMEOUT_S=7200 \
API_KEY=change-me HOST=127.0.0.1 PORT=8000 \
SERVED=deepseek/DeepSeek-V4.1-Flash-1214-YAQA-RD \
bash 1214/runtime/serve_opt.sh
```

Set `API_KEY=""` when running behind a localhost reverse proxy (e.g. LLMHub v2) that handles auth upstream.

### 4. Benchmark (`1214/bench/`)

- `1214/bench/bench_speed_matrix.py`: sweeps single-stream length (`2K–46K`), short concurrency (`c=1,4,8,16`), and 13K long-context concurrency (`c=1,4`) with live VRAM/RAM/power telemetry.
- `1214/bench/kl_eval.py`: captures and scores top-512 held-out KL divergence, top-1/top-5 agreement, and PPL against official FP8 across `neutral`, `code`, and `agentic` domains.

---

## DeepSeek-V4.1-Flash-1017 (EXL3 3 bpw & `llama.cpp` GGUF)

All original 1017 scripts, patches, and benchmark suites remain intact at the repository root:

- **EXL3 3 bpw rootless pipeline (`scripts/`):**
  - `scripts/fetch.sh` → `scripts/build-bwrap.sh` → `scripts/download.sh` (`PixelML/DeepSeek-V4.1-Flash-1017-EXL3-3bpw` @ `3d095b72` + official 1017 shards 47–48 @ `1bae0e10`) → `scripts/prepare_pack.sh` (`assemble_pack_1017.py`) → `scripts/serve-bwrap.sh`.
  - Checksums for official 1017 Engram shards:
    - `76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5  model-00047-of-00048.safetensors`
    - `9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd  model-00048-of-00048.safetensors`
  - Original 1017 evaluation harness & outputs: [results/README.md](results/README.md) (`results/eval/run_all.sh`).
- **`llama.cpp` / GGUF route (`patches/llama.cpp/`):**
  - 7 patches on top of [ggml-org/llama.cpp#28696](https://github.com/ggml-org/llama.cpp/pull/28696) (long-context candidate mask, fused lightning indexer, multi-GPU & `llama-imatrix` fixes), raising Q2_K GGUF 16K decode from 23 to 45 tok/s on 2× RTX PRO 6000 (`-ts 48,52`). Details: [docs/LLAMACPP-FIXES.md](docs/LLAMACPP-FIXES.md).

---

## Pinned versions

| Component | Version |
|---|---|
| vLLM image (1214 & 1017) | `vllm/vllm-openai@sha256:8896fd7b29fc4ee7ce839f146cb4757984c476ec79d0234ffa8c995dee6e339a` (nightly-5555a2d8, torch 2.13.0+cu130, FlashInfer 0.7.0.post1, NCCL 2.30.7) |
| diffbot 1214 recipe | `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000@f39eeeba84861e62350d19ed7f9152e7db93fd4a` |
| diffbot 1017 recipe | `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000@6062be5f0f43c50ba562ef4e7087d4fc83eea36c` |
| vllm-exl3 | `vcruz305/vllm-exl3@d3cfd394920360d69f820d2dc96f8292a9e10283` |
| ExLlamaV3 | `turboderp-org/exllamav3@5be886578ec80324c2c715269387be2058724b6e` |
| sfxnz recipe | `sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark@460ac89c7df1eea4db8a731f1feb807f1584f359` |
| Official 1214 weights | `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522` |
| Mainline `llama.cpp` (1214 GGUF) | `ggml-org/llama.cpp@e13eac1` (+ quantizer-only `1214/gguf/llama-quant-dither-zeros.patch`) |
| 1214 GGUF `imatrix` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` (`imatrix_unsloth.gguf_file`, MIT) |
| 1017 weights | `PixelML/DeepSeek-V4.1-Flash-1017-EXL3-3bpw@3d095b724ed4f3abb519cc1cda64c290a0e0b0c5`, `deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170` |
| crane | go-containerregistry v0.22.1 |

## Repository layout

| Path | Contents |
|---|---|
| `1214/quantize/` | Multi-domain calibration, dual-bitrate Smart-YAQA quantizer (`K=3,2`), Balanced-RD & optimal pack assemblers |
| `1214/runtime/` | Rootless 1214 runtime builder (`build_runtime.sh`), `ctr.sh`, `env.sh`, and `serve_opt.sh` (`GPU_SPEEDUPS=3`) |
| `1214/bench/` | Concurrency/length TPS matrix (`bench_speed_matrix.py`) and top-512 held-out KL evaluator (`kl_eval.py`) |
| `1214/results/` | 1214 benchmark report ([EN](1214/results/README.md), [ZH](1214/results/REPORT.zh-CN.md)), `plan-rd-cold2.json`, and all raw JSON/telemetry snapshots |
| `1214/gguf/` | 1214 LM Studio / mainline `llama.cpp` GGUF guide ([EN](1214/gguf/README.md), [ZH](1214/gguf/README.zh-CN.md)), Smart-YAQA recipe (`make_tensor_types.py`), `build_1214_gguf.sh`, `llama-quant-dither-zeros.patch`, `allocation_*.json`, and `SHA256SUMS` |
| `scripts/` | 1017 rootless build, download, assembly, serve, and monitoring scripts (`serve-bwrap.sh`, `assemble_pack_1017.py`, `nccl_test.py`) |
| `patches/` | Reference diffs against diffbot 1017 recipe + 7 `patches/llama.cpp/` patches for GGUF |
| `results/` | 1017 benchmark report ([EN](results/README.md), [ZH](results/REPORT.zh.md)), eval harness, and raw 1017 data |
| `docs/` | Architecture & PCIe/VRAM/RAM deep-dive ([EN](docs/ARCHITECTURE.md), [ZH](docs/ARCHITECTURE.zh-CN.md)) + SVG diagrams; `llama.cpp` fixes ([EN](docs/LLAMACPP-FIXES.md), [ZH](docs/LLAMACPP-FIXES.zh-CN.md)) |

## Credits

- **DeepSeek-AI**: DeepSeek-V4.1-Flash-1214 & DeepSeek-V4.1-Flash-1017 (MIT).
- **diffbot**: 2× RTX PRO 6000 serving recipes (`sm_120` fixes, `xmoe`/`xmoe_bulk`/`xmoe_do` kernels, host-RAM cold experts, int4 Engram, DSpark N219 & compact 1M KV).
- **PixelML** & **coolbho3k**: 1017 / legacy EXL3 3 bpw packs and baseline layouts.
- **sfxnz**: 2× DGX Spark V4.1 EXL3 vLLM recipe helpers.
- **turboderp**: ExLlamaV3.
- **vcruz305 & Mia's AI Lab**: vllm-exl3.
- **Unsloth**: MIT-licensed `DeepSeek-V4.1-Flash-1214` calibration `imatrix` reused for 1214 GGUF quantization.
- **The vLLM, FlashInfer, and llama.cpp teams.**

See [NOTICE.md](NOTICE.md) for licenses.
