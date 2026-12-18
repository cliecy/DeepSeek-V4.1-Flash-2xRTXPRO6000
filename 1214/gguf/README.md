English | [简体中文](README.zh-CN.md)

# DeepSeek-V4.1-Flash-1214 — LM Studio Ready GGUF Guide

Ready-to-run, **100% stock mainline `llama.cpp` / LM Studio compatible** GGUF quantizations of
**[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (revision `1589ebaa`),
published at **[cliecy/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1214-GGUF)**.

Unlike the earlier 1017 GGUF route (which required a custom `llama.cpp` PR branch, 7 patches, and manual `-ot`
overrides), **mainline `ggml-org/llama.cpp` (`e13eac1`) now natively supports `deepseek41`**, including:
- Automatic lazy CPU/mmap prefetching for the Engram table (`per_layer_token_embd.weight`) — **no manual `-ot` overrides needed in LM Studio**.
- Native multimodal vision via **`mmproj-BF16.gguf`** (`0.91 GiB`, auto-detected by LM Studio).
- Embedded official DeepSeek-V4.1 Jinja chat template (`16,969` bytes).
- Optional **`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`** (`8.00 GiB`) speculative drafter.

---

## One-Click Deployment in LM Studio

1. **Update `llama.cpp` Runtime in LM Studio:**
   Open LM Studio → **Discover** → **Runtimes** → update **`llama.cpp`** (CUDA / Metal / Vulkan) to the latest version so native `deepseek41` + PLE lazy Engram loading is active.
2. **Search & Download:**
   In LM Studio **Discover**, search:
   ```text
   cliecy/DeepSeek-V4.1-Flash-1214-GGUF
   ```
   Choose **`UD-IQ2_S`** or **`UD-IQ2_XS`**. Shard `00001` is a `5.6 MiB` metadata-only header (`--no-tensor-first-split`) so LM Studio reads model metadata instantly and downloads the vision projector `mmproj-BF16.gguf` automatically.
3. **Recommended Load Settings:**

| Hardware Target | Recommended Variant | GPU Offload | Tensor Split | Flash Attention | KV Cache | Notes |
|---|---|---:|---|---|---|---|
| **2× RTX PRO 6000 (192 GB VRAM + ≥192–256 GB RAM)** | **`UD-IQ2_S`** (`271.61 GiB`) | Max (all 40 layers) | **`48,52`** | ON | `Q8_0` or `F16` | All 40 MoE layers (`168.61 GiB`) fit in 192 GB VRAM (~23 GiB free for KV cache); `103.00 GiB` `Q4_0` Engram stays lazy-mmap'd on CPU RAM |
| **2× RTX PRO 6000 (Max Context / DSpark)** | **`UD-IQ2_XS`** (`217.91 GiB`) | Max (all 40 layers) | **`48,52`** | ON | `Q8_0` | `157.83 GiB` non-Engram leaves ~34 GiB free VRAM for long KV cache + vision + optional DSpark drafter |
| **Apple Silicon Mac Studio (256 GB Unified Memory)** | **`UD-IQ2_XS`** (`217.91 GiB`) | Max (Metal) | Auto | ON | `Q8_0` | Entire model (`217.91 GiB`) fits inside 256 GB unified memory with ~38 GB headroom |

> **Why `Tensor Split = 48,52` on 2 GPUs?**
> Layer 20 produces the ratio-1 compressed KV cache read by layers 21–39. A default 50/50 split places layer 20 on GPU0
> while its readers live on GPU1, forcing 18 cross-PCIe KV copies per token. Setting **`48,52`** places layer 20 onto
> GPU1 alongside layers 21–39.

---

## Variant Comparison & Tensor Audit

Both variants are audited across all **1,043 / 1,043** tensors (exact manifests: [`allocation_UD-IQ2_S.json`](allocation_UD-IQ2_S.json) and [`allocation_UD-IQ2_XS.json`](allocation_UD-IQ2_XS.json)):

| Variant | Total Disk | Non-Engram (VRAM) | Engram PLE (CPU/mmap) | Avg BPW | Shards |
|---|---:|---:|---:|---:|---:|
| **`UD-IQ2_S`** | **`271.61 GiB`** | **`168.61 GiB`** | `103.00 GiB` (`Q4_0`) | `3.12 bpw` | 8 (`00001` = 5.6 MiB) |
| **`UD-IQ2_XS`** | **`217.91 GiB`** | **`157.83 GiB`** | `60.08 GiB` (`Q2_K`) | `2.50 bpw` | 7 (`00001` = 5.6 MiB) |
| **`mmproj-BF16.gguf`** | `0.91 GiB` | `0.91 GiB` | — | `BF16` | 1 |
| **`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`** | `8.00 GiB` | `8.00 GiB` | — | `Q8_0` | 1 |

### Three Quantizer-Side Engineering Fixes (Zero Custom Runtime Needed)

1. **`LLAMA_QUANT_DITHER_ZEROS=1` ([`llama-quant-dither-zeros.patch`](llama-quant-dither-zeros.patch)):**
   Official `DeepSeek-V4.1-Flash-1214` routed experts are stored in native `MXFP4` with ~12% exact `0.0f` values.
   Because `IQ2_XS` / `IQ2_S` / `IQ3_XXS` grids have no exact zero level, mainline `ggml-quants.c` assigns positive sign
   to every `0.0f`, accumulating row-wide bias. Our quantizer-only patch gives exact zeros a deterministic unbiased
   `±1e-20f` tie-breaker before quantization while producing 100% standard GGUF files readable by stock LM Studio.
2. **Smart-YAQA 40-Layer Sensitivity Tiers ([`make_tensor_types.py`](make_tensor_types.py)):**
   Derived from our real 320 × 4,096 multi-domain (`Neutral / Code / Agentic`) SwiGLU output-MSE measurements:
   - **Tier 0 (12 layers — `L00–03, L11–13, L32, L36–39`):** highest sensitivity anchors & spikes (`IQ3_XXS`/`IQ2_S` in `UD-IQ2_S`; `Q2_K`/`IQ2_XS` in `UD-IQ2_XS`).
   - **Tier 1 (7 layers — `L04–07, L09, L17, L19`):** high-sensitivity early/mid layers (`Q2_K`/`IQ2_S` in `UD-IQ2_S`; `IQ2_S`/`IQ2_XS` in `UD-IQ2_XS`).
   - **Tier 2 (21 layers — remaining):** resilient layers (`IQ2_S`/`IQ2_XS` in `UD-IQ2_S`; `IQ2_XS` in `UD-IQ2_XS`).
3. **Full Protection of Architectural Control Tensors:**
   Mainline `llama-quant.cpp` (`e13eac1`) does not yet exempt `deepseek41` control weights from low-bit fallback. Our
   recipe explicitly locks:
   - **`F32` (`0.44 GiB`):** `hc_attn_fn`, `hc_ffn_fn` (mHC dynamic routing), `ffn_gate_inp` (MoE routers), `engram_gate`, norms, biases, sinks.
   - **`F16` (`0.12 GiB`):** `indexer.attn_q_b/k/proj` (Lightning Indexer), `attn_compressor_kv/gate`.
   - **`Q8_0` (`8.03 GiB`):** `token_embd`, `output`, all dense attention (`attn_q_a/b`, `attn_kv`, `attn_output_a/b`), `engram_kv`, and all `ffn_*_shexp` shared experts.

---

## CLI Alternative (`llama-server`)

```bash
# 2x RTX PRO 6000: UD-IQ2_S + Vision
llama-server \
  -m UD-IQ2_S/DeepSeek-V4.1-Flash-1214-UD-IQ2_S-00001-of-00008.gguf \
  --mmproj mmproj-BF16.gguf \
  -ngl 999 -ts 48,52 -fa on \
  -ctk q8_0 -ctv q8_0 \
  -c 65536 --jinja \
  --host 127.0.0.1 --port 8080

# Optional: UD-IQ2_XS + Vision + DSpark speculative drafter
llama-server \
  -m UD-IQ2_XS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XS-00001-of-00007.gguf \
  --mmproj mmproj-BF16.gguf \
  -md dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  -ngl 999 -ts 48,52 -fa on \
  -ctk q8_0 -ctv q8_0 \
  -c 65536 --jinja \
  --host 127.0.0.1 --port 8080
```

---

## Rebuilding from Scratch (CPU-Only)

Requires ~1.2 TB temporary disk (peak while holding `base-bf16.gguf` + one output quant) and ~64 GB+ RAM:

```bash
WORK_DIR=/fast/disk/dsv41-1214-gguf THREADS=32 bash 1214/gguf/build_1214_gguf.sh
```

Verified SHA-256 checksums for all 17 published GGUF files are in [`SHA256SUMS`](SHA256SUMS).
