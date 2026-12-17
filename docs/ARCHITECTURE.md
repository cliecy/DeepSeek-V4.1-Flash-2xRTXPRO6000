English | [简体中文](ARCHITECTURE.zh-CN.md)

# Architecture: 1214 Smart-YAQA Balanced-RD, PCIe Communication, VRAM & Host RAM

This document covers both the flagship **DeepSeek-V4.1-Flash-1214 (`balanced11200`, 2.729 bpw)** architecture and the
original **DeepSeek-V4.1-Flash-1017 (3.0 bpw)** baseline on **2× RTX PRO 6000 Blackwell Max-Q** (96 GB VRAM each,
PCIe PHB interconnect, no NVLink) + **245 GiB host RAM**.

---

## Part 1: DeepSeek-V4.1-Flash-1214 (`balanced11200`, 2.729 bpw)

![DeepSeek-V4.1-Flash-1214 Smart-YAQA Balanced-RD serving architecture](architecture-1214.en.svg)

### Precision & placement map

| Component | Shards / Disk | Quantization | Residence | Notes |
|---|---:|---|---|---|
| Hot routed MoE experts (**11,200 / 15,360**, 72.9%) | Shards 03–42 (`180.54 GiB` w/ cold + dense) | **EXL3 3-bit** | **2× GPU VRAM** (~69.6 GiB/GPU) | Serves **88.0%** of all routed tokens directly on Blackwell `xmoe_bulk` kernels |
| Cold routed MoE experts (**4,160 / 15,360**, 27.1%) | Shards 03–42 | **EXL3 2-bit** | **Pinned Host RAM** (~34.5 GiB total) | Async PCIe H2D overlap + **512-slot GPU LRU cache** (`EXL3_HOST_CACHE_HOT=0`) |
| MLA Attention, Shared Experts, Norms, Embed/LM Head | Shards 01–02, 43 (`2.60 GiB`) + dense slices | **Native BF16 / FP8** | **2× GPU VRAM** (~19.7 GiB/GPU w/ runtime + drafter) | Zero precision loss on attention & shared residual paths |
| MCG DSpark Drafter (`K=5`) | Shards 44–46 (`5.43 GiB`) | **EXL3 3-bit** | **2× GPU VRAM** | Separate `-drafter` pack avoids re-reading 313 GB on boot; measured **7.22 tok/step** at c=1 |
| Engram Memory Tables (192M rows × 256) | Shards 47–48 (`103.29 GiB`) | **INT4** (per-32 fp16 scales) | **Pinned Host RAM** (`25.75 GiB/rank` table) | Exact-size pinned allocations (`PIN_ROUND_MB=1024`) |

### Why Balanced-RD beats pure global RD (`hybrid10064`)

Every MoE layer has 384 experts. When optimizing globally by normalized SwiGLU output MSE reduction (`ΔMSE / E_y`) without
per-layer constraints, `hybrid10064` filled `L00–L19` to ~384/384 and starved deep layers (`L21`: 5, `L23`: 8, `L24`: 3,
`L29`: 9, `L36–L39`: 5–23 hot experts). That forced >95% of deep-layer expert activations over PCIe at 2-bit.

`balanced11200` (`1214/quantize/assemble_balanced_rd.py`) applies two structural constraints before global allocation:
1. **Input/output anchor floors:** `≥320 / 384` hot 3-bit experts on `L00–L03` and `L36–L39` (achieving 91.3%–96.8% VRAM
   hit rate and **100.0%** RD error closure on `L36–L39`).
2. **Global per-layer floor:** `≥240 / 384` hot 3-bit experts on every middle layer (worst-layer traffic hit rate **76.8%**,
   global mean **88.0%**, mean RD error closed **97.5%**), with the remaining 960 hot slots automatically concentrating in
   the highest-sensitivity layers (`L04–L07`, `L09`, `L11–L13` up to `366/384`, `L17`, `L19`).

### Inter-GPU PCIe communication impact (TP=2 over PHB, no NVLink)

On 2× RTX PRO 6000 workstations without NVLink, both GPUs communicate over **PCIe PHB** — sharing the same CPU root
complex bandwidth with host-RAM cold-expert H2D transfers and Engram lookups. Communication hits three points per step:

1. **MLA `o_proj` → AllReduce #1 (40×/step):** Attention heads are sharded across TP=2; both GPUs must synchronize the
   full hidden state before the MoE router selects Top-K experts.
2. **MoE `w2 / down_proj` + Shared Experts → AllReduce #2 (40×/step, primary coupling point):** Each expert's intermediate
   dimension is split across both GPUs. AllReduce #2 acts as a hard barrier right after cold-expert PCIe H2D transfers:
   any cold LRU miss on either GPU stalls the peer GPU, and under high concurrency (`c=8/16`) or long prefill, cold H2D
   reads, Engram lookups, and AllReduce compete on PCIe root bandwidth.
3. **LM Head & DSpark K=5 verification:** Small-packet AllReduce/AllGather latency per step.

**Mitigations built into `balanced11200` + `1214/runtime/serve_opt.sh`:**
- **`DS41_CAR=1` + `DS41_CAR_PCIE_IPC=1`:** Custom PCIe IPC AllReduce bypasses standard NCCL launch latency for small decode tensors.
- **`DS41_FP8AR=1`:** Compresses AllReduce payloads to FP8, **halving PCIe wire bytes**.
- **DSpark K=5 (`5–7.2 tok/step`):** Amortizes all 80+ AllReduce round-trips across 5–7 tokens in one forward step.
- **Balanced-RD floor (`≥240/384` every layer):** Keeps 88% of expert routing inside VRAM on every layer, eliminating the
  deep-layer PCIe congestion storms seen under pure global RD.

### Measured 1214 memory footprint (`balanced11200`)

| Resource | Idle (post-warmup) | Peak (16-stream / 52K sweep) | Capacity / Headroom |
|---|---:|---:|---:|
| **GPU 0 / GPU 1 VRAM** | **90.8 GiB** (`92,937 MiB`) | **94.95 GiB** (`97,230 MiB`) | `95.6 GiB` (`97,887 MiB`) · 0.65 GiB headroom |
| **Host RAM** | ~151 GiB | **160.4 GiB** | `245 GiB` · **84.6 GiB free** |
| **Compact FP8 KV Pool** | `2.81 GiB` total (`1.41 GiB/GPU`) | `2.81 GiB` (`N197_F=3`) | ~1.07M tokens shared pool |

### Mandatory mixed-bit runtime guardrails

- `EXL3_HOST_CACHE_HOT=0`: **Required whenever cold experts are 2-bit.** Prevents the 512-slot GPU cache from executing
  cached 2-bit weights through the 3-bit hot flat kernel.
- `EXL3_HOST_THP=0`: **Required on systemd-oomd hosts.** Avoids 2 MiB transparent hugepage compaction PSI stalls on large
  pinned allocations (prevents `systemd-oomd` kills at ~122 GiB).
- `VLLM_ENGINE_READY_TIMEOUT_S=7200`: Cold boot from spinning HDD reads 313 GB in ~45–72 min (~15–25 min warm cache,
  much faster on NVMe); 7200s ensures clean startup without IPC timeouts.

---

## Part 2: DeepSeek-V4.1-Flash-1017 Baseline (EXL3 3 bpw)

![Serving architecture (1017 baseline): client, vLLM scheduler, two GPUs with tensor parallelism, host RAM, disk](architecture.en.svg)

Numbers below are from the original 1017 runs in [results/README.md](../results/README.md) with `scripts/serve-bwrap.sh`:

- **Concurrency (thinking off):** `c=1`: 89–112 tok/s (`1.8K–890K` prompts); `c=2`: 117–141 tok/s total (59–70/stream);
  `c=4`: 132–162 tok/s total (33–40/stream); `c=8`: ~110 tok/s total (~14/stream).
- **Prefill:** ~5,000 tok/s with `NCCL_P2P_DISABLE=1` (host shared-memory AllReduce).
- **VRAM per GPU:** 89.9 GB idle / 95.4 GB peak at ~1M context (~71 GB hot 70% 3-bit experts + ~20 GB non-routed/drafter/graphs + 2.1 GiB KV).
- **Host RAM:** ~180–186 GiB used of 245 GiB (103 GiB pinned int4 Engram + ~56 GiB cold 30% 3-bit experts + ~22 GiB buffers, using `PIN_ROUND_MB=1024`).
