English | [简体中文](REPORT.zh-CN.md)

# DeepSeek-V4.1-Flash-1214 Benchmarks (Smart-YAQA Balanced-RD)

Measured on **2× RTX PRO 6000 Blackwell Max-Q** (96 GB VRAM each, PCIe PHB, no NVLink) + **245 GiB host RAM**,
serving under rootless bubblewrap (`1214/runtime/serve_opt.sh`, `PRESET=balanced`, `GPU_SPEEDUPS=3`, `HOST_CACHE=512`,
`EXL3_HOST_CACHE_HOT=0`, `EXL3_HOST_THP=0`, `DSpark K=5`, 1M native context).

All raw JSON measurements and telemetry snapshots live in [`data/`](data/).

## 1. Candidate Comparison: Held-Out KL Divergence vs Official FP8

Evaluated against `deepseek-ai/DeepSeek-V4.1-Flash-1214` (official FP8 reference, top-512 logprobs) across 3 held-out
domains (24 × 2,048 = **49,152 token positions per domain**; 147,456 positions total):

| Candidate | Avg bpw | Hot 3-bit / Cold 2-bit | Agentic KL (nats) | Code KL (nats) | Neutral KL (nats) | Peak VRAM / GPU | Peak Host RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`balanced11200` (shipped)** | **2.729** | **11,200 / 4,160** | **0.00882** | **0.03844** | **0.05820** | **94.95 GiB** | **160.4 GiB** |
| `hybrid10064` (pure global RD) | 2.655 | 10,064 / 5,296 | 0.01174 | 0.04904 | 0.07919 | 84.2 GiB | 170.0 GiB |
| `allvram2000` (all-VRAM 2-bit bias) | 2.130 | 2,000 / 13,360 (GPU) | 0.01786 | 0.06721 | 0.11253 | 92.4 GiB | 127.5 GiB |

### Detailed `balanced11200` Accuracy vs Official FP8 Reference

| Domain | Positions | Mean KL (nats) | p95 KL | Top-1 Agreement | Top-5 Agreement | Ref PPL | Cand PPL | ΔPPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Agentic** | 49,152 | **0.00882** | 0.05239 | **98.18%** | **99.95%** | 1.3878 | 1.3893 | **+0.11%** |
| **Code** | 49,152 | **0.03844** | 0.18985 | **95.18%** | **99.79%** | 1.9172 | 1.9504 | **+1.73%** |
| **Neutral** | 49,152 | **0.05820** | 0.25980 | **92.41%** | **99.72%** | 2.9146 | 2.9771 | **+2.14%** |

Why `balanced11200` beats pure global RD (`hybrid10064`) by **22–26% lower KL** across every domain:
- Unconstrained global RD packed `L00–L19` near 384/384 and starved deep layers (`L21`: 5, `L23`: 8, `L24`: 3, `L29`: 9, `L36–39`: 5–23 hot experts), forcing >95% deep-layer routing over PCIe at 2-bit.
- `balanced11200` enforces structural anchor floors (`≥320/384` on `L00–L03` and `L36–L39`) and a global per-layer floor (`≥240/384`), filling the remaining 3-bit VRAM budget (`11,200` total) by normalized SwiGLU output `ΔMSE / E_y`. Result: **88.0%** global routed traffic at 3-bit VRAM (worst single layer **76.8%**), **97.5%** mean layer RD error closed (`100.0%` on `L36–L39`).

## 2. Throughput & Latency Matrix (`balanced11200` vs `allvram2000`)

Measured with `1214/bench/bench_speed_matrix.py` (`thinking=false`, `DSpark K=5`, warm CUDA graphs):

### Short-Prompt Concurrency Sweep

| Concurrency | `balanced11200` Agg Decode (tok/s) | Per-Stream (tok/s) | TTFT p50 | DSpark tok/step | `allvram2000` Agg Decode (tok/s) |
|---:|---:|---:|---:|---:|---:|
| **c = 1** | **143.4** | **143.4** | 0.140 s | 7.22 | 76.2 |
| **c = 4** | **194.8** | 49.9 | 0.439 s | 5.74 | 102.2 |
| **c = 8** | **233.4** | 29.6 | 0.971 s | 6.31 | 121.6 |
| **c = 16** | **280.3** | 17.9 | 0.614 s | 5.99 | 255.3 |

### Long-Context Single & Concurrent Sweep (`balanced11200`)

| Scenario | Actual Prompt Tokens | Agg Decode (tok/s) | Per-Stream (tok/s) | Prefill (tok/s) | TTFT p50 | DSpark tok/step |
|---|---:|---:|---:|---:|---:|---:|
| 2K, c = 1 | 2,274 | 70.3 | 70.3 | 1,928 | 1.18 s | 5.58 |
| **13K, c = 1** | 14,782 | **90.7** | **90.7** | **11,039** | **1.34 s** | 5.07 |
| **13K, c = 4** | 14,782 | **152.0** | **40.3** | 5,598 | 3.63 s | 5.66 |
| 16K, c = 1 | 18,204 | 71.2 | 71.2 | 9,020 | 2.02 s | 5.16 |
| **46K, c = 1** | 52,424 | **80.3** | **80.3** | **10,812** | **4.85 s** | 5.22 |

> Telemetry during the full `balanced11200` sweep (66 samples): post-warmup idle VRAM **90.8 GiB/GPU** (`92,937 MiB`),
> peak VRAM **94.95 GiB/GPU** (`97,230 / 97,887 MiB`), peak Host RAM **160.4 / 245 GiB** (`84.6 GiB` free), mean dual-GPU
> power **421.5 W**, peak GPU temp **84 / 86 °C**.

## 3. Data Files

- `plan-rd-cold2.json`: Exact 40-layer cold-expert assignment (4,160 cold 2-bit experts) loaded via `EXL3_HOST_EXPERTS`.
- `data/speed_yaqa_rd_balanced11200.json`, `data/speed_yaqa_rd_allvram2000.json`: Full speed & telemetry sweeps.
- `data/kl_yaqa_rd_{balanced11200,hybrid10064,allvram2000}_{agentic,code,neutral}.json`: Held-out KL & PPL results.
- `data/vram_*.txt`, `data/ram_*.txt`: Post-warmup `nvidia-smi` and `free -h` snapshots.
