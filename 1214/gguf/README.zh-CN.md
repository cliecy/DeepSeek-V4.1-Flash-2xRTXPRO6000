[English](README.md) | 简体中文

# DeepSeek-V4.1-Flash-1214 — LM Studio 开箱即用 GGUF 部署指南

面向 **LM Studio** 与 **主线 `llama.cpp`** 的开箱即用动态 imatrix GGUF 发行版，基于官方
**[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**（`1589ebaa`），
权重发布于 **[cliecy/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1214-GGUF)**。

相比早期的 1017 GGUF 路线（需要魔改 `llama.cpp` PR 分支、7 个补丁以及手写 `-ot` 参数），**主线 `ggml-org/llama.cpp`（`e13eac1`）现已原生合入 `deepseek41` 架构**：
- **Engram 自动懒加载**：`per_layer_token_embd.weight`（PLE）由主线自动驻留 CPU/mmap 并按需预取，**LM Studio 中无需任何手动 `-ot` 覆盖**。
- **开箱支持多模态视觉**：配套 **`mmproj-BF16.gguf`**（`0.91 GiB`），LM Studio 自动识别启用识图。
- **完整内嵌官方对话模板**：内嵌 `16,969` 字节官方 DeepSeek-V4.1 Jinja 模板。
- **可选投机加速草稿头**：附带 **`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`**（`8.00 GiB`）。

---

## LM Studio 三步一键部署

1. **升级 LM Studio 内置的 `llama.cpp` 运行时**：
   打开 LM Studio → **Discover** → **Runtimes** → 将 **`llama.cpp`**（CUDA / Metal / Vulkan）更新至最新版，以启用原生 `deepseek41` 与 PLE Engram 懒加载。
2. **搜索并一键下载**：
   在 LM Studio **Discover** 搜索框输入：
   ```text
   cliecy/DeepSeek-V4.1-Flash-1214-GGUF
   ```
   选择 **`UD-IQ2_S`** 或 **`UD-IQ2_XS`**。`00001` 为仅 `5.6 MiB` 的纯元数据头分片（`--no-tensor-first-split`），LM Studio 可秒读模型信息并自动拉齐分片与视觉投影 `mmproj-BF16.gguf`。
3. **推荐加载参数**：

| 硬件平台 | 推荐版本 | GPU Offload | Tensor Split | Flash Attention | KV Cache | 说明 |
|---|---|---:|---|---|---|---|
| **2× RTX PRO 6000（192 GB 显存 + ≥192–256 GB 内存）** | **`UD-IQ2_S`**（`271.61 GiB`） | 满层（全部 40 层） | **`48,52`** | 开启 | `Q8_0` 或 `F16` | 非 Engram 仅 `168.61 GiB`，40 层 MoE 全进双卡显存并留 ~23 GiB 跑 KV；`103.00 GiB` `Q4_0` Engram 自动走 CPU/mmap 懒加载 |
| **2× RTX PRO 6000（超长上下文 / DSpark）** | **`UD-IQ2_XS`**（`217.91 GiB`） | 满层（全部 40 层） | **`48,52`** | 开启 | `Q8_0` | 非 Engram `157.83 GiB`，留出 ~34 GiB 显存给超长 KV、视觉与可选 DSpark 草稿模型 |
| **Apple Silicon Mac Studio（256 GB 统一内存）** | **`UD-IQ2_XS`**（`217.91 GiB`） | 满层（Metal） | 自动 | 开启 | `Q8_0` | 全量 `217.91 GiB` 直接装入 256 GB 统一内存，留出约 38 GB 给系统与上下文 |

> **为什么双卡建议把 `Tensor Split` 设为 `48,52`？**
> 第 20 层是第 21–39 层共用的压缩 KV 源层。默认 50/50 切分会把第 20 层留在 GPU0、读取层放到 GPU1，导致每个 token 跨 PCIe 重复拷贝 18 次压缩 KV；设为 **`48,52`** 可将第 20 层与第 21–39 层同置于 GPU1，消除跨卡瓶颈。

---

## 两档量化对比与全张量审计

两档产物均通过 **1,043 / 1,043** 全张量审计（完整清单见 [`allocation_UD-IQ2_S.json`](allocation_UD-IQ2_S.json) 与 [`allocation_UD-IQ2_XS.json`](allocation_UD-IQ2_XS.json)）：

| 版本 | 磁盘总计 | 非 Engram（进显存） | Engram PLE（CPU/mmap） | 平均比特 | 分片数 |
|---|---:|---:|---:|---:|---:|
| **`UD-IQ2_S`** | **`271.61 GiB`** | **`168.61 GiB`** | `103.00 GiB`（`Q4_0`） | `3.12 bpw` | 8（`00001` 仅 5.6 MiB） |
| **`UD-IQ2_XS`** | **`217.91 GiB`** | **`157.83 GiB`** | `60.08 GiB`（`Q2_K`） | `2.50 bpw` | 7（`00001` 仅 5.6 MiB） |
| **`mmproj-BF16.gguf`** | `0.91 GiB` | `0.91 GiB` | — | `BF16` | 1 |
| **`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`** | `8.00 GiB` | `8.00 GiB` | — | `Q8_0` | 1 |

### 三项量化端核心工程修复（产物 100% 兼容原版 LM Studio，无需定制二进制）

1. **零值抖动补丁 `LLAMA_QUANT_DITHER_ZEROS=1`（[`llama-quant-dither-zeros.patch`](llama-quant-dither-zeros.patch)）**：
   官方 1214 路由专家以原生 `MXFP4` 发布，包含约 12% 精确 `0.0f`。主线 `ggml-quants.c` 对无零点码本的 `IQ2_XS` / `IQ2_S` / `IQ3_XXS` 会把所有 `0.0f` 统一映射为正号，造成整行系统性正偏置甚至乱码。该量化端补丁仅在量化前给精确零值施加确定性无偏 `±1e-20f` 破平局，生成的文件与原版 LM Studio / `llama.cpp` 100% 兼容。
2. **Smart-YAQA 40 层实测敏感度分层（[`make_tensor_types.py`](make_tensor_types.py)）**：
   直接沿用我们在 1214 上实测的 320 × 4,096 多域（`Neutral / Code / Agentic`）SwiGLU 输出 MSE 敏感度分级：
   - **Tier 0（12 层头尾锚点与敏感尖峰：`L00–03, L11–13, L32, L36–39`）**：`UD-IQ2_S` 给 `IQ3_XXS`/`IQ2_S`，`UD-IQ2_XS` 给 `Q2_K`/`IQ2_XS`。
   - **Tier 1（7 层高敏前中层：`L04–07, L09, L17, L19`）**：`UD-IQ2_S` 给 `Q2_K`/`IQ2_S`，`UD-IQ2_XS` 给 `IQ2_S`/`IQ2_XS`。
   - **Tier 2（其余 21 层耐量化层）**：`UD-IQ2_S` 给 `IQ2_S`/`IQ2_XS`，`UD-IQ2_XS` 给 `IQ2_XS`。
3. **关键架构控制张量 100% 保护**：
   主线 `llama-quant.cpp`（`e13eac1`）尚未将 `deepseek41` 的小尺寸控制张量加入免量化白名单，默认量化会误把 mHC、Lightning Indexer 和压缩投影压成 2-bit。本配方显式锁死：
   - **`F32`（`0.44 GiB`）**：`hc_attn_fn` / `hc_ffn_fn`（Hyper-Connections 动态路由）、`ffn_gate_inp`（MoE 门控）、`engram_gate`、所有 norm/bias/sink。
   - **`F16`（`0.12 GiB`）**：`indexer.attn_q_b/k/proj`（稀疏检索索引器）、`attn_compressor_kv/gate`（Metal/CUDA/Vulkan/CPU 全后端通用）。
   - **`Q8_0`（`8.03 GiB`）**：`token_embd`、`output`、全部稠密注意力（`attn_q_a/b`、`attn_kv`、`attn_output_a/b`）、`engram_kv` 及全部共享专家 `ffn_*_shexp`。

---

## 命令行替代方式（`llama-server`）

```bash
# 双 RTX PRO 6000：UD-IQ2_S + 视觉多模态
llama-server \
  -m UD-IQ2_S/DeepSeek-V4.1-Flash-1214-UD-IQ2_S-00001-of-00008.gguf \
  --mmproj mmproj-BF16.gguf \
  -ngl 999 -ts 48,52 -fa on \
  -ctk q8_0 -ctv q8_0 \
  -c 65536 --jinja \
  --host 127.0.0.1 --port 8080

# 可选：UD-IQ2_XS + 视觉 + DSpark 投机采样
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

## 从零复现（纯 CPU 即可完成）

需约 1.2 TB 临时磁盘空间（存放 `base-bf16.gguf` 与单档输出峰值）与 ≥64 GB 内存：

```bash
WORK_DIR=/fast/disk/dsv41-1214-gguf THREADS=32 bash 1214/gguf/build_1214_gguf.sh
```

全部 17 个已发布 GGUF 文件的 SHA-256 校验值见 [`SHA256SUMS`](SHA256SUMS)。
