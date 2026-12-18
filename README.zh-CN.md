[English](README.md) | 简体中文

# 在 2× RTX PRO 6000 上运行 DeepSeek-V4.1-Flash（1214 & 1017 · 1M 上下文 · 单流最高 143 tok/s · 无 Docker / 无 Root）

本仓库整合了在 **2× RTX PRO 6000 Blackwell Max-Q**（单卡 96 GB 显存，PCIe PHB 互联，无 NVLink）+ 245 GiB 主机内存上运行
**[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** 与
**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** 的完整端到端方案：
包括 **Smart-YAQA Balanced-RD 双比特量化**、无 root 运行时（`crane` + `bubblewrap` + `vLLM`/`EXL3`）、
`llama.cpp` GGUF 补丁、完整 1M 上下文实测，以及 Hugging Face 全系列权重索引。

## 一览对比：1214（主推）vs 1017

| 路线 | 量化与驻留方案 | 单路 Decode | 并发总 Decode | Prefill | 质量 / 精度 | 显存 / 主机内存 |
|---|---|---:|---:|---:|---|---:|
| **1214 Smart-YAQA Balanced-RD** *（旗舰主推）* | **2.729 bpw**（11,200 热 3-bit 显存 + 4,160 冷 2-bit 内存 + Int4 Engram + 3-bit DSpark） | **143.4 tok/s**（短文）· 80–91 tok/s（13K–46K） | **194.8**（4路）· **233.4**（8路）· **280.3 tok/s**（16路） | **10.8–11.0K tok/s** | 对比官方 FP8 KL：**Agentic 0.00882**（ΔPPL +0.11%，Top-1 98.2%），Code 0.03844，Neutral 0.05820 | 90.8 空闲 / 94.95 峰值 GiB · **160.4 GiB** 内存 |
| **1214 GGUF（`LM Studio` / 主线 `llama.cpp`）** *（零门槛一键部署）* | **`UD-IQ2_S`**（271.6 GiB · 非 Engram 168.6 GiB + Q4_0 Engram）与 **`UD-IQ2_XS`**（217.9 GiB · 非 Engram 157.8 GiB + Q2_K Engram）+ `mmproj` + `dspark` | 原版主线 `llama.cpp`（`e13eac1`）· **无需魔改二进制** | — | — | Smart-YAQA 40 层分级 + `LLAMA_QUANT_DITHER_ZEROS=1` + 控制张量全保护；见 [1214/gguf/README.zh-CN.md](1214/gguf/README.zh-CN.md) | 双 96 GB 显存（`-ts 48,52`）或 **256 GB Mac Studio** |
| **1017 EXL3 3bpw** *（经典版）* | **3.000 bpw**（70% 显存 / 30% 内存，未校准 PixelML + Int4 Engram + MXFP4 DSpark） | **89–112 tok/s**（2K–890K） | 117–141（2路）· 132–162 tok/s（4路） | 约 5,000 tok/s | 1.0M 大海捞针 15/15；GSM8K 99%、MATH-500 88%（思考开 96%）、HumanEval 98%、MMLU-Pro 75%、C-Eval 93%、工具调用 10/10 | 89.9 空闲 / 95.4 峰值 GiB · 约 186 GiB 内存 |
| **1017 GGUF（`llama.cpp`）** | IQ2_XS / IQ1_S（含多组 REAP / count 裁剪实验） | 约 45 tok/s（16K，Q2_K + 7 个补丁） | — | — | 见 [docs/LLAMACPP-FIXES.zh-CN.md](docs/LLAMACPP-FIXES.zh-CN.md) | 适配双 96 GB + 主机内存 |

完整数据与文档：
- **1214 评测报告（vLLM EXL3 旗舰）**：[1214/results/REPORT.zh-CN.md](1214/results/REPORT.zh-CN.md)（[English](1214/results/README.md)）
- **1214 LM Studio 一键部署指南（主线 GGUF）**：[1214/gguf/README.zh-CN.md](1214/gguf/README.zh-CN.md)（[English](1214/gguf/README.md)）
- **1017 评测报告**：[results/REPORT.zh.md](results/REPORT.zh.md)（[English](results/README.md)）
- **部署结构、显存内存拆解与卡间通信分析**：[docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)（[English](docs/ARCHITECTURE.md)）

---

## 快速开始：直接从 Hugging Face 一键运行

两版 EXL3 仓均内置了预编译的 `sm_120` 运行时 overlay（仅包含在官方 vLLM 镜像之上新增/修改的约 50 MB 文件，`run.sh` 通过 `crane` 按 digest 自行拉取官方镜像，不二次分发 NVIDIA 库）和一键启动脚本。**无需 Docker、无需 root、无需现场编译。**

### DeepSeek-V4.1-Flash-1214（Smart-YAQA Balanced-RD 2.729 bpw — 推荐）

```bash
hf download cliecy/DeepSeek-V4.1-Flash-1214-EXL3-2.73bpw-2xRTXPRO6000 --local-dir dsv41-1214
bash dsv41-1214/run.sh        # 自动检查环境、一次性解包运行时并启动 http://127.0.0.1:8000/v1
```

### DeepSeek-V4.1-Flash-1214 — LM Studio 三步一键部署（GGUF，无需魔改二进制）

1. 将 LM Studio 内置的 `llama.cpp` 运行时升级至最新版（*Discover → Runtimes → `llama.cpp`*）。
2. 在 LM Studio 中直接搜索 **`cliecy/DeepSeek-V4.1-Flash-1214-GGUF`** 并二选一：
   - **`UD-IQ2_S`**（总 `271.61 GiB` · 非 Engram `168.61 GiB`）：双 RTX PRO 6000 画质优先（建议设置 `Tensor Split = 48,52`）。
   - **`UD-IQ2_XS`**（总 `217.91 GiB` · 非 Engram `157.83 GiB`）：直接适配 **256 GB Mac Studio**，或在双 RTX PRO 6000 留出 ~34 GiB 显存跑超长上下文。
3. 直接点击加载：主线 `llama.cpp` 自动将 Engram（`per_layer_token_embd`）懒加载在 CPU/mmap 内存，并自动识别 `mmproj-BF16.gguf` 开启识图。详见 [1214/gguf/README.zh-CN.md](1214/gguf/README.zh-CN.md)。

### DeepSeek-V4.1-Flash-1017（EXL3 3 bpw）

```bash
hf download cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000 --local-dir dsv41-1017
bash dsv41-1017/run.sh        # 自动检查环境、首次约 4 分钟解包（NVMe）并启动 http://127.0.0.1:8000/v1
```

---

## Hugging Face 全系列权重总览（`cliecy/*`）

以下为 [`cliecy`](https://huggingface.co/cliecy) 名下发布的全部 DeepSeek-V4.1-Flash 量化与裁剪权重：

| 仓库 | 基座 | 格式 / 推理栈 | 磁盘体积 | 特点与适用场景 |
|---|---|---|---:|---|
| **[DeepSeek-V4.1-Flash-1214-EXL3-2.73bpw-2xRTXPRO6000](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1214-EXL3-2.73bpw-2xRTXPRO6000)** | 1214 | EXL3 Balanced-RD（3b热/2b冷）· vLLM | **292 GiB** | **旗舰主推。** 多域校准 Smart-YAQA，143/280 tok/s，1M 上下文，Agentic KL 0.00882，含一键 `run.sh` |
| **[DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1214-GGUF)** | 1214 | GGUF `UD-IQ2_S` + `UD-IQ2_XS` · **LM Studio** / `llama.cpp` | **272 / 218 GiB** | **LM Studio 一键版。** 原版主线 `llama.cpp`（PLE 懒加载 Engram），配 `mmproj-BF16` + `dspark-Q8_0`，Smart-YAQA 分层 + 零值抖动修复 |
| **[DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-EXL3-3bpw-2xRTXPRO6000)** | 1017 | EXL3 3 bpw · vLLM | 311 GiB | 1017 一键包 + sm_120 overlay + `run.sh`；89–112 tok/s，1M 大海捞针 15/15 |
| **[DeepSeek-V4.1-Flash-1017-UD-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-UD-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · `llama.cpp` | 263 GiB | 完整 384 专家动态 imatrix GGUF（不裁剪专家） |
| **[DeepSeek-V4.1-Flash-1017-V2-reap288-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V2-reap288-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · REAP-288 | 224 GiB | REAP 裁剪 25% 专家（每层保留 288/384） |
| **[DeepSeek-V4.1-Flash-1017-V1b-count288-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V1b-count288-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Count-288 | 224 GiB | 按路由频次保留 288/384（新版 imatrix） |
| **[DeepSeek-V4.1-Flash-1017-V1-count288-oldimatrix-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V1-count288-oldimatrix-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Count-288 | 224 GiB | 旧版 imatrix 消融基线 |
| **[DeepSeek-V4.1-Flash-1017-V3-IQ1S-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V3-IQ1S-GGUF)** | 1017 | GGUF IQ1_S · 384 专家 | 208 GiB | 极小体积全专家 IQ1_S |
| **[DeepSeek-V4.1-Flash-1017-V3-320-IQ1S-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V3-320-IQ1S-GGUF)** | 1017 | GGUF IQ1_S · 320 专家 | 192 GiB | 精简 320 专家 IQ1_S |
| **[DeepSeek-V4.1-Flash-1017-V3-304-IQ1S-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V3-304-IQ1S-GGUF)** | 1017 | GGUF IQ1_S · 304 专家 | 188 GiB | 精简 304 专家 IQ1_S |
| **[DeepSeek-V4.1-Flash-1017-V6-codezh-reap192-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6-codezh-reap192-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · REAP-192（代码+中文） | 186 GiB | 面向代码与中文场景裁剪 50% 专家（192/384） |
| **[DeepSeek-V4.1-Flash-1017-V6e-codezh-reap176gen16-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6e-codezh-reap176gen16-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · REAP-176+Gen16 | 186 GiB | 192/384 混合保留（176 代码中文 + 16 通用保护） |
| **[DeepSeek-V4.1-Flash-1017-V6d-codezh-mixed192-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6d-codezh-mixed192-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Mixed-192 | 186 GiB | 192/384 混合 REAP + 频次打分 |
| **[DeepSeek-V4.1-Flash-1017-V6c-codezh-count192-IQ2XS-GGUF](https://huggingface.co/cliecy/DeepSeek-V4.1-Flash-1017-V6c-codezh-count192-IQ2XS-GGUF)** | 1017 | GGUF IQ2_XS · Count-192 | 186 GiB | 192/384 纯频次基线 |

---

## 核心架构：1214 Smart-YAQA Balanced-RD（`2.729 bpw`）

![DeepSeek-V4.1-Flash-1214 Smart-YAQA Balanced-RD 双卡部署架构](docs/architecture-1214.zh-CN.svg)

相比 1017，**1214 Smart-YAQA Balanced-RD** 的四大关键进化：

1. **多域激活校准 + 全专家双比特 EXL3 量化（`1214/quantize/`）：**
   - 不再使用未校准的统一 3-bit，而是从官方 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 采集 320 × 4,096（131 万 token）
     跨 `Neutral / Code / Agentic` 三域真实 MoE 激活，对全部 15,360 个专家（40 层 × 384 专家）同时跑 **K=3 与 K=2**
     量化（`quantize_smart_yaqa.py`），逐专家记录真实 SwiGLU 输出误差下降 `ΔMSE`。
2. **Balanced Per-Expert RD 专家分配器（`assemble_balanced_rd.py`）：**
   - 实测发现无约束纯全局 RD（`hybrid10064`）会把 `L00–L19` 塞满 384/384，导致深层严重“饥荒”（`L21` 仅剩 5 个、
     `L24` 仅 3 个、`L36–L39` 仅 5–23 个热专家），95%+ 深层请求被迫走 PCIe 读 2-bit 冷专家。
   - `balanced11200` 对头尾锚点层（`L00–L03` 与 `L36–L39`）设 **≥320/384** 硬保底，对其余层设 **≥240/384** 均衡保底，
     再把剩余名额按归一化 `ΔMSE / total_y_energy` 分配至总计 **11,200 个热 3-bit 专家常驻显存**（`~69.6 GiB/卡`）；
     其余 **4,160 个长尾冷专家压成 EXL3 2-bit 放锁页主机内存**（仅 `~34.5 GiB`，比 3-bit 冷专家省 48%），配合
     **512 槽 GPU LRU 缓存**。
   - 效果：全局 **88.0%** 路由流量直接命中显存 3-bit（最差单层 **76.8%**），平均 RD 误差收口 **97.5%**（`L36–L39`
     达 **100.0%**），全三域 KL 比纯全局 RD 再降 **22–26%**，比全显存 2-bit 降 **43–51%**。
3. **解耦 Blackwell 纯 GPU 加速路径（`1214/runtime/serve_opt.sh`，`GPU_SPEEDUPS=3`）：**
   - 基于 `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000` 配方，把 `xmoe_bulk`、`sparse_mla_epilogue`、
     `mxfp8_pingpong`、`DSpark N219`、紧凑 2.81 GiB 1M FP8 KV 池（`N197_F=3`）以及自定义 PCIe IPC FP8 AllReduce
     （`DS41_CAR_PCIE_IPC=1` + `DS41_FP8AR=1`）从 `CPU_EXPERTS=1` 中彻底解耦，让常规工作站 CPU 也能吃满提速
     （单路 **143.4 tok/s**，16 并发 **280.3 tok/s**，Prefill **11.0K tok/s**）。
4. **两条必选的混合比特生产工程护栏：**
   - **`EXL3_HOST_CACHE_HOT=0`（冷专家为 2-bit 时必开）：** 默认值 `1` 会把缓存在 GPU 的 2-bit 冷专家送进 3-bit 热平面算子，导致静默错算。
   - **`EXL3_HOST_THP=0`（启用 `systemd-oomd` 的主机必开）：** 大块锁页内存触发 2 MiB 透明大页压缩会产生高 PSI 停顿，曾导致 `systemd-oomd` 在约 122 GiB 误杀进程；关闭 THP 后 160.4 GiB 满载稳定运行。

关于显存/内存详表、PCIe PHB 卡间通信（80 次 AllReduce 与冷专家 H2D 带宽耦合）以及 1214 vs 1017 调优细节，详见
[docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)。

---

## 从零复现 1214 流水线

### 环境要求
- 2 张 96 GB `sm_120` GPU（RTX PRO 6000 Blackwell），CUDA 13 驱动（实测 595.x / CUDA 13.2）。
- **主机内存：** 约 245 GiB（1214 `balanced11200` 满载峰值 **160.4 GiB**，余量约 85 GiB）。
- **磁盘：** 最终模型包约 314 GB + 无 root 运行时约 30 GB（若自行重跑量化还需额外空间存放官方 FP8 权重与临时激活）。
- Linux，支持非特权 user namespace 的 `bwrap`（≥ 0.8），以及 `curl`、`git`、`python3`、`zstd`、`hf` CLI。

### 1. 构建无 root 运行时（`1214/runtime/build_runtime.sh`）

```bash
export PROJ_ROOT=/fast/disk/dsv41-1214
hf download diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 \
  --revision f39eeeba84861e62350d19ed7f9152e7db93fd4a --include "recipe/*" \
  --local-dir "$PROJ_ROOT/upstream-diffbot-1214"
bash 1214/runtime/build_runtime.sh
```

### 2. 量化与组装 `balanced11200`（`1214/quantize/`）

```bash
# (a) 构建多域校准语料（Neutral / Code / Agentic）
python3 1214/quantize/build_multidomain_calib.py --out "$PROJ_ROOT/calib/calib_1214_multidomain.txt"

# (b) 从官方 1214 采样激活后，在多卡上对 L00..L39 运行双比特 Smart-YAQA (K=3,2)
1214/runtime/ctr.sh -b "$PROJ_ROOT:$PROJ_ROOT" -- \
  python3 "$PROJ_ROOT/quantize/quantize_smart_yaqa.py" --bits 3,2 ...

# (c) 按锚点 ≥320 / 全局保底 ≥240 组装 balanced11200 及 -drafter 包
python3 1214/quantize/assemble_balanced_rd.py \
  --src "$PROJ_ROOT/models/official-1214" \
  --quant-dir "$PROJ_ROOT/models/yaqa_dual" \
  --drafter "$PROJ_ROOT/models/drafter-q3" \
  --engram "$PROJ_ROOT/models/engram-int4" \
  --out "$PROJ_ROOT/models/dsv41-1214-yaqa-rd-balanced11200" \
  --num-3bit-experts 11200 --base-floor 240 --anchor-floor 320
```

### 3. 启动服务（`1214/runtime/serve_opt.sh`）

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

> 若挂在 LLMHub 等本地代理后由上游鉴权，传 `API_KEY=""` 即可自动省略 `--api-key`。

### 4. 评测（`1214/bench/`）

- `1214/bench/bench_speed_matrix.py`：单流多长度（`2K–46K`）、短文多并发（`c=1,4,8,16`）与 13K 长上下文并发（`c=1,4`）压测及显存/内存/功耗采样。
- `1214/bench/kl_eval.py`：对比官方 FP8 基准的 top-512 留出集 KL、Top-1/Top-5 一致率与 PPL 评测。

---

## DeepSeek-V4.1-Flash-1017（EXL3 3 bpw 与 `llama.cpp` GGUF）

原有 1017 全部脚本、补丁和评测均完整保留在仓库根目录，保持向后兼容：

- **EXL3 3 bpw 无 root 路线（`scripts/`）：**
  - `scripts/fetch.sh` → `scripts/build-bwrap.sh` → `scripts/download.sh`（`PixelML/DeepSeek-V4.1-Flash-1017-EXL3-3bpw` @ `3d095b72` + 官方 1017 shard 47–48 @ `1bae0e10`）→ `scripts/prepare_pack.sh`（`assemble_pack_1017.py`）→ `scripts/serve-bwrap.sh`。
  - 官方 1017 Engram shard SHA256：
    - `76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5  model-00047-of-00048.safetensors`
    - `9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd  model-00048-of-00048.safetensors`
  - 1017 评测报告与数据：[results/REPORT.zh.md](results/REPORT.zh.md)（`results/eval/run_all.sh`）。
- **`llama.cpp` / GGUF 路线（`patches/llama.cpp/`）：**
  - 基于 [ggml-org/llama.cpp#28696](https://github.com/ggml-org/llama.cpp/pull/28696) 的 7 个补丁（长上下文候选块、融合 lightning indexer、多卡与 `llama-imatrix` 修复），配合 `-ts 48,52` 将 Q2_K GGUF 16K 解码从 23 提升至 45 tok/s。详见 [docs/LLAMACPP-FIXES.zh-CN.md](docs/LLAMACPP-FIXES.zh-CN.md)。

---

## 固定版本

| 组件 | 版本 |
|---|---|
| vLLM 镜像（1214 & 1017 共用） | `vllm/vllm-openai@sha256:8896fd7b29fc4ee7ce839f146cb4757984c476ec79d0234ffa8c995dee6e339a`（nightly-5555a2d8，torch 2.13.0+cu130，FlashInfer 0.7.0.post1，NCCL 2.30.7） |
| diffbot 1214 recipe | `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000@f39eeeba84861e62350d19ed7f9152e7db93fd4a` |
| diffbot 1017 recipe | `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000@6062be5f0f43c50ba562ef4e7087d4fc83eea36c` |
| vllm-exl3 | `vcruz305/vllm-exl3@d3cfd394920360d69f820d2dc96f8292a9e10283` |
| ExLlamaV3 | `turboderp-org/exllamav3@5be886578ec80324c2c715269387be2058724b6e` |
| sfxnz recipe | `sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark@460ac89c7df1eea4db8a731f1feb807f1584f359` |
| 1214 官方权重 | `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522` |
| 主线 `llama.cpp`（1214 GGUF） | `ggml-org/llama.cpp@e13eac1`（+ 仅量化端补丁 `1214/gguf/llama-quant-dither-zeros.patch`） |
| 1214 GGUF `imatrix` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF`（`imatrix_unsloth.gguf_file`，MIT） |
| 1017 权重 | `PixelML/DeepSeek-V4.1-Flash-1017-EXL3-3bpw@3d095b724ed4f3abb519cc1cda64c290a0e0b0c5`、`deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170` |
| crane | go-containerregistry v0.22.1 |

## 仓库目录

| 路径 | 内容 |
|---|---|
| `1214/quantize/` | 多域校准语料构建、Smart-YAQA 双比特量化（`K=3,2`）、Balanced-RD 与全局 RD 组装脚本 |
| `1214/runtime/` | 1214 无 root 运行时构建（`build_runtime.sh`）、`ctr.sh`、`env.sh`、`serve_opt.sh`（`GPU_SPEEDUPS=3`） |
| `1214/bench/` | 吞吐/并发压测脚本（`bench_speed_matrix.py`）与 top-512 留出集 KL 评测（`kl_eval.py`） |
| `1214/results/` | 1214 实测报告（[中文](1214/results/REPORT.zh-CN.md)、[英文](1214/results/README.md)）、`plan-rd-cold2.json` 与全部原始 JSON/遥测 |
| `1214/gguf/` | 1214 LM Studio / 主线 `llama.cpp` GGUF 部署指南（[中文](1214/gguf/README.zh-CN.md)、[英文](1214/gguf/README.md)）、Smart-YAQA 分层配方（`make_tensor_types.py`）、`build_1214_gguf.sh`、`llama-quant-dither-zeros.patch`、`allocation_*.json` 与 `SHA256SUMS` |
| `scripts/` | 1017 无 root 构建、下载、组装、启动与监控脚本（`serve-bwrap.sh`、`assemble_pack_1017.py`、`nccl_test.py`） |
| `patches/` | 1017 相对 diffbot 的参考 diff + GGUF 路线 7 个 `patches/llama.cpp/` 补丁 |
| `results/` | 1017 评测报告（[中文](results/REPORT.zh.md)、[英文](results/README.md)）、评测框架与原始数据 |
| `docs/` | 架构、显存内存与卡间通信分析（[中文](docs/ARCHITECTURE.zh-CN.md)、[英文](docs/ARCHITECTURE.md)）及 SVG 图；`llama.cpp` 修复说明（[中文](docs/LLAMACPP-FIXES.zh-CN.md)、[英文](docs/LLAMACPP-FIXES.md)） |

## 致谢

- **DeepSeek-AI**：DeepSeek-V4.1-Flash-1214 与 DeepSeek-V4.1-Flash-1017（MIT）。
- **diffbot**：2× RTX PRO 6000 部署配方（`sm_120` 修复、`xmoe`/`xmoe_bulk`/`xmoe_do` 内核、主机内存冷专家、int4 Engram、DSpark N219 与紧凑 1M KV）。
- **PixelML** 与 **coolbho3k**：1017 与早期 EXL3 3 bpw 模型包与基础布局。
- **sfxnz**：2× DGX Spark V4.1 EXL3 vLLM 辅助脚本。
- **turboderp**：ExLlamaV3。
- **vcruz305 与 Mia's AI Lab**：vllm-exl3。
- **Unsloth**：提供 MIT 许可的 `DeepSeek-V4.1-Flash-1214` 校准 `imatrix`，供 1214 GGUF 量化复用。
- **vLLM、FlashInfer 与 llama.cpp 团队。**

许可证详见 [NOTICE.md](NOTICE.md)。
