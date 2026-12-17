[English](ARCHITECTURE.md) | 简体中文

# 部署架构：1214 Smart-YAQA Balanced-RD、PCIe 卡间通信、显存与主机内存

本文同时说明旗舰方案 **DeepSeek-V4.1-Flash-1214（`balanced11200`，2.729 bpw）** 与原版基线
**DeepSeek-V4.1-Flash-1017（3.0 bpw）** 在 **2× RTX PRO 6000 Blackwell Max-Q**（单卡 96 GB 显存，PCIe PHB
互联，无 NVLink）+ **245 GiB 主机内存**上的内部结构与资源拆解。

---

## 第一部分：DeepSeek-V4.1-Flash-1214（`balanced11200`，2.729 bpw）

![DeepSeek-V4.1-Flash-1214 Smart-YAQA Balanced-RD 双卡部署架构](architecture-1214.zh-CN.svg)

### 模型各模块精度与驻留矩阵

| 模块 | 分片 / 盘面体积 | 精度 | 驻留硬件 | 说明 |
|---|---:|---|---|---|
| 热路由 MoE 专家（**11,200 / 15,360**，72.9%） | Shards 03–42（40 层合计 `180.54 GiB`） | **EXL3 3-bit** | **2× GPU 显存**（~69.6 GiB/卡） | 承载全局 **88.0%** 路由流量，直接走 Blackwell `xmoe_bulk` 算子 |
| 冷路由 MoE 专家（**4,160 / 15,360**，27.1%） | Shards 03–42 | **EXL3 2-bit** | **锁页主机内存**（总计 ~34.5 GiB） | PCIe 异步 H2D 重叠计算 + **512 槽 GPU LRU 缓存**（`EXL3_HOST_CACHE_HOT=0`） |
| MLA 注意力、共享专家、Norm、Embed / LM Head | Shards 01–02, 43（`2.60 GiB`）+ 稠密层 | **原生 BF16 / FP8** | **2× GPU 显存**（含草稿与开销 ~19.7 GiB/卡） | 注意力与残差主干零量化损失 |
| MCG DSpark 投机草稿头（`K=5`） | Shards 44–46（`5.43 GiB`） | **EXL3 3-bit** | **2× GPU 显存** | 独立 `-drafter` 目录避免启动重读 313 GB；c=1 实测 **7.22 tok/步** |
| Engram 记忆查表（1.92 亿行 × 256） | Shards 47–48（`103.29 GiB`） | **INT4**（每 32 维 fp16 scale） | **锁页主机内存**（每 rank 表 `25.75 GiB`） | 按实际大小锁页分配（`PIN_ROUND_MB=1024`） |

### 为什么 Balanced-RD 显著优于纯全局 RD（`hybrid10064`）

每层共有 384 个 MoE 专家。若不做逐层约束，直接按归一化 SwiGLU 输出误差下降（`ΔMSE / E_y`）全局排序，`hybrid10064`
会把 `L00–L19` 塞到接近 384/384，而把深层榨干（`L21` 仅 5 个、`L23` 8 个、`L24` 3 个、`L29` 9 个、`L36–L39` 仅 5–23
个热专家），迫使深层 95%+ 激活走 PCIe 拉取 2-bit 权重。

`balanced11200`（`1214/quantize/assemble_balanced_rd.py`）先施以两道结构约束再做全局分配：
1. **头尾锚点硬保底：** `L00–L03` 与 `L36–L39` 至少保留 **320 / 384** 热 3-bit 专家（VRAM 命中率 91.3%–96.8%，
   `L36–L39` 的 RD 误差收口率达 **100.0%**）。
2. **全层均衡保底：** 其余中间层每层至少保留 **240 / 384** 热 3-bit 专家（最差单层命中率 **76.8%**，全局均值 **88.0%**，
   平均 RD 误差收口 **97.5%**），剩余 960 个名额自动集中到相对敏感度最高层（`L04–L07`、`L09`、`L11–L13` 最高至 `366/384`、
   `L17`、`L19`）。

### PCIe PHB 卡间通信影响分析（TP=2，无 NVLink）

在没有 NVLink 的双卡 RTX PRO 6000 主机上，两张卡通过同 CPU 根复合体下的 **PCIe PHB** 通信，并且与冷专家 H2D 搬运、
Engram 查表**共用同一套 PCIe 总线带宽**。卡间通信主要落在 3 个环节：

1. **MLA `o_proj` 之后 → AllReduce #1（每步 40 次）：** 注意力按 Head 切分到两卡，必须汇总完整隐状态后，MoE Router 才能做出一致的 Top-K 选路。
2. **MoE `w2 / down_proj` + 共享专家之后 → AllReduce #2（每步 40 次，最核心耦合点）：** 每个专家的中间维度按 TP=2 切半。
   AllReduce #2 是强同步栅栏——任一卡在某层触发冷专家 LRU miss 走 PCIe 拉权重时，另一卡即使算完热专家也必须等待；高并发（`c=8/16`）或长文 Prefill 时，冷专家 H2D、Engram 回传与卡间 AllReduce 会在 PCIe 根复合体上竞争带宽。
3. **LM Head（词表并行）与 DSpark K=5 验证：** 每次采样与草稿多步验证产生额外小包通信。

**`balanced11200` + `1214/runtime/serve_opt.sh` 的四重通信减压：**
- **`DS41_CAR=1` + `DS41_CAR_PCIE_IPC=1`：** 自定义 PCIe IPC AllReduce，绕开标准 NCCL 小包调度延迟。
- **`DS41_FP8AR=1`：** AllReduce 负载压成 FP8 传输，**直接把卡间通信字节量砍半**。
- **DSpark K=5（`5–7.2 tok/步`）：** 把 80+ 次小包 AllReduce 往返延迟摊薄到单步 5–7 个 token 上。
- **Balanced-RD 全层 ≥240 保底：** 把 88% 专家计算留在显存内部闭环，彻底消除纯全局 RD 在深层制造的 PCIe 拥堵风暴。

### 1214 实测显存与内存占用（`balanced11200`）

| 资源 | 热启动后空闲 | 满载峰值（16 并发 / 52K 压测） | 硬件总量 / 余量 |
|---|---:|---:|---:|
| **GPU 0 / GPU 1 单卡显存** | **90.8 GiB**（`92,937 MiB`） | **94.95 GiB**（`97,230 MiB`） | `95.6 GiB`（`97,887 MiB`）· 余量 0.65 GiB |
| **主机内存（Host RAM）** | 约 151 GiB | **160.4 GiB** | `245 GiB` · **余量 84.6 GiB** |
| **紧凑 FP8 KV 池** | 总计 `2.81 GiB`（`1.41 GiB/卡`） | `2.81 GiB`（`N197_F=3`） | 约 107 万 token 共享池 |

### 混合比特运行时必选工程护栏

- `EXL3_HOST_CACHE_HOT=0`：**冷专家为 2-bit 时必设。** 防止 512 槽 GPU 缓存把 2-bit 冷专家误送进 3-bit 热平面算子导致静默乱码。
- `EXL3_HOST_THP=0`：**启用 `systemd-oomd` 的主机必设。** 防止大块锁页内存触发 2 MiB 透明大页压缩 PSI 停顿（避免在 ~122 GiB 被 `systemd-oomd` 杀进程）。
- `VLLM_ENGINE_READY_TIMEOUT_S=7200`：HDD 冷读 313 GB 需约 45–72 分钟（热页缓存约 15–25 分钟，NVMe 更快），设 7200 秒确保不触发启动超时。

---

## 第二部分：DeepSeek-V4.1-Flash-1017 基线（EXL3 3 bpw）

![部署结构（1017 基线）：客户端、vLLM 调度器、张量并行的两张 GPU、主机内存、磁盘](architecture.zh-CN.svg)

以下数据来自原版 1017 评测（[results/REPORT.zh.md](../results/REPORT.zh.md)，`scripts/serve-bwrap.sh`）：

- **并发（思考关）：** 单路 89–112 tok/s（1.8K–890K）；2 路总计 117–141 tok/s（每路 59–70）；4 路总计 132–162 tok/s（每路 33–40）；8 路总计约 110 tok/s（每路约 14）。
- **Prefill：** 约 5,000 tok/s（`NCCL_P2P_DISABLE=1`，经主机共享内存 AllReduce）。
- **每卡显存：** 空闲 89.9 GB / 约 1M 上下文峰值 95.4 GB（热 70% 3-bit 专家 ~71 GB + 非路由/草稿/CUDA Graph ~20 GB + 2.1 GiB KV）。
- **主机内存：** 245 GiB 中实测占用 ~180–186 GiB（103 GiB 锁页 int4 Engram + ~56 GiB 冷 30% 3-bit 专家 + ~22 GiB 缓冲，启用 `PIN_ROUND_MB=1024`）。
