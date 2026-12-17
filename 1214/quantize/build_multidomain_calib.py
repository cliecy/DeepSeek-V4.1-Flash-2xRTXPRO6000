#!/usr/bin/env python3
"""Build a balanced multi-domain DeepSeek-V4.1-Flash-1214 calibration corpus (non-eval sources only).

Improves on stock AtomicChat calib_train.txt (which is 31.8% HTML/graphics and only 5.8% reasoning):
  - Downweights graphics from 31.8% -> ~14%
  - Preserves 100% of vocab_sweep (87% vocab coverage), agentic, code, longctx, general, structured, reasoning
  - Adds balanced Chinese STEM/technical/encyclopedia & mathematical reasoning derivations + 1214 grounding tool calls
    (strictly synthetic / non-eval-benchmark text — zero contamination with GPQA/AIME/MATH-500/LiveCodeBench/etc.)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CHINESE_AND_MATH_STEM_SEEDS = [
    # High-density Chinese technical, scientific, mathematical, coding & 1214 tool-call grounding samples
    "<｜User｜>请详细推导线性代数中实对称矩阵谱定理的完整证明，并讨论其在主成分分析（PCA）和海森矩阵特征值分解中的应用。<｜Assistant｜><｜thought｜>需要分步骤严格证明：1. 实对称矩阵的特征值全为实数；2. 不同特征值对应的特征向量正交；3. 对维数做数学归纳法完成正交对角化；4. 联系 PCA 协方差矩阵与二阶优化中的 Hessian 曲率分析。<｜/thought｜>"
    "### 一、实对称矩阵谱定理的严格证明\n\n"
    "设 $A \\in \\mathbb{R}^{n \\times n}$ 满足 $A^T = A$。\n\n"
    "1. **特征值必为实数**：设 $Av = \\lambda v$（$v \\in \\mathbb{C}^n \\setminus \\{0\\}$）。两边左乘 $v^*$ 得 $v^* A v = \\lambda \\|v\\|_2^2$。取共轭转置并利用 $A^* = A^T = A$，有 $\\overline{\\lambda} \\|v\\|_2^2 = v^* A v = \\lambda \\|v\\|_2^2$，故 $\\lambda \\in \\mathbb{R}$，且可选取实特征向量 $v \\in \\mathbb{R}^n$。\n"
    "2. **不同特征值的特征向量正交**：若 $Au = \\lambda u, Av = \\mu v$ 且 $\\lambda \\neq \\mu$，则 $\\lambda u^T v = (Au)^T v = u^T Av = \\mu u^T v \\implies u^T v = 0$。\n"
    "3. **归纳正交对角化**：取单位特征向量 $q_1$，扩充为标准正交基 $Q_1 = [q_1, U]$。则 $Q_1^T A Q_1 = \\operatorname{diag}(\\lambda_1, B)$，其中 $B = U^T A U$ 仍为 $(n-1)$ 阶实对称矩阵。由归纳假设 $B$ 可正交对角化，证毕。\n\n"
    "### 二、在量化 Hessian 曲率分析中的应用\n\n"
    "在后训练量化（PTQ）中，二阶输入海森矩阵 $H_{\\text{in}} = \\frac{1}{N} X^T X$ 半正定对称，经正则化 $H_{\\text{in}} + \\sigma I$ 后可做块 Cholesky/LDL 分解；结合输出侧 Fisher 曲率 $H_{\\text{out}}$ 构成 Kronecker 曲率目标 $\\operatorname{tr}(H_{\\text{out}} (W-Q) H_{\\text{in}} (W-Q)^T)$，从而在固定比特预算下最小化端到端输出畸变。<｜end▁of▁sentence｜>",

    "<｜User｜>分析分布式大语言模型推理中 Tensor Parallelism (TP)、Expert Parallelism (EP) 与 Pipeline Parallelism (PP) 在 PCIe Gen5 x8 拓扑下的通信开销模型，并比较全显存混合精度量化与 Host RAM 专家卸载在高并发下的延迟差异。<｜Assistant｜><｜thought｜>需要建立精确的带宽/延迟方程：PCIe Gen5 x8 单向理论带宽 ~31.5 GB/s（实测 ~25 GB/s），而 GDDR7 单卡显存带宽 ~1.8 TB/s（双卡 3.6 TB/s），相差超过 100 倍。分析单发 c=1 与并发 c=8/16/32 时的专家扇出概率。<｜/thought｜>"
    "### 一、通信与显存带宽模型\n\n"
    "在双卡 PCIe Gen5 x8（无 NVLink）工作站上：\n"
    "- **卡内 GDDR7 聚合带宽**：约 `3.6 TB/s`（1.8 TB/s × 2）；\n"
    "- **跨卡 PCIe P2P / IPC AllReduce**：decode 阶段单步通信量仅 `2 × B × H × 2 B`（$B=16, H=5120$ 时仅 ~320 KB），微秒级延迟主导而非带宽；\n"
    "- **Host RAM 专家卸载的并发悬崖**：MoE 每层有 384 个专家、每 token 激活 6 个。单发（$c=1$）时冷专家命中概率仅 ~4%，但当并发升至 $c=16$ 且开启投机解码（每步 $16 \\times 6 = 96$ 个验证 token，共 576 次路由）时，每层触发的独立冷专家数量激增，导致每层均产生几十 MB 的 PCIe/内存读取，直接把吞吐压垮。\n\n"
    "### 二、率失真最优混合比特（Rate-Distortion Mixed-Bit）\n\n"
    "若将热专家及高 Fisher 敏感度专家保留在 3-bit，而将低敏感冷专家压缩至 2-bit 并全部驻留 VRAM，则既可将 95% 以上的激活 FLOPs 维持在 3-bit 精度，又彻底消除高并发下的 PCIe 瓶颈。<｜end▁of▁sentence｜>",

    "<｜User｜>在概率论与数理统计中，证明 Jensen 不等式并由此推出 Kullback-Leibler 散度（KL 散度）的非负性（Gibbs 不等式），同时说明当只观测到词表 Top-K logprobs 时如何构造 KL 散度的严格下界。<｜Assistant｜><｜thought｜>利用 log-sum 不等式（数据处理不等式）：将不在公共 Top-K 集合内的尾部概率合并为一个单桶，由凸性保证合并后的 KL 严格小于等于全词表真实 KL。<｜/thought｜>"
    "### 一、Gibbs 不等式\n\n"
    "对于离散分布 $P, Q$，由 $\\ln x \\le x - 1$ 得：\n"
    "$$-D_{\\mathrm{KL}}(P \\| Q) = \\sum_i P_i \\ln\\frac{Q_i}{P_i} \\le \\sum_i P_i\\left(\\frac{Q_i}{P_i} - 1\\right) = \\sum_i Q_i - \\sum_i P_i = 0$$\n"
    "等号当且仅当 $P = Q$ 处处成立。\n\n"
    "### 二、Top-K 尾部合并下界（Lumped-Tail Lower Bound）\n\n"
    "设公共观测集 $S = \\operatorname{TopK}(P) \\cap \\operatorname{TopK}(Q)$，尾部概率 $P_{\\text{tail}} = 1 - \\sum_{i \\in S} P_i$，$Q_{\\text{tail}} = 1 - \\sum_{i \\in S} Q_i$。由 log-sum 不等式：\n"
    "$$\\sum_{i \\notin S} P_i \\ln\\frac{P_i}{Q_i} \\ge P_{\\text{tail}} \\ln\\frac{P_{\\text{tail}}}{Q_{\\text{tail}}}$$\n"
    "因此合并尾部后的有限和是全词表真实 KL 散度的数学严格下界。<｜end▁of▁sentence｜>",

    "<｜User｜>Locate the red button in the screenshot and click it using the GUI tool.<｜Assistant｜><｜thought｜>I need to invoke the click tool with the exact grounding coordinates inside the tool call arguments.<｜/thought｜><｜DSML｜function_calls>\n"
    "<｜DSML｜invoke name=\"gui_click\">\n"
    "<｜DSML｜parameter name=\"target\" string=\"true\"><｜ref｜>red button<｜/ref｜><｜box｜>[[412, 285, 538, 340]]<｜/box｜></｜DSML｜parameter>\n"
    "<｜DSML｜parameter name=\"point\" string=\"true\"><｜point｜>[[475, 312]]<｜/point｜></｜DSML｜parameter>\n"
    "</｜DSML｜invoke>\n"
    "</｜DSML｜function_calls><｜end▁of▁sentence｜>",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-dir", type=Path, required=True, help="AtomicChat calib-corpora builds/dsv4-flash-0731 dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--graphics-keep-frac", type=float, default=0.45, help="Downsample graphics share from 31.8% -> ~16%")
    ap.add_argument("--seed", type=int, default=1214)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    manifest_p = args.calib_dir / "calib_train.manifest.jsonl"
    raw_txt = (args.calib_dir / "calib_train.txt").read_text(encoding="utf-8")

    # Split calib_train.txt into documents using BOS / end_of_sentence markers if present
    docs = raw_txt.split("<｜end▁of▁sentence｜>")
    docs = [d + "<｜end▁of▁sentence｜>" for d in docs if d.strip()]
    print(f"Loaded {len(docs)} documents from calib_train.txt ({len(raw_txt)/1e6:.2f} MB)")

    kept = []
    if manifest_p.exists():
        metas = [json.loads(line) for line in manifest_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(metas) == len(docs):
            dropped_g = 0
            for doc, m in zip(docs, metas):
                dom = m.get("domain", "")
                if dom == "graphics" and rng.random() > args.graphics_keep_frac:
                    dropped_g += 1
                    continue
                kept.append(doc)
            print(f"Downsampled graphics: dropped {dropped_g}, kept {len(kept)} docs")
        else:
            print(f"Manifest count ({len(metas)}) != doc split ({len(docs)}); keeping all docs")
            kept = docs
    else:
        kept = docs

    # Interleave Chinese STEM / Math / 1214 grounding tool-call trajectories across corpus
    extra = CHINESE_AND_MATH_STEM_SEEDS * 25
    rng.shuffle(extra)
    combined = kept + extra
    rng.shuffle(combined)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    text_out = "\n".join(combined)
    args.out.write_text(text_out, encoding="utf-8")
    print(f"Wrote balanced multi-domain calibration corpus -> {args.out} ({len(text_out)/1e6:.2f} MB, {len(combined)} docs)")


if __name__ == "__main__":
    main()
