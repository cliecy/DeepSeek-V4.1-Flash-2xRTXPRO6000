#!/usr/bin/env python3
"""Optimal Rate-Distortion Pack Assembler for DeepSeek-V4.1-Flash-1214 (2x RTX PRO 6000).

Reads dual-bitrate Smart-YAQA expert shards (`k3/`, `k2/`) and exact per-expert output MSE stats
(`stats/layer-L*.json`) produced by `quantize_smart_yaqa.py`, and assembles any of 3 pack architectures:

  1. uniform-k3:    All 40 layers @ 3-bit MUL1 + routing-ranked host-expert plan (`--host-experts N`)
  2. per-layer-rd:  Exact rate-distortion optimal per-layer {3, 2}-bit mix (`layer_bits` in config.json)
                    targeting `--num-3bit-layers M` (e.g. M=14..24), zero split-launch overhead!
  3. per-expert-rd: Exact rate-distortion optimal per-expert Hot 3-bit + Cold 2-bit inside ONE unified
                    checkpoint (sets `cold_bits: 2` + outputs `plan.json` of 2-bit cold expert IDs).
                    Runs 100% ALL-VRAM with `EXL3_COLD_ON_GPU=1` or ultra-thin 2-bit host offload!

Also builds `<out>-drafter/` (hardlinks to shards 44..46 + minimal index) so vLLM loads DSpark in seconds
instead of re-reading 300+ GB of backbone shards.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

# Structural layers in DeepSeek-V4.1-Flash that anchor KV compression, Engram, DSpark, or input/output
STRUCTURAL_LAYERS = {0, 1, 2, 3, 8, 14, 20, 36, 37, 38, 39}
EXP_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
EXL3_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(trellis|suh|svh|mul1|mcg)$")


def sf_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def load_stats(stats_dir: Path) -> dict[int, dict]:
    out = {}
    for L in range(40):
        p = stats_dir / f"layer-L{L:02d}.json"
        if p.exists():
            out[L] = json.loads(p.read_text())
    return out


def compute_layer_rd_ranking(stats: dict[int, dict]) -> list[tuple[float, int]]:
    """Rank layers by total marginal output distortion gain: sum_e (out_mse_k2 - out_mse_k3) / layer_energy."""
    scored = []
    for L, st in stats.items():
        tot_e = max(st.get("total_y_energy", 0.0), 1e-12)
        gain = 0.0
        for rec in st["experts"]:
            m2 = rec.get("k2", {}).get("out_mse_sum", 0.0)
            m3 = rec.get("k3", {}).get("out_mse_sum", 0.0)
            # Scale by routed_total / calib_rows if subsampled
            scale = rec["routed_total"] / max(1, rec["calib_rows"])
            gain += max(0.0, m2 - m3) * scale
        rel_gain = gain / tot_e
        # Structural layers get priority boost
        prio = rel_gain + (1e6 if L in STRUCTURAL_LAYERS else 0.0)
        scored.append((prio, rel_gain, L))
    scored.sort(reverse=True)
    return [(rel, L) for _, rel, L in scored]


def compute_expert_rd_plan(stats: dict[int, dict], n_3bit_total: int, protect_structural: bool) -> dict[int, set[int]]:
    """Globally select the exact top `n_3bit_total` experts across all 40 layers maximizing marginal MSE reduction."""
    items = []
    for L, st in stats.items():
        tot_e = max(st.get("total_y_energy", 0.0), 1e-12)
        for rec in st["experts"]:
            e = int(rec["expert"])
            m2 = rec.get("k2", {}).get("out_mse_sum", 0.0)
            m3 = rec.get("k3", {}).get("out_mse_sum", 0.0)
            scale = rec["routed_total"] / max(1, rec["calib_rows"])
            # Normalized marginal output distortion saved by upgrading expert (L, e) from 2-bit -> 3-bit
            gain = max(0.0, m2 - m3) * scale / tot_e
            if protect_structural and L in STRUCTURAL_LAYERS:
                gain += 1e3 + rec["routed_total"] * 1e-6
            items.append((gain, rec["routed_total"], L, e))
    items.sort(reverse=True)
    hot_by_layer: dict[int, set[int]] = {L: set() for L in range(40)}
    for _, _, L, e in items[:n_3bit_total]:
        hot_by_layer[L].add(e)
    return hot_by_layer


def compute_routing_host_plan(stats: dict[int, dict], n_host_total: int) -> dict[str, list[int]]:
    """Select the coldest `n_host_total` experts across all 40 layers by calibration routing frequency."""
    items = []
    for L, st in stats.items():
        for rec in st["experts"]:
            items.append((rec["routed_total"], L, int(rec["expert"])))
    items.sort()
    cold_by_layer: dict[int, list[int]] = {L: [] for L in range(40)}
    for _, L, e in items[:n_host_total]:
        cold_by_layer[L].append(e)
    return {
        f"language_model.model.layers.{L}.ffn.experts": sorted(cold_by_layer[L])
        for L in range(40)
        if cold_by_layer[L]
    }


def make_drafter_pack(out_dir: Path, drafter_dir: Path) -> Path:
    """Create tiny <out>-drafter dir with hardlinks to shards 44-46 so vLLM skips re-reading 300GB."""
    d_out = out_dir.with_name(out_dir.name + "-drafter")
    d_out.mkdir(parents=True, exist_ok=True)
    wm, total = {}, 0
    for n in (44, 45, 46):
        fn = f"model-{n:05d}-of-00048.safetensors"
        src = drafter_dir / fn
        dst = d_out / fn
        if not dst.exists():
            os.link(os.path.realpath(src), dst)
        for k, v in sf_header(dst).items():
            if k != "__metadata__" and k not in wm:
                wm[k] = fn
                total += v["data_offsets"][1] - v["data_offsets"][0]
    (d_out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))}, indent=2) + "\n"
    )
    shutil.copy2(out_dir / "config.json", d_out / "config.json")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (out_dir / fn).exists() and not (d_out / fn).exists():
            os.link(os.path.realpath(out_dir / fn), d_out / fn)
    print(f"[assemble] Drafter pack ready: {d_out} ({total/1e9:.2f} GB)")
    return d_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["uniform-k3", "per-layer-rd", "per-expert-rd"], required=True)
    ap.add_argument("--src", type=Path, required=True, help="Official DeepSeek-V4.1-Flash-1214 dir")
    ap.add_argument("--quant-dir", type=Path, required=True, help="Output base dir of quantize_smart_yaqa.py (has k3/, k2/, stats/)")
    ap.add_argument("--drafter", type=Path, required=True, help="Dir with model-00044..00046")
    ap.add_argument("--engram", type=Path, required=True, help="Dir with model-00047..00048 (int4 or fp8)")
    ap.add_argument("--engram-format", default="int4_fp16s32", choices=["int4_fp16s32", "fp8"])
    ap.add_argument("--mtp-format", default="exl3", choices=["exl3", "source"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-3bit-layers", type=int, default=16, help="For per-layer-rd: number of 3-bit layers (rest 2-bit)")
    ap.add_argument("--num-3bit-experts", type=int, default=4800, help="For per-expert-rd: total 3-bit hot experts (rest 2-bit)")
    ap.add_argument("--host-experts", type=int, default=4400, help="For uniform-k3: cold expert count for generated plan")
    ap.add_argument("--protect-structural", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--copy", action="store_true")
    args = ap.parse_args()

    put = shutil.copy2 if args.copy else (lambda s, d: os.link(os.path.realpath(s), d))
    stats = load_stats(args.quant_dir / "stats")
    cfg = json.loads((args.src / "config.json").read_text())
    n_exp = int(cfg["text_config"]["n_routed_experts"])
    args.out.mkdir(parents=True, exist_ok=True)

    # Determine per-layer / per-expert bit assignment
    layer_bits: dict[str, int] = {}
    hot_experts_by_layer: dict[int, set[int]] = {}
    cold_plan_dict: dict[str, list[int]] = {}

    if args.mode == "uniform-k3":
        for L in range(40):
            layer_bits[str(L)] = 3
            hot_experts_by_layer[L] = set(range(n_exp))
        if stats:
            cold_plan_dict = compute_routing_host_plan(stats, args.host_experts)
    elif args.mode == "per-layer-rd":
        ranked = compute_layer_rd_ranking(stats)
        top_layers = {L for _, L in ranked[: args.num_3bit_layers]}
        for L in range(40):
            k = 3 if L in top_layers else 2
            layer_bits[str(L)] = k
            hot_experts_by_layer[L] = set(range(n_exp)) if k == 3 else set()
        print(f"[assemble] per-layer-rd: {len(top_layers)} layers @ 3-bit: {sorted(top_layers)}")
        print(f"[assemble] per-layer-rd: {40 - len(top_layers)} layers @ 2-bit: {sorted(set(range(40)) - top_layers)}")
    elif args.mode == "per-expert-rd":
        hot_experts_by_layer = compute_expert_rd_plan(stats, args.num_3bit_experts, args.protect_structural)
        for L in range(40):
            layer_bits[str(L)] = 3
            cold_ids = sorted(set(range(n_exp)) - hot_experts_by_layer[L])
            if cold_ids:
                cold_plan_dict[f"language_model.model.layers.{L}.ffn.experts"] = cold_ids
        tot_hot = sum(len(v) for v in hot_experts_by_layer.values())
        avg_bpw = (tot_hot * 3.0 + (40 * n_exp - tot_hot) * 2.0) / (40 * n_exp)
        print(f"[assemble] per-expert-rd: {tot_hot}/{40*n_exp} hot @ 3-bit, {40*n_exp - tot_hot} cold @ 2-bit (avg {avg_bpw:.3f} bpw)")

    # Write shards 1..48
    for n in range(1, 49):
        fn = f"model-{n:05d}-of-00048.safetensors"
        dst = args.out / fn
        if dst.exists():
            continue
        if n in (1, 2, 43):
            put(args.src / fn, dst)
        elif 44 <= n <= 46:
            put(args.drafter / fn, dst)
        elif n >= 47:
            put(args.engram / fn, dst)
        else:
            L = n - 3
            out = {}
            with safe_open(str(args.src / fn), framework="pt") as f:
                for k in f.keys():
                    if EXP_RE.match(k):
                        continue
                    out[k] = f.get_tensor(k)
            hot_set = hot_experts_by_layer[L]
            if len(hot_set) == n_exp:
                with safe_open(str(args.quant_dir / "k3" / f"experts-L{L:02d}.safetensors"), framework="pt") as f:
                    for k in f.keys():
                        out[k] = f.get_tensor(k)
            elif len(hot_set) == 0:
                with safe_open(str(args.quant_dir / "k2" / f"experts-L{L:02d}.safetensors"), framework="pt") as f:
                    for k in f.keys():
                        out[k] = f.get_tensor(k)
            else:
                # Unified mixed-bit shard: hot experts from k3, cold experts from k2
                with safe_open(str(args.quant_dir / "k3" / f"experts-L{L:02d}.safetensors"), framework="pt") as f3, \
                     safe_open(str(args.quant_dir / "k2" / f"experts-L{L:02d}.safetensors"), framework="pt") as f2:
                    for k in f3.keys():
                        m = EXL3_RE.match(k)
                        e = int(m.group(2))
                        out[k] = f3.get_tensor(k) if e in hot_set else f2.get_tensor(k)
            tmp = dst.with_name(dst.name + ".tmp")
            save_file(out, str(tmp), metadata={"format": "pt"})
            tmp.rename(dst)
            print(f"[assemble] wrote {fn} (L{L:02d}, 3-bit={len(hot_set)}, 2-bit={n_exp-len(hot_set)})", flush=True)
            del out

    # Build model.safetensors.index.json
    wm, total = {}, 0
    for n in range(1, 49):
        fn = f"model-{n:05d}-of-00048.safetensors"
        for k, v in sf_header(args.out / fn).items():
            if k != "__metadata__" and k not in wm:
                wm[k] = fn
                total += v["data_offsets"][1] - v["data_offsets"][0]
    (args.out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(wm.items()))}, indent=2) + "\n"
    )

    # Build config.json
    qcfg = {
        "quant_method": "exl3",
        "bits": 3,
        "codebook": "mul1",
        "mtp_experts": args.mtp_format,
        "mtp_experts_start_layer": 40,
        "weight_block_size": [32, 32],
        "non_routed_quantization": {
            "quant_method": "deepseek_v4_fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "scale_fmt": "ue8m0",
            "weight_block_size": [32, 32],
            "expert_dtype": "fp4",
        },
        "layer_bits": {**layer_bits, **({"40": 3, "41": 3, "42": 3} if args.mtp_format == "exl3" else {})},
        "source": f"Smart-YAQA + Scale-Refit EXL3 ({args.mode}) from deepseek-ai/DeepSeek-V4.1-Flash-1214",
    }
    if args.engram_format == "int4_fp16s32":
        qcfg["engram_embed_format"] = "int4_fp16s32"
    if args.mode == "per-expert-rd":
        qcfg["cold_bits"] = 2
    cfg["quantization_config"] = qcfg
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # Save generated plan json inside pack
    if cold_plan_dict:
        plan_name = "plan-rd-cold2.json" if args.mode == "per-expert-rd" else f"plan-k3-host{args.host_experts}.json"
        (args.out / plan_name).write_text(json.dumps(cold_plan_dict, indent=2) + "\n")
        print(f"[assemble] wrote {args.out / plan_name}")

    # Copy/link sidecars
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE", "encoding", "inference"):
        s, d = args.src / fn, args.out / fn
        if s.exists() and not d.exists():
            if s.is_dir():
                shutil.copytree(s, d, copy_function=put, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                put(s, d)

    make_drafter_pack(args.out, args.drafter)
    print(f"[assemble] DONE: {args.out} ({total / 1e9:.2f} GB indexed, {len(wm)} tensors)")


if __name__ == "__main__":
    main()
