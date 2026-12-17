#!/usr/bin/env python3
"""Balanced Per-Expert Rate-Distortion Pack Assembler (Smart-YAQA 3-bit Hot VRAM + 2-bit Cold Host RAM).

Guarantees every layer keeps a high routing/RD 3-bit floor in VRAM (default >=240/384, structural L0..3/L36..39 >=320/384)
and allocates remaining 3-bit budget globally by exact normalized SwiGLU output MSE reduction.
"""
from __future__ import annotations
import argparse, json, os, re, shutil, struct
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

EXP_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
EXL3_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(trellis|suh|svh|mul1|mcg)$")
ANCHOR_LAYERS = {0, 1, 2, 3, 36, 37, 38, 39}

def sf_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

def make_drafter_pack(out_dir: Path, drafter_dir: Path) -> Path:
    d_out = out_dir.with_name(out_dir.name + "-drafter")
    d_out.mkdir(parents=True, exist_ok=True)
    wm, total = {}, 0
    for n in (44, 45, 46):
        fn = f"model-{n:05d}-of-00048.safetensors"
        src, dst = drafter_dir / fn, d_out / fn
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
    return d_out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--quant-dir", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--engram", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-3bit-experts", type=int, default=11200)
    ap.add_argument("--base-floor", type=int, default=240)
    ap.add_argument("--anchor-floor", type=int, default=320)
    args = ap.parse_args()

    put = lambda s, d: os.link(os.path.realpath(s), d)
    cfg = json.loads((args.src / "config.json").read_text())
    n_exp = int(cfg["text_config"]["n_routed_experts"])
    args.out.mkdir(parents=True, exist_ok=True)

    hot: dict[int, set[int]] = {L: set() for L in range(40)}
    rem = []
    for L in range(40):
        st = json.loads((args.quant_dir / "stats" / f"layer-L{L:02d}.json").read_text())
        le = max(st["total_y_energy"], 1e-12)
        layer_items = []
        for r in st["experts"]:
            sc = r["routed_total"] / max(1, r["calib_rows"])
            dm = max(0.0, r["k2"]["out_mse_sum"] - r["k3"]["out_mse_sum"]) * sc
            layer_items.append((dm / le, r["routed_total"], int(r["expert"])))
        layer_items.sort(reverse=True)
        fl = args.anchor_floor if L in ANCHOR_LAYERS else args.base_floor
        for _, _, e in layer_items[:fl]:
            hot[L].add(e)
        for gain, rt, e in layer_items[fl:]:
            rem.append((gain, rt, L, e))
    rem.sort(reverse=True)
    need = args.num_3bit_experts - sum(len(v) for v in hot.values())
    for _, _, L, e in rem[:max(0, need)]:
        hot[L].add(e)

    cold_plan = {}
    layer_bits = {}
    for L in range(40):
        layer_bits[str(L)] = 3
        cids = sorted(set(range(n_exp)) - hot[L])
        if cids:
            cold_plan[f"language_model.model.layers.{L}.ffn.experts"] = cids
    tot_hot = sum(len(v) for v in hot.values())
    print(f"[balanced-rd] {tot_hot}/{40*n_exp} hot @ 3-bit, {40*n_exp - tot_hot} cold @ 2-bit (avg {(2 + tot_hot/(40*n_exp)):.3f} bpw)", flush=True)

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
                    if not EXP_RE.match(k):
                        out[k] = f.get_tensor(k)
            hset = hot[L]
            with safe_open(str(args.quant_dir / "k3" / f"experts-L{L:02d}.safetensors"), framework="pt") as f3, \
                 safe_open(str(args.quant_dir / "k2" / f"experts-L{L:02d}.safetensors"), framework="pt") as f2:
                for k in f3.keys():
                    e = int(EXL3_RE.match(k).group(2))
                    out[k] = f3.get_tensor(k) if e in hset else f2.get_tensor(k)
            tmp = dst.with_name(dst.name + ".tmp")
            save_file(out, str(tmp), metadata={"format": "pt"})
            tmp.rename(dst)
            print(f"[balanced-rd] wrote {fn} (L{L:02d}, 3-bit={len(hset)}, 2-bit={n_exp-len(hset)})", flush=True)
            del out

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
    cfg["quantization_config"] = {
        "quant_method": "exl3",
        "bits": 3,
        "cold_bits": 2,
        "codebook": "mul1",
        "mtp_experts": "exl3",
        "mtp_experts_start_layer": 40,
        "weight_block_size": [32, 32],
        "engram_embed_format": "int4_fp16s32",
        "non_routed_quantization": {
            "quant_method": "deepseek_v4_fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
            "scale_fmt": "ue8m0", "weight_block_size": [32, 32], "expert_dtype": "fp4",
        },
        "layer_bits": {**layer_bits, "40": 3, "41": 3, "42": 3},
        "source": "Smart-YAQA + Scale-Refit Balanced Per-Expert-RD (11200x3b + 4160x2b) from deepseek-ai/DeepSeek-V4.1-Flash-1214",
    }
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (args.out / "plan-rd-cold2.json").write_text(json.dumps(cold_plan, indent=2) + "\n")
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE", "encoding", "inference"):
        s, d = args.src / fn, args.out / fn
        if s.exists() and not d.exists():
            if s.is_dir():
                shutil.copytree(s, d, copy_function=put, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                put(s, d)
    make_drafter_pack(args.out, args.drafter)
    print(f"[balanced-rd] DONE: {args.out} ({total/1e9:.2f} GB, {len(wm)} tensors)", flush=True)

if __name__ == "__main__":
    main()
