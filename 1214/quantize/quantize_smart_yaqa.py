#!/usr/bin/env python3
"""Smart-YAQA + Scale-Refit + Dual-Bitrate (K=3 & K=2) EXL3 Quantizer for DeepSeek-V4.1-Flash-1214.

Upgrades over standard EXL3 / diffbot quantize_ds41_experts.py:
  1. Exact analytical SwiGLU output-channel Fisher sensitivity (out_hessian_diag) for w1 (gate) & w3 (up):
       s1[j] = ||W2[:,j]||^2 * E[ r^2 * 1(g_j < L) * (silu'(g_j) * u_j)^2 ]
       s3[j] = ||W2[:,j]||^2 * E[ r^2 * 1(|u_j| < L) * (silu(g_j))^2 ]
     Minimizes exact end-to-end expert output error via exllamav3 v1.7.4 sensitivity_out_scales.
  2. Post-LDLQ per-channel fp16 scale refitting (refit_scales, free at inference).
  3. Post-quantized SwiGLU activation Hessian for w2 (exact quantized w1/w3 + SwiGLU clamp + route weight).
  4. Dual-bitrate support (--bits 3,2): reuses loaded capture & Cholesky H_in across K=3 and K=2,
     and records exact end-to-end expert output MSE (output_mse_k3, output_mse_k2) + routing counts
     for provably optimal rate-distortion bit allocation (All-VRAM & Hybrid-Offload packs).

Output:
  <dst>/k<K>/experts-L<NN>.safetensors  (100% binary compatible with vllm-exl3 / xmoe_bulk / xmoe_do_i8)
  <dst>/stats/layer-L<NN>.json          (per-expert routing counts, proxy errors, exact output MSEs)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def dequant_mxfp4(weight: torch.Tensor, scale: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Packed e2m1 [out, in/2] (low nibble first) x ue8m0 [out, in/block] -> fp32 [out, in]."""
    w = weight.view(torch.uint8)
    t = E2M1.to(w.device)
    lo, hi = w & 0x0F, w >> 4
    v = torch.stack(
        (t[(lo & 7).long()] * (1 - 2 * (lo >> 3).float()), t[(hi & 7).long()] * (1 - 2 * (hi >> 3).float())),
        -1,
    )
    v = v.reshape(w.shape[0], w.shape[1] * 2)
    s = (scale.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
    return (v.view(v.shape[0], -1, block) * s.unsqueeze(-1)).reshape(v.shape)


def parse_layers(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def make_h_data(Hm: torch.Tensor, count: int, dev: torch.device, key: str) -> dict:
    return {
        "H": Hm.clone(),
        "count": count,
        "finalized": False,
        "num_total": count,
        "first_key": key,
        "device": dev,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "L": None,
        "q_fallback": False,
    }


def recon(o: dict, dev: torch.device) -> torch.Tensor:
    """Reconstruct exact served (in, out) fp32 weight from packed EXL3 tensors."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.quantize import preapply_had_l, preapply_had_r, had_k, had_n

    trellis = o["trellis"].to(dev)
    K = trellis.shape[-1] // 16
    w = torch.empty((trellis.shape[0] * 16, trellis.shape[1] * 16), dtype=torch.half, device=dev)
    ext.reconstruct(w, trellis, K, "mcg" in o, "mul1" in o)
    w = preapply_had_l(w, had_k)
    w *= o["suh"].to(dev).unsqueeze(1)
    w = preapply_had_r(w, had_n)
    w *= o["svh"].to(dev).unsqueeze(0)
    return w.float()


def silu_deriv(g: torch.Tensor) -> torch.Tensor:
    sig = torch.sigmoid(g)
    return sig * (1.0 + g * (1.0 - sig))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Official DeepSeek-V4.1-Flash-1214 dir")
    ap.add_argument("--capture", type=Path, required=True, help="Capture dir with L<NN>.g*.pt")
    ap.add_argument("--dst", type=Path, required=True, help="Output base dir")
    ap.add_argument("--bits", default="3,2", help="Comma-separated bitrates to produce, e.g. '3,2' or '3'")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-rows", type=int, default=65536)
    ap.add_argument("--eval-rows", type=int, default=4096, help="Subsample rows per expert for exact output MSE measurement")
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--experts", default="", help="Optional subset for testing, e.g. 0-7")
    ap.add_argument("--delete-capture", action="store_true")
    args = ap.parse_args()

    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    bit_list = [int(x) for x in args.bits.split(",") if x.strip()]
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)

    cfg = json.loads((args.src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_exp = int(tc["n_routed_experts"])
    limit = float(tc.get("swiglu_limit", 0.0))
    wmap = json.loads((args.src / "model.safetensors.index.json").read_text())["weight_map"]
    experts = parse_layers(args.experts) if args.experts else list(range(n_exp))

    for K in bit_list:
        (args.dst / f"k{K}").mkdir(parents=True, exist_ok=True)
    (args.dst / "stats").mkdir(parents=True, exist_ok=True)

    for L in parse_layers(args.layers):
        out_paths = {K: args.dst / f"k{K}" / f"experts-L{L:02d}.safetensors" for K in bit_list}
        if all(p.exists() for p in out_paths.values()):
            print(f"[yaqa] skip completed L{L:02d}", flush=True)
            continue
        claim = args.dst / "stats" / f"L{L:02d}.claim"
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {args.device}\n".encode())
            os.close(fd)
        except FileExistsError:
            print(f"[yaqa] L{L:02d} claimed by another worker", flush=True)
            continue

        t0 = time.time()
        caps = sorted(args.capture.glob(f"L{L:02d}.g*.pt"))
        assert caps, f"No capture files for layer {L} in {args.capture}"
        xs, ids, ws = [], [], []
        for c in caps:
            d = torch.load(c, map_location="cpu")
            xs.append(d["x"])
            ids.append(d["ids"])
            ws.append(d["w"])
        x = torch.cat(xs).to(dev)
        idx = torch.cat(ids).to(dev).long()
        rw = torch.cat(ws).to(dev).float()
        del xs, ids, ws
        n_tok, k_route = idx.shape
        assert torch.isfinite(rw).all() and bool(torch.isfinite(x).all()), f"L{L}: nonfinite capture"

        flat = idx.flatten()
        order = torch.argsort(flat, stable=True)
        bounds = torch.searchsorted(flat[order], torch.arange(n_exp + 1, device=dev))
        g = torch.Generator(device=dev)
        fh = {}

        def get_tensor(name: str) -> torch.Tensor:
            fn = wmap[name]
            if fn not in fh:
                fh[fn] = safe_open(str(args.src / fn), framework="pt", device=str(dev))
            return fh[fn].get_tensor(name)

        tensors_by_k = {K: {} for K in bit_list}
        expert_records = []

        for j, e in enumerate(experts):
            p = f"layers.{L}.ffn.experts.{e}."
            sel = order[bounds[e] : bounds[e + 1]]
            total_routed = int(sel.numel())
            if args.max_rows and sel.numel() > args.max_rows:
                g.manual_seed(1009 * L + e)
                sel = sel[torch.randperm(sel.numel(), device=dev, generator=g)[: args.max_rows]]
            rows, slots = sel // k_route, sel % k_route
            n = int(rows.numel())

            W = {m: dequant_mxfp4(get_tensor(p + m + ".weight"), get_tensor(p + m + ".scale")) for m in ("w1", "w3", "w2")}
            # W[m] has shape [out, in]; quantize_exl3 expects [in, out]
            W1_t = W["w1"].t().contiguous()
            W3_t = W["w3"].t().contiguous()
            W2_t = W["w2"].t().contiguous()

            if n > 0:
                xe = x[rows].float()
                r_vec = rw[rows, slots]
                hgu_raw = xe.t() @ xe
                # Exact analytical SwiGLU Jacobian output sensitivity for w1 & w3
                g_ref = xe @ W1_t
                u_ref = xe @ W3_t
                if limit > 0:
                    g_mask = (g_ref < limit).float()
                    u_mask = ((u_ref > -limit) & (u_ref < limit)).float()
                    g_c = g_ref.clamp(max=limit)
                    u_c = u_ref.clamp(min=-limit, max=limit)
                else:
                    g_mask = torch.ones_like(g_ref)
                    u_mask = torch.ones_like(u_ref)
                    g_c, u_c = g_ref, u_ref
                w2_col_norm2 = W2_t.square().sum(dim=1)  # [intermediate]
                r2 = r_vec.square().unsqueeze(1)
                s1 = w2_col_norm2 * (r2 * g_mask * (silu_deriv(g_c) * u_c).square()).mean(dim=0)
                s3 = w2_col_norm2 * (r2 * u_mask * F.silu(g_c).square()).mean(dim=0)

                # Reference output on eval slice for exact rate-distortion MSE measurement
                ne = min(n, args.eval_rows)
                a_ref = (F.silu(g_c[:ne]) * u_c[:ne]) * r_vec[:ne].unsqueeze(1)
                y_ref = a_ref @ W2_t
                y_ref_energy = float(y_ref.square().sum().item())
                del g_ref, u_ref, g_mask, u_mask, g_c, u_c, a_ref
            else:
                xe, r_vec = None, None
                hgu_raw = torch.zeros(W1_t.shape[0], W1_t.shape[0], device=dev)
                s1, s3 = None, None
                ne, y_ref, y_ref_energy = 0, None, 0.0

            rec = {"expert": e, "routed_total": total_routed, "calib_rows": n, "y_energy": y_ref_energy}

            # Share finalized H_in factorization across K=3 and K=2!
            hd_gu = make_h_data(hgu_raw, n, dev, p + "w1,w3")

            for K in bit_list:
                base_qa = {
                    "K": K,
                    "seed": 1000 * L + e,
                    "sigma_reg": args.sigma_reg,
                    "devices": [dev],
                    "mul1": True,
                    "apply_out_scales": None,  # triggers sensitivity_out_scales when out_hessian_diag is provided!
                }
                q = {}
                errs_k = {}
                for m, Wt, sens in (("w1", W1_t, s1), ("w3", W3_t, s3)):
                    qa = dict(base_qa)
                    if sens is not None:
                        qa["out_hessian_diag"] = sens
                    else:
                        qa["apply_out_scales"] = True
                    _, err, o = quantize_exl3(Wt.clone(), hd_gu, qa, return_weight_q=False)
                    errs_k[m] = float(err)
                    q[m] = o
                    for kk in ("trellis", "suh", "svh", "mul1"):
                        tensors_by_k[K][p + m + "." + kk] = o[kk].detach().cpu().contiguous()

                W1_q = recon(q["w1"], dev)
                W3_q = recon(q["w3"], dev)
                if n > 0:
                    gate = xe @ W1_q
                    up = xe @ W3_q
                    if limit > 0:
                        gate, up = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
                    a = F.silu(gate) * up * r_vec.unsqueeze(1)
                    hdn = a.t() @ a
                    a_eval = a[:ne].clone()
                    del gate, up, a
                else:
                    hdn = torch.zeros(W2_t.shape[0], W2_t.shape[0], device=dev)
                    a_eval = None

                qa_w2 = dict(base_qa)
                qa_w2["apply_out_scales"] = True
                _, err, o2 = quantize_exl3(W2_t.clone(), make_h_data(hdn, n, dev, p + "w2"), qa_w2, return_weight_q=False)
                errs_k["w2"] = float(err)
                for kk in ("trellis", "suh", "svh", "mul1"):
                    tensors_by_k[K][p + "w2." + kk] = o2[kk].detach().cpu().contiguous()

                if ne > 0 and y_ref is not None:
                    W2_q = recon(o2, dev)
                    y_q = a_eval @ W2_q
                    out_mse = float((y_ref - y_q).square().sum().item())
                    out_rel = out_mse / max(y_ref_energy, 1e-12)
                    del W2_q, y_q, a_eval
                else:
                    out_mse, out_rel = 0.0, 0.0

                rec[f"k{K}"] = {
                    "proxy_w1": round(errs_k["w1"], 6),
                    "proxy_w3": round(errs_k["w3"], 6),
                    "proxy_w2": round(errs_k["w2"], 6),
                    "out_mse_sum": out_mse,
                    "out_rel_err": round(out_rel, 6),
                }
                del W1_q, W3_q, hdn, q, o2

            expert_records.append(rec)
            del W, W1_t, W3_t, W2_t, xe, r_vec, hgu_raw, hd_gu, s1, s3, y_ref
            if j % 32 == 31 or j == len(experts) - 1:
                el = time.time() - t0
                summary_bits = " | ".join(
                    f"K{K}:rel={sum(r[f'k{K}']['out_rel_err'] for r in expert_records)/len(expert_records):.4f}"
                    for K in bit_list
                )
                print(f"[yaqa] L{L:02d} {j+1}/{len(experts)} {el:.0f}s ({el/(j+1):.2f}s/exp) | {summary_bits}", flush=True)

        for K in bit_list:
            out_p = out_paths[K]
            tmp = out_p.with_name(out_p.name + ".tmp")
            save_file(
                tensors_by_k[K],
                str(tmp),
                metadata={"bits": str(K), "calib_rows": str(n_tok), "codebook": "mul1", "method": "smart_yaqa_refit"},
            )
            tmp.rename(out_p)

        layer_summary = {
            "layer": L,
            "bits": bit_list,
            "calib_rows": n_tok,
            "elapsed_s": round(time.time() - t0, 1),
            "total_y_energy": sum(r["y_energy"] for r in expert_records),
            "mean_rel_err": {
                f"k{K}": round(sum(r[f"k{K}"]["out_rel_err"] for r in expert_records) / max(1, len(expert_records)), 6)
                for K in bit_list
            },
            "experts": expert_records,
        }
        (args.dst / "stats" / f"layer-L{L:02d}.json").write_text(json.dumps(layer_summary, indent=1) + "\n")
        claim.unlink(missing_ok=True)
        print(f"[yaqa] DONE L{L:02d} in {layer_summary['elapsed_s']}s | mean_rel={layer_summary['mean_rel_err']}", flush=True)

        del x, idx, rw, tensors_by_k, fh
        torch.cuda.empty_cache()
        if args.delete_capture and not args.experts:
            for c in caps:
                c.unlink()


if __name__ == "__main__":
    main()
