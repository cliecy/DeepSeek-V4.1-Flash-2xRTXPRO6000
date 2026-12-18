#!/usr/bin/env python3
"""Generate Smart-YAQA sensitivity-guided llama-quantize --tensor-type-file recipes for DeepSeek-V4.1-Flash-1214.

Layer tiers are derived from 320x4096 multi-domain (Neutral / Code / Agentic) Smart-YAQA SwiGLU
output-MSE sensitivity measurements on deepseek-ai/DeepSeek-V4.1-Flash-1214:
  - Tier 0 (Anchors + Top Spikes, 12 layers): L00-03, L11-13, L32, L36-39
  - Tier 1 (High-Sensitivity Early/Mid, 7 layers): L04-07, L09, L17, L19
  - Tier 2 (Resilient Layers, 21 layers): L08, L10, L14-16, L18, L20-31, L33-35

Every non-expert architectural tensor is explicitly locked at F32 / F16 / Q8_0 so mainline
llama-quantize cannot silently drop Hyper-Connections (hc_*_fn), Lightning Indexer (indexer.*),
or KV-compressor weights into 2-bit quantization.
"""
import argparse
from pathlib import Path

TIER0 = {0, 1, 2, 3, 11, 12, 13, 32, 36, 37, 38, 39}
TIER1 = {4, 5, 6, 7, 9, 17, 19}
TIER2 = set(range(40)) - TIER0 - TIER1

NON_ROUTED_PROTECTED = [
    # Dense embeddings, attention, shared experts, Engram KV projections -> Q8_0 (8.03 GiB)
    r"^token_embd\.weight$=q8_0",
    r"^output\.weight$=q8_0",
    r"^blk\.\d+\.attn_q_a\.weight$=q8_0",
    r"^blk\.\d+\.attn_q_b\.weight$=q8_0",
    r"^blk\.\d+\.attn_kv\.weight$=q8_0",
    r"^blk\.\d+\.attn_output_a\.weight$=q8_0",
    r"^blk\.\d+\.attn_output_b\.weight$=q8_0",
    r"^blk\.\d+\.engram_kv\.weight$=q8_0",
    r"^blk\.\d+\.ffn_gate_shexp\.weight$=q8_0",
    r"^blk\.\d+\.ffn_up_shexp\.weight$=q8_0",
    r"^blk\.\d+\.ffn_down_shexp\.weight$=q8_0",
    # Hyper-Connections (mHC) dynamic routing matrices (~150 MiB total) -> native F32
    r"^blk\.\d+\.hc_attn_fn\.weight$=f32",
    r"^blk\.\d+\.hc_ffn_fn\.weight$=f32",
    # Lightning Indexer & KV-compressor control projections (~115 MiB total) -> F16 (Metal/CUDA/Vulkan/CPU universal)
    r"^blk\.\d+\.indexer\.attn_q_b\.weight$=f16",
    r"^blk\.\d+\.indexer\.attn_k\.weight$=f16",
    r"^blk\.\d+\.indexer\.proj\.weight$=f16",
    r"^blk\.\d+\.attn_compressor_kv\.weight$=f16",
    r"^blk\.\d+\.attn_compressor_gate\.weight$=f16",
]


def build_profile(name: str) -> list[str]:
    lines = list(NON_ROUTED_PROTECTED)
    if name == "UD-IQ2_S":
        # 168.61 GiB non-Engram (fits 2x RTX PRO 6000 192 GiB VRAM w/ ~23 GiB headroom) + 103.00 GiB Q4_0 Engram = 271.61 GiB
        lines.append(r"^per_layer_token_embd\.weight$=q4_0")
        for layer in range(40):
            if layer in TIER0:
                down_q, gu_q = "iq3_xxs", "iq2_s"
            elif layer in TIER1:
                down_q, gu_q = "q2_k", "iq2_s"
            else:
                down_q, gu_q = "iq2_s", "iq2_xs"
            lines.append(rf"^blk\.{layer}\.ffn_down_exps\.weight$={down_q}")
            lines.append(rf"^blk\.{layer}\.ffn_gate_exps\.weight$={gu_q}")
            lines.append(rf"^blk\.{layer}\.ffn_up_exps\.weight$={gu_q}")
    elif name == "UD-IQ2_XS":
        # 157.83 GiB non-Engram (leaves ~34 GiB VRAM on 2x RTX PRO 6000) + 60.08 GiB Q2_K Engram = 217.91 GiB (fits 256 GB Mac Studio)
        lines.append(r"^per_layer_token_embd\.weight$=q2_k")
        for layer in range(40):
            if layer in TIER0:
                down_q, gu_q = "q2_k", "iq2_xs"
            elif layer in TIER1:
                down_q, gu_q = "iq2_s", "iq2_xs"
            else:
                down_q, gu_q = "iq2_xs", "iq2_xs"
            lines.append(rf"^blk\.{layer}\.ffn_down_exps\.weight$={down_q}")
            lines.append(rf"^blk\.{layer}\.ffn_gate_exps\.weight$={gu_q}")
            lines.append(rf"^blk\.{layer}\.ffn_up_exps\.weight$={gu_q}")
    else:
        raise ValueError(f"Unknown profile: {name}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("./recipes"), help="Output directory for tensor_types_*.txt")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for prof in ("UD-IQ2_S", "UD-IQ2_XS"):
        out_path = args.out_dir / f"tensor_types_{prof}.txt"
        rules = build_profile(prof)
        out_path.write_text("\n".join(rules) + "\n")
        print(f"Wrote {out_path} ({len(rules)} rules)")


if __name__ == "__main__":
    main()
