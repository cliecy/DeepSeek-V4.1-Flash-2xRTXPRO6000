#!/usr/bin/env python3
"""Exact top-K lumped-tail KL divergence & Top-1/Top-5 agreement evaluator (AtomicChat protocol).

Subcommands:
  capture: collect top-K prompt logprobs from a running OpenAI-compatible server
  score:   compute KL(ref || cand), Rev-KL, Top-1/Top-5 agreement, and PPL delta
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from transformers import AutoTokenizer


def cmd_capture(args):
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    bos = tok.bos_token_id
    ctx = args.ctx
    body = ctx - 1
    first = ctx // 2
    k = args.topk
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    for cpath in args.corpora:
        name = Path(cpath).stem
        corpus = {"eval_neutral": "neutral", "eval_code_full": "code", "eval_agentic": "agentic"}.get(name, name)
        text = Path(cpath).read_text(encoding="utf-8")
        ids = tok.encode(text, add_special_tokens=False)
        wins = [[bos] + ids[i * body : (i + 1) * body] for i in range(min(args.chunks, len(ids) // body))]
        n = len(wins) * (ctx - first)
        top_ids = np.zeros((n, k), np.int32)
        top_lps = np.full((n, k), -np.inf, np.float32)
        tok_id = np.zeros(n, np.int32)
        tok_lp = np.zeros(n, np.float32)
        row = 0
        t0 = time.time()
        for wi, w in enumerate(wins):
            r = sess.post(
                args.url.rstrip("/") + "/completions",
                headers=headers,
                timeout=1800,
                json={
                    "model": args.model,
                    "prompt": w,
                    "max_tokens": 1,
                    "temperature": 0,
                    "prompt_logprobs": k,
                },
            )
            r.raise_for_status()
            pl = r.json()["choices"][0]["prompt_logprobs"]
            assert len(pl) == len(w), f"prompt_logprobs len {len(pl)} != {len(w)}"
            for pos in range(first, len(w)):
                d = {int(t): v["logprob"] for t, v in pl[pos].items()}
                items = sorted(((lp, t) for t, lp in d.items()), reverse=True)[:k]
                m = len(items)
                top_lps[row, :m] = [x[0] for x in items]
                top_ids[row, :m] = [x[1] for x in items]
                tok_id[row] = w[pos]
                tok_lp[row] = d[w[pos]]
                row += 1
            print(f"[{args.name}] {corpus}: window {wi+1}/{len(wins)} ({time.time()-t0:.1f}s)", flush=True)
        out_path = out_dir / f"lp-{args.name}-{corpus}.npz"
        meta = {
            "name": args.name,
            "corpus": corpus,
            "ctx": ctx,
            "chunks": len(wins),
            "topk": k,
            "scored_positions": n,
        }
        np.savez_compressed(out_path, top_ids=top_ids, top_lps=top_lps, tok_id=tok_id, tok_lp=tok_lp, meta=json.dumps(meta))
        ppl = float(np.exp(-tok_lp.mean()))
        mass = float(np.median(np.exp(top_lps).sum(1)))
        print(f"Saved {out_path} | pos={n} | ppl={ppl:.4f} | top-{k} mass med={mass:.5f}", flush=True)


def compute_kld(ref_npz: Path, cand_npz: Path) -> dict:
    r = np.load(ref_npz)
    c = np.load(cand_npz)
    assert np.array_equal(r["tok_id"], c["tok_id"]), "Token IDs mismatch between ref and cand!"
    r_ids, r_lps = r["top_ids"], r["top_lps"].astype(np.float64)
    c_ids, c_lps = c["top_ids"], c["top_lps"].astype(np.float64)
    n = r_ids.shape[0]
    kls = np.zeros(n, dtype=np.float64)
    rev_kls = np.zeros(n, dtype=np.float64)
    top1 = (r_ids[:, 0] == c_ids[:, 0]).mean()
    top5 = np.mean([r_ids[i, 0] in c_ids[i, :5] for i in range(n)])

    eps = 1e-12
    for i in range(n):
        rp = np.exp(r_lps[i])
        cp = np.exp(c_lps[i])
        # Build common intersection map + lumped tail for guaranteed lower-bound KL
        c_map = dict(zip(c_ids[i].tolist(), cp.tolist()))
        r_map = dict(zip(r_ids[i].tolist(), rp.tolist()))
        common = set(r_map.keys()) & set(c_map.keys())
        p_sum = 0.0
        q_sum = 0.0
        kl = 0.0
        rkl = 0.0
        for tid in common:
            p = r_map[tid]
            q = c_map[tid]
            p_sum += p
            q_sum += q
            if p > 0:
                kl += p * np.log(max(p, eps) / max(q, eps))
            if q > 0:
                rkl += q * np.log(max(q, eps) / max(p, eps))
        p_tail = max(0.0, 1.0 - p_sum)
        q_tail = max(0.0, 1.0 - q_sum)
        if p_tail > eps:
            kl += p_tail * np.log(p_tail / max(q_tail, eps))
        if q_tail > eps:
            rkl += q_tail * np.log(q_tail / max(p_tail, eps))
        kls[i] = max(0.0, kl)
        rev_kls[i] = max(0.0, rkl)

    ref_ppl = float(np.exp(-r["tok_lp"].astype(np.float64).mean()))
    cand_ppl = float(np.exp(-c["tok_lp"].astype(np.float64).mean()))
    return {
        "positions": int(n),
        "kl_mean_nats": round(float(kls.mean()), 6),
        "kl_p95_nats": round(float(np.percentile(kls, 95)), 6),
        "rev_kl_mean_nats": round(float(rev_kls.mean()), 6),
        "top1_agreement": round(float(top1 * 100.0), 3),
        "top5_agreement": round(float(top5 * 100.0), 3),
        "ref_ppl": round(ref_ppl, 4),
        "cand_ppl": round(cand_ppl, 4),
        "delta_ppl_pct": round(100.0 * (cand_ppl - ref_ppl) / ref_ppl, 4),
    }


def cmd_score(args):
    res = compute_kld(Path(args.ref), Path(args.cand))
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("capture")
    pc.add_argument("--url", default="http://127.0.0.1:8000/v1")
    pc.add_argument("--api-key", default="dsv41-local-test")
    pc.add_argument("--model", required=True)
    pc.add_argument("--tokenizer", required=True)
    pc.add_argument("--name", required=True)
    pc.add_argument("--out-dir", required=True)
    pc.add_argument("--ctx", type=int, default=4096)
    pc.add_argument("--chunks", type=int, default=24)
    pc.add_argument("--topk", type=int, default=512)
    pc.add_argument("corpora", nargs="+")

    ps = sub.add_parser("score")
    ps.add_argument("ref")
    ps.add_argument("cand")
    ps.add_argument("--out", default="")

    args = ap.parse_args()
    if args.cmd == "capture":
        cmd_capture(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
