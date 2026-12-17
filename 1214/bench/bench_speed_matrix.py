#!/usr/bin/env python3
"""Comprehensive Single-Stream + Concurrency + Long-Context + Telemetry benchmark for DeepSeek-V4.1-Flash-1214.

Measures:
  1. Single-stream length sweep (c=1): 2K, 16K, 46K, 128K (optional 512K/1M) fresh prefill tok/s, TTFT, decode tok/s
  2. Concurrency sweep (c=1, 2, 4, 8, 16, 32) on short/medium diverse reasoning+coding prompts (unique prefixes)
  3. Long-context concurrency (~13K prompt x c=1, 4, 8) matching official REPORT.md protocol
  4. DSpark speculative decoding acceptance metrics from Prometheus /metrics
  5. Hardware telemetry: peak VRAM/GPU, peak GPU temp, mean GPU power, peak Host RAM RSS
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

SHORT_PROMPTS = [
    "Prove that there are infinitely many prime numbers p such that p == 3 (mod 4), then write a clean Python sieve finding all such primes up to N.",
    "Explain the KV cache compression mechanism in DeepSeek-V4.1 compressed sparse attention and derive the exact byte-per-token formula.",
    "Implement a lock-free ring buffer in C++20 with acquire-release memory ordering and explain every memory barrier needed on x86_64 vs ARM64.",
    "Solve the differential equation y'' - 4y' + 4y = (x^2 + 1)e^(2x) step by step using undetermined coefficients and verify your answer.",
    "Design a distributed Raft consensus state machine with log compaction and snapshotting; describe edge cases during network partitions.",
    "Compare FlashAttention-2, FlashAttention-3, and PagedAttention in terms of SRAM tiling, warp specialization, and memory fragmentation.",
    "Write a complete Python implementation of Tarjan's strongly connected components algorithm and prove its O(V+E) time complexity.",
    "Explain how MoE expert parallelism interacts with tensor parallelism over PCIe Gen5 vs NVLink, including communication volume analysis.",
    "Implement an AVL tree in Rust with safe insert and rebalance operations and prove the height bound h <= 1.44 log2(n + 2).",
    "Derive the back-propagation equations for RoPE (Rotary Position Embeddings) and YaRN context extension scaling.",
    "Write a high-performance SIMD-friendly radix sort in C++ for 64-bit unsigned integers and analyze cache line utilization.",
    "Explain B+ tree latch crabbing vs optimistic lock coupling in modern in-memory databases and give pseudocode for split propagation.",
    "Solve the 2D heat equation on a unit square with Dirichlet boundary conditions using separation of variables and Fourier series.",
    "Design an asynchronous HTTP/2 flow-control window manager in Go and explain how to prevent head-of-line blocking and deadlock.",
    "Explain the mathematical connection between LDLQ trellis quantization, Hessian curvature H_in/H_out, and optimal bit allocation.",
    "Implement a regex engine in Python using Thompson's NFA construction supporting concatenation, alternation, Kleene star, and grouping.",
]

BASE_PARA = (
    "In modern large-scale transformer inference systems, memory bandwidth, collective communication latency, "
    "and KV cache capacity jointly govern both time-to-first-token (TTFT) and inter-token latency (ITL). "
    "Mixture-of-Experts architectures decouple total parameter capacity from per-token FLOPs by activating "
    "only a sparse subset of routed experts alongside a shared expert. Compressed sparse attention reduces "
    "per-token KV state through low-rank projections, layer-wise KV sharing, and hierarchical block indexing, "
    "enabling workstation clusters to serve ultra-long contexts efficiently while preserving reasoning fidelity. "
)


def make_prompt_approx_tokens(target_tokens: int, seed: int) -> str:
    # ~1.35 tokens per word; calibrate carefully with unique salt per seed to avoid prefix cache hits
    para_words = len(BASE_PARA.split())
    target_words = max(40, int(target_tokens / 1.38))
    reps = max(1, target_words // para_words)
    header = (
        f"[RunSeed={seed}-{int(time.time()*1000)%100000}] Read the technical notes below and write a concise, "
        f"detailed engineering summary with 5 numbered takeaways.\n\n"
    )
    body = "\n".join(f"Section {seed}.{k}: {BASE_PARA}" for k in range(reps))
    return header + body


class TelemetrySampler:
    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: List[Dict[str, Any]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5)
        if not self.samples:
            return {}
        g0_mem = [s["gpus"][0]["mem_mib"] for s in self.samples if len(s["gpus"]) > 0]
        g1_mem = [s["gpus"][1]["mem_mib"] for s in self.samples if len(s["gpus"]) > 1]
        g0_tmp = [s["gpus"][0]["temp_c"] for s in self.samples if len(s["gpus"]) > 0]
        g1_tmp = [s["gpus"][1]["temp_c"] for s in self.samples if len(s["gpus"]) > 1]
        pwr = [sum(g["power_w"] for g in s["gpus"]) for s in self.samples]
        ram_used = [s["ram_used_gib"] for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "peak_vram_mib": [max(g0_mem) if g0_mem else 0, max(g1_mem) if g1_mem else 0],
            "peak_temp_c": [max(g0_tmp) if g0_tmp else 0, max(g1_tmp) if g1_tmp else 0],
            "mean_total_gpu_power_w": round(statistics.mean(pwr), 1) if pwr else 0.0,
            "peak_ram_used_gib": round(max(ram_used), 1) if ram_used else 0.0,
        }

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,temperature.gpu,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                )
                gpus = []
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        gpus.append({
                            "mem_mib": int(float(parts[0])),
                            "temp_c": int(float(parts[1])),
                            "util_pct": int(float(parts[2])),
                            "power_w": float(parts[3]),
                        })
                meminfo = Path("/proc/meminfo").read_text()
                mtot = int(re.search(r"MemTotal:\s+(\d+)", meminfo).group(1))
                mavail = int(re.search(r"MemAvailable:\s+(\d+)", meminfo).group(1))
                self.samples.append({"gpus": gpus, "ram_used_gib": (mtot - mavail) / 1048576.0})
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def fetch_spec_metrics(base_url: str) -> Dict[str, float]:
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    try:
        r = httpx.get(root + "/metrics", timeout=5.0)
        if r.status_code != 200:
            return {}
        out: Dict[str, float] = {}
        for line in r.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            for key in (
                "spec_decode_num_drafts",
                "spec_decode_num_draft_tokens",
                "spec_decode_num_accepted_tokens",
            ):
                if key in line:
                    m = re.search(r"\s([0-9.eE+-]+)$", line.strip())
                    if m:
                        out[key] = out.get(key, 0.0) + float(m.group(1))
        return out
    except Exception:
        return {}


async def stream_one(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    thinking: bool,
    reasoning_effort: str,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": thinking},
    }
    if thinking:
        payload["reasoning_effort"] = reasoning_effort
    t0 = time.monotonic()
    ttft: Optional[float] = None
    chunks = 0
    usage = None
    async with client.stream("POST", url, headers=headers, json=payload) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            raise RuntimeError(f"HTTP {resp.status_code}: {body.decode('utf-8', 'replace')[:400]}")
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            s = line[5:].strip()
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    chunks += 1
    dt = time.monotonic() - t0
    comp = int((usage or {}).get("completion_tokens") or chunks)
    ptok = int((usage or {}).get("prompt_tokens") or 0)
    ttft_val = ttft if ttft is not None else dt
    decode_s = max(1e-3, dt - ttft_val)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": comp,
        "ttft_s": ttft_val,
        "total_s": dt,
        "decode_s": decode_s,
        "decode_tok_s": comp / decode_s if comp > 1 else 0.0,
        "prefill_tok_s": ptok / max(1e-3, ttft_val),
    }


async def run_concurrency(
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    prompt_tokens: int,
    thinking: bool,
    reasoning_effort: str,
    seed_offset: int,
) -> Dict[str, Any]:
    if prompt_tokens <= 0:
        prompts = [
            f"[Req {seed_offset + i}] " + SHORT_PROMPTS[(seed_offset + i) % len(SHORT_PROMPTS)]
            for i in range(concurrency)
        ]
    else:
        prompts = [make_prompt_approx_tokens(prompt_tokens, seed_offset + i) for i in range(concurrency)]

    m0 = fetch_spec_metrics(base_url)
    t0 = time.monotonic()
    limits = httpx.Limits(max_connections=max(64, concurrency * 2), max_keepalive_connections=max(64, concurrency * 2))
    async with httpx.AsyncClient(timeout=httpx.Timeout(1800.0), limits=limits) as client:
        res = await asyncio.gather(
            *[
                stream_one(client, base_url, api_key, model, p, max_tokens, thinking, reasoning_effort)
                for p in prompts
            ]
        )
    wall_s = time.monotonic() - t0
    m1 = fetch_spec_metrics(base_url)

    tot_comp = sum(r["completion_tokens"] for r in res)
    tot_prompt = sum(r["prompt_tokens"] for r in res)
    stream_tps = [r["decode_tok_s"] for r in res]
    ttfts = sorted(r["ttft_s"] for r in res)
    prefills = [r["prefill_tok_s"] for r in res]
    mean_decode_s = statistics.mean(r["decode_s"] for r in res)

    d_drafts = m1.get("spec_decode_num_drafts", 0) - m0.get("spec_decode_num_drafts", 0)
    d_acc = m1.get("spec_decode_num_accepted_tokens", 0) - m0.get("spec_decode_num_accepted_tokens", 0)
    toks_per_step = (1.0 + d_acc / d_drafts) if d_drafts > 0 else None

    return {
        "concurrency": concurrency,
        "target_prompt_tokens": prompt_tokens,
        "actual_prompt_tokens_mean": round(tot_prompt / len(res), 1),
        "completion_tokens_total": tot_comp,
        "wall_s": round(wall_s, 3),
        "agg_total_tok_s": round(tot_comp / wall_s, 2),
        "agg_decode_tok_s": round(tot_comp / max(1e-3, mean_decode_s), 2),
        "stream_tok_s_mean": round(statistics.mean(stream_tps), 2),
        "stream_tok_s_p50": round(statistics.median(stream_tps), 2),
        "ttft_p50_s": round(statistics.median(ttfts), 3),
        "ttft_p95_s": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 3),
        "prefill_tok_s_mean": round(statistics.mean(prefills), 1),
        "dspark_toks_per_step": round(toks_per_step, 3) if toks_per_step is not None else None,
    }


async def main_async(args):
    tel = TelemetrySampler(1.0)
    tel.start()
    results: Dict[str, Any] = {
        "name": args.name,
        "url": args.url,
        "model": args.model,
        "thinking": args.thinking,
        "reasoning_effort": args.reasoning_effort,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "single_length_sweep": [],
        "short_concurrency_sweep": [],
        "long_concurrency_sweep": [],
    }

    seed = 100
    print(f"=== [{args.name}] Single-stream length sweep ===")
    for plen in args.lengths:
        r = await run_concurrency(args.url, args.api_key, args.model, 1, args.len_max_tokens, plen, args.thinking, args.reasoning_effort, seed)
        seed += 10
        results["single_length_sweep"].append(r)
        print(
            f"  len~{plen:6d} (actual {r['actual_prompt_tokens_mean']:7.0f}) | "
            f"prefill {r['prefill_tok_s_mean']:7.1f} tok/s (TTFT {r['ttft_p50_s']:.2f}s) | "
            f"decode {r['stream_tok_s_mean']:6.1f} tok/s | dspark={r['dspark_toks_per_step']}"
        )

    print(f"\n=== [{args.name}] Short/medium concurrency sweep (max_tokens={args.short_max_tokens}) ===")
    for c in args.concurrencies:
        r = await run_concurrency(args.url, args.api_key, args.model, c, args.short_max_tokens, 0, args.thinking, args.reasoning_effort, seed)
        seed += c + 5
        results["short_concurrency_sweep"].append(r)
        print(
            f"  c={c:2d} | stream mean={r['stream_tok_s_mean']:6.1f} p50={r['stream_tok_s_p50']:6.1f} tok/s | "
            f"agg_wall={r['agg_total_tok_s']:7.1f} agg_dec={r['agg_decode_tok_s']:7.1f} tok/s | "
            f"TTFT p50={r['ttft_p50_s']:.3f}s p95={r['ttft_p95_s']:.3f}s | dspark={r['dspark_toks_per_step']}"
        )

    if args.long_concurrencies:
        print(f"\n=== [{args.name}] Long-context (~13K) concurrency sweep (max_tokens={args.long_max_tokens}) ===")
        for c in args.long_concurrencies:
            r = await run_concurrency(args.url, args.api_key, args.model, c, args.long_max_tokens, 13000, args.thinking, args.reasoning_effort, seed)
            seed += c + 5
            results["long_concurrency_sweep"].append(r)
            print(
                f"  13K c={c:2d} | stream mean={r['stream_tok_s_mean']:6.1f} tok/s | "
                f"agg_wall={r['agg_total_tok_s']:7.1f} agg_dec={r['agg_decode_tok_s']:7.1f} tok/s | "
                f"TTFT p50={r['ttft_p50_s']:.2f}s p95={r['ttft_p95_s']:.2f}s | dspark={r['dspark_toks_per_step']}"
            )

    results["telemetry"] = tel.stop()
    print("\nTelemetry:", json.dumps(results["telemetry"]))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Saved -> {out_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dsv41-run")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="dsv41-local-test")
    ap.add_argument("--model", default="deepseek/DeepSeek-V4.1-Flash-1214-EXL3")
    ap.add_argument("--lengths", type=int, nargs="*", default=[2000, 16000, 46000, 128000])
    ap.add_argument("--concurrencies", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--long-concurrencies", type=int, nargs="*", default=[1, 4, 8])
    ap.add_argument("--len-max-tokens", type=int, default=256)
    ap.add_argument("--short-max-tokens", type=int, default=512)
    ap.add_argument("--long-max-tokens", type=int, default=384)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
