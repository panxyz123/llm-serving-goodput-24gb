"""Open-loop load generator for OpenAI-compatible servers.

The same client drives SGLang and vLLM, so both are measured the same way.
Requests arrive as a Poisson process at a fixed rate (open loop: arrivals
do not wait for earlier responses), and each request is streamed so TTFT
and TPOT are measured per request.

TTFT: request sent -> first generated text.
TPOT: (end - first token) / (output tokens - 1), output tokens from the
      server's usage field (a stream chunk may carry several tokens).
"""
import asyncio
import json
import math
import time

import aiohttp
import numpy as np


async def _one(session, url, model, item, out, ignore_eos):
    payload = {
        "model": model, "prompt": item["prompt"],
        "max_tokens": item["output_len"], "temperature": 0,
        # True: exactly output_len tokens (fixed or replayed lengths).
        # False: natural end of sequence, output_len is only a cap.
        "ignore_eos": ignore_eos,
        "stream": True, "stream_options": {"include_usage": True},
    }
    rec = {"id": item["id"], "ok": False, "ttft_s": None, "tpot_s": None,
           "e2e_s": None, "prompt_tokens": None, "output_tokens": None,
           "error": None}
    start = time.perf_counter()
    first = None
    try:
        async with session.post(f"{url}/v1/completions", json=payload) as r:
            if r.status != 200:
                rec["error"] = f"HTTP {r.status}: {(await r.text())[:200]}"
                out.append(rec)
                return
            async for raw in r.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    rec["prompt_tokens"] = chunk["usage"].get("prompt_tokens")
                    rec["output_tokens"] = chunk["usage"].get("completion_tokens")
                choices = chunk.get("choices") or []
                if first is None and choices and choices[0].get("text"):
                    first = time.perf_counter()
        end = time.perf_counter()
        rec["e2e_s"] = end - start
        if first is not None:
            rec["ttft_s"] = first - start
            n = rec["output_tokens"] or 0
            if n > 1:
                rec["tpot_s"] = (end - first) / (n - 1)
            rec["ok"] = True
        else:
            rec["error"] = "no tokens received"
    except Exception as e:  # keep the run going; failures count as SLO misses
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
    out.append(rec)


async def run_load(url, model, items, rate, seed, ignore_eos=True):
    """Send items at Poisson `rate` req/s (math.inf = all at once).
    Returns (records, wall_seconds)."""
    rng = np.random.default_rng(seed)
    out = []
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as s:
        tasks = []
        t0 = time.perf_counter()
        for item in items:
            tasks.append(asyncio.create_task(_one(s, url, model, item, out, ignore_eos)))
            if not math.isinf(rate):
                await asyncio.sleep(rng.exponential(1.0 / rate))
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
    return out, wall


def summarize(records, wall_s, slo_tiers):
    ok = [r for r in records if r["ok"]]
    n = len(records)

    def pct(key, q):
        v = [r[key] for r in ok if r[key] is not None]
        return float(np.percentile(v, q)) if v else None

    out_tokens = sum(r["output_tokens"] or 0 for r in ok)
    row = {
        "num_requests": n, "num_ok": len(ok),
        "wall_s": round(wall_s, 3),
        "req_per_s": round(len(ok) / wall_s, 4) if wall_s else None,
        "output_tok_per_s": round(out_tokens / wall_s, 2) if wall_s else None,
    }
    for key in ("ttft_s", "tpot_s", "e2e_s"):
        row[f"{key}_p50"] = pct(key, 50)
        row[f"{key}_p99"] = pct(key, 99)
    for tier, lim in slo_tiers.items():
        met = sum(1 for r in ok
                  if r["ttft_s"] is not None and r["tpot_s"] is not None
                  and r["ttft_s"] <= lim["ttft_s"]
                  and r["tpot_s"] <= lim["tpot_s"])
        row[f"attain_{tier}"] = round(met / n, 4) if n else None  # failures = misses
    return row
