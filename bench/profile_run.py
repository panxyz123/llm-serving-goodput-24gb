"""Capture SGLang kernel traces under the real serving load (profiling only).

For each rate: start the server for one variant, warm up, flush caches, send
the config's prompts at a Poisson rate, record a torch-profiler trace for a
fixed window once the load has reached steady state, then stop. Traces are
written by the server to --out; summarize them with
analysis/kernel_breakdown.py.

Usage:
  python bench/profile_run.py --config configs/p1.yaml --variant fp8 --rates 0.5 4
"""
import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.client import run_load  # noqa: E402
from bench.launch_server import serve  # noqa: E402
from bench.run_sweep import reset_caches  # noqa: E402
from data.prepare_dataset import dataset_path  # noqa: E402


async def profiled_load(url, model, items, rate, ignore_eos, settle_s, window_s, out_dir, prefix,
                        activities):
    load = asyncio.create_task(run_load(url, model, items, rate, seed=2000,
                                        ignore_eos=ignore_eos))
    await asyncio.sleep(settle_s)  # let the running batch reach steady state
    body = {"output_dir": str(out_dir), "activities": activities,
            "profile_prefix": prefix}
    await asyncio.to_thread(requests.post, url + "/start_profile", json=body, timeout=60)
    await asyncio.sleep(window_s)
    await asyncio.to_thread(requests.post, url + "/stop_profile", timeout=600)
    load.cancel()
    try:
        await load
    except asyncio.CancelledError:
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--rates", type=float, nargs="+", default=[0.5, 4])
    p.add_argument("--settle", type=float, default=20, help="seconds of load before tracing")
    p.add_argument("--window", type=float, default=8, help="seconds traced")
    p.add_argument("--out", default="results/profile")
    p.add_argument("--activities", nargs="+", default=["CPU", "GPU"],
                   help="profiler activities; GPU alone avoids CPU-side tracing overhead "
                        "when measuring GPU idle time")
    p.add_argument("--port", type=int, default=30000)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    var = next(v for v in cfg["variants"] if v["name"] == args.variant)
    model = var.get("model", cfg["model"])
    items = [json.loads(l) for l in open(dataset_path(cfg))]
    ignore_eos = cfg.get("ignore_eos", True)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with serve("sglang", model, args.port, var.get("server_args", [])) as url:
        for rate in args.rates:
            asyncio.run(run_load(url, model, items[:cfg["warmup_requests"]], math.inf,
                                 seed=0, ignore_eos=ignore_eos))
            reset_caches(url, "sglang")
            prefix = f"{args.variant}_rate{rate:g}"
            print(f"profiling {prefix}: settle {args.settle}s, window {args.window}s")
            asyncio.run(profiled_load(url, model, items, rate, ignore_eos,
                                      args.settle, args.window, out_dir, prefix,
                                      args.activities))
            reset_caches(url, "sglang")  # drain before the next rate
    print(f"traces in {out_dir}")


if __name__ == "__main__":
    main()
