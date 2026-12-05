"""Run a sweep config for one framework (run inside that framework's venv).

    source env/activate.sh sglang
    python data/prepare_dataset.py --config configs/p0.yaml
    python bench/run_sweep.py --config configs/p0.yaml --framework sglang

For each variant of the framework: start one server, then for each request
rate and repeat run a warmup and a measured load, appending one summary row
to the CSV. Rows already present are skipped, so the sweep can be resumed
after a pod restart. Per-request records go to raw_dir (not committed).
"""
import argparse
import asyncio
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.client import run_load, summarize  # noqa: E402
from bench.launch_server import serve  # noqa: E402
from bench.scrape_metrics import Scraper  # noqa: E402
from data.prepare_dataset import dataset_path  # noqa: E402


def load_env_record(framework):
    # Pick the record for the GPU this pod actually has: results/env can hold
    # records from other pods (A30, Blackwell MIG, ...) and must not mislabel rows.
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()[0].strip()
    path = Path("results/env") / f"{framework}_{gpu.replace(' ', '_')}.json"
    if not path.exists():
        sys.exit(f"no {path}; run: python env/check_env.py --framework {framework}")
    rec = json.loads(path.read_text())
    return {
        "gpu": rec["gpus"][0]["name"] if rec["gpus"] else None,
        "gpu_total_gib": rec.get("gpu_total_gib"),
        "compute_capability": rec.get("compute_capability"),
        "driver": rec["gpus"][0]["driver"] if rec["gpus"] else None,
        "torch_cuda": rec.get("torch_cuda"),
        "framework_version": rec.get("framework_version"),
    }


def reset_caches(url, framework):
    """Clear state carried over from earlier requests before each measured run.

    The warmup and every earlier run reuse the same prompts, so without this a
    run would hit the prefix (radix) cache for prompts it has already seen,
    and NGRAM speculation would draft from replies already generated for the
    same prompts. SGLang's /flush_cache resets the radix cache and the
    speculative worker's cache, including the NGRAM corpus (checked in
    0.5.23: Scheduler.flush_cache -> draft_worker.clear_cache_pool). vLLM's
    /reset_prefix_cache exists only with VLLM_SERVER_DEV_MODE=1.
    """
    path = "/flush_cache" if framework == "sglang" else "/reset_prefix_cache"
    for _ in range(15):  # refused while requests are still finishing
        try:
            if requests.post(url + path, timeout=60).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    msg = f"cache reset via {path} failed"
    if framework == "sglang":
        sys.exit(msg)
    print(f"  warning: {msg}; prefix-cache hits from earlier runs are possible")


def run_key(env, framework, var, rate, rep):
    # The GPU is part of the key: a run done on one GPU type must not count
    # as done on another (home, and with it results/, persists across pods).
    return f"{env['gpu']}|{framework}|{var['name']}|{rate}|{rep}"


def done_keys(csv_path):
    if not csv_path.exists():
        return set()
    with open(csv_path) as f:
        return {r["run_key"] for r in csv.DictReader(f)}


def append_row(csv_path, row):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    if not new:
        with open(csv_path) as f:
            header = next(csv.reader(f))
        missing = [k for k in row if k not in header]
        if missing:
            sys.exit(f"CSV columns changed ({missing}); "
                     f"write to a new output_csv instead")
    else:
        header = list(row)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--framework", required=True, choices=["sglang", "vllm"])
    p.add_argument("--port", type=int, default=30000)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_file = dataset_path(cfg)
    if not data_file.exists():
        sys.exit(f"missing {data_file}; run data/prepare_dataset.py first")
    items = [json.loads(l) for l in open(data_file)]
    env = load_env_record(args.framework)
    csv_path = Path(cfg["output_csv"])
    raw_dir = Path(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    done = done_keys(csv_path)
    # P0: fixed lengths (True). P1 main results: natural end (False).
    ignore_eos = cfg.get("ignore_eos", True)
    rates = [math.inf if str(r) == "inf" else float(r)
             for r in cfg["request_rates"]]

    for var in [v for v in cfg["variants"] if v["framework"] == args.framework]:
        todo = [(rate, rep) for rate in rates for rep in range(cfg["repeats"])
                if run_key(env, args.framework, var, rate, rep) not in done]
        if not todo:
            print(f"[{var['name']}] all runs done, skipping")
            continue
        model = var.get("model", cfg["model"])  # P1: quantized checkpoints
        with serve(args.framework, model, args.port,
                   var.get("server_args", [])) as url:
            for rate, rep in todo:
                key = run_key(env, args.framework, var, rate, rep)
                print(f"run {key}")
                warm = items[:cfg["warmup_requests"]]
                asyncio.run(run_load(url, model, warm, math.inf, seed=0,
                                     ignore_eos=ignore_eos))
                reset_caches(url, args.framework)
                with Scraper(url) as sc:
                    recs, wall = asyncio.run(
                        run_load(url, model, items, rate, seed=1000 + rep,
                                 ignore_eos=ignore_eos))
                summ = summarize(recs, wall, cfg["slo_tiers"])
                metrics = sc.summary()
                row = {
                    "run_key": key,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "framework": args.framework, "variant": var["name"],
                    "server_args": " ".join(var.get("server_args", [])),
                    "model": model, "dataset": data_file.name,
                    "request_rate": rate, "repeat": rep, **env, **summ,
                    "metrics_json": json.dumps(metrics, sort_keys=True),
                }
                if "ignore_eos" in cfg:  # new columns only for configs that set it
                    outs = [r["output_tokens"] for r in recs if r["output_tokens"]]
                    row["ignore_eos"] = ignore_eos
                    row["output_tokens_mean"] = round(float(np.mean(outs)), 1) if outs else None
                    row["output_tokens_p95"] = float(np.percentile(outs, 95)) if outs else None
                append_row(csv_path, row)
                with open(raw_dir / f"{key.replace('|', '__').replace(' ', '_')}.jsonl", "w") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                print(f"  ok={summ['num_ok']}/{summ['num_requests']} "
                      f"ttft_p99={summ['ttft_s_p99']} "
                      f"tpot_p99={summ['tpot_s_p99']} "
                      + " ".join(f"{k}={v}" for k, v in summ.items()
                                 if k.startswith("attain_")))


if __name__ == "__main__":
    main()
