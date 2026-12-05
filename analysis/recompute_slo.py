"""Recompute SLO attainment and goodput from per-request records.

The sweep keeps every request's TTFT/TPOT in raw_dir, so a new SLO
definition needs no rerun: pass other thresholds, another attainment
target, or SLOs scaled from each variant's own unloaded latency.

Examples:
  # tiers from the config
  python analysis/recompute_slo.py --config configs/p0.yaml
  # a custom tier, p95 instead of p99
  python analysis/recompute_slo.py --config configs/p0.yaml \
      --tier chat:1.0:0.06 --target 0.95
  # SLO = k x unloaded p50 (lowest tested rate) of each framework/variant
  python analysis/recompute_slo.py --config configs/p0.yaml --k 2 3 5
  # drop the requests that reused the warmup prompts (runs recorded before
  # run_sweep.py flushed caches after warmup)
  python analysis/recompute_slo.py --config configs/p1.yaml --exclude-warmup
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml


def raw_path(raw_dir, run_key):
    return Path(raw_dir) / f"{run_key.replace('|', '__').replace(' ', '_')}.jsonl"


def attainment(recs, ttft_s, tpot_s):
    met = sum(1 for r in recs if r["ok"] and r["ttft_s"] is not None
              and r["tpot_s"] is not None
              and r["ttft_s"] <= ttft_s and r["tpot_s"] <= tpot_s)
    return met / len(recs) if recs else float("nan")


def goodput(rate_to_att, target):
    g = 0.0
    for rate in sorted(rate_to_att):
        a = float(np.mean(rate_to_att[rate]))
        if a < target:
            return g, False
        if not math.isinf(rate):
            g = rate
    return g, True  # True: every tested rate passed, so g is a lower bound


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--tier", action="append", default=[],
                   help="name:ttft_s:tpot_s (repeatable); default: config tiers")
    p.add_argument("--target", type=float, help="attainment target (default: config)")
    p.add_argument("--k", type=float, nargs="*", default=[],
                   help="also report SLO = k x unloaded p50 TTFT and TPOT")
    p.add_argument("--exclude-warmup", action="store_true",
                   help="drop requests whose prompt was also a warmup prompt "
                        "(ids < warmup_requests): before the cache flush after "
                        "warmup, they hit the prefix cache")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    target = args.target if args.target is not None else cfg["attainment_target"]
    tiers = {n: (v["ttft_s"], v["tpot_s"]) for n, v in cfg["slo_tiers"].items()}
    if args.tier:
        tiers = {}
        for t in args.tier:
            n, a, b = t.split(":")
            tiers[n] = (float(a), float(b))

    # group per-request records by (gpu, framework, variant) and rate
    runs = defaultdict(lambda: defaultdict(list))
    missing = 0
    for row in csv.DictReader(open(cfg["output_csv"])):
        path = raw_path(cfg["raw_dir"], row["run_key"])
        if not path.exists():
            missing += 1
            continue
        recs = [json.loads(l) for l in open(path)]
        if args.exclude_warmup:
            recs = [x for x in recs if x["id"] >= cfg.get("warmup_requests", 0)]
        runs[(row["gpu"], row["framework"], row["variant"])][float(row["request_rate"])].append(recs)
    if missing:
        print(f"note: {missing} CSV rows have no raw file in {cfg['raw_dir']}")

    print(f"attainment target {target}")
    print(f"{'gpu':<12} {'framework':<8} {'variant':<10} {'tier':<14} "
          f"{'TTFT<=':>7} {'TPOT<=':>7} {'goodput':>8}  per-rate attainment")
    for (gpu, fw, var), by_rate in sorted(runs.items()):
        # unloaded latency: median over all requests at the lowest finite rate
        low = min(r for r in by_rate if not math.isinf(r))
        low_recs = [x for rep in by_rate[low] for x in rep if x["ok"]]
        base_ttft = float(np.median([x["ttft_s"] for x in low_recs]))
        base_tpot = float(np.median([x["tpot_s"] for x in low_recs if x["tpot_s"]]))
        defs = dict(tiers)
        for k in args.k:
            defs[f"k={k:g}"] = (k * base_ttft, k * base_tpot)
        for name, (ttft_s, tpot_s) in defs.items():
            att = {rate: [attainment(rep, ttft_s, tpot_s) for rep in reps]
                   for rate, reps in by_rate.items()}
            g, all_pass = goodput(att, target)
            cells = " ".join(
                f"{'inf' if math.isinf(r) else f'{r:g}'}:{np.mean(att[r]):.2f}"
                for r in sorted(att))
            gtxt = f"{'>=' if all_pass else ''}{g:g}"
            print(f"{gpu[-12:]:<12} {fw:<8} {var:<10} {name:<14} {ttft_s:7.3f} "
                  f"{tpot_s:7.3f} {gtxt:>8}  {cells}")


if __name__ == "__main__":
    main()
