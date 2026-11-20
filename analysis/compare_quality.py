"""Paired quality comparison of each variant against the baseline.

Production bar (see configs/quality.yaml): a candidate passes if its F1
recovery (candidate F1 / baseline F1) is >= recovery_target, judged on the
lower end of a paired bootstrap 95% CI, so sampling noise cannot pass a
model that is actually worse. Both runs must have scored the same questions.

Usage: python analysis/compare_quality.py --config configs/quality.yaml
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml


def load(raw_dir, key):
    safe = key.replace("|", "__").replace(" ", "_").replace("/", "_")
    recs = [json.loads(l) for l in open(Path(raw_dir) / f"{safe}.jsonl")]
    return {r["id"]: r for r in recs}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--boot", type=int, default=2000)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    target = cfg["recovery_target"]
    base_name = cfg["baseline_variant"]

    rows = list(csv.DictReader(open(Path(cfg["output_dir"]) / "summary.csv")))
    rng = np.random.default_rng(0)
    print(f"{'gpu':<12} {'framework':<8} {'variant':<14} {'F1':>6} "
          f"{'recovery':>9} {'95% CI':>15}  verdict")
    for (gpu, fw) in sorted({(r["gpu"], r["framework"]) for r in rows}):
        group = [r for r in rows if r["gpu"] == gpu and r["framework"] == fw]
        base = next((r for r in group if r["variant"] == base_name), None)
        if base is None:
            continue
        b = load(cfg["raw_dir"], base["quality_key"])
        for r in group:
            c = load(cfg["raw_dir"], r["quality_key"])
            ids = sorted(set(b) & set(c))
            bf = np.array([b[i]["f1"] for i in ids])
            cf = np.array([c[i]["f1"] for i in ids])
            rec = cf.mean() / bf.mean()
            idx = rng.integers(0, len(ids), size=(args.boot, len(ids)))
            boot = cf[idx].mean(1) / bf[idx].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            if r is base:
                verdict = "baseline"
            else:
                verdict = "pass" if lo >= target else (
                    "fail" if hi < target else "inconclusive")
            print(f"{gpu[-12:]:<12} {fw:<8} {r['variant']:<14} {cf.mean():6.3f} "
                  f"{rec:9.3f} {f'[{lo:.3f}, {hi:.3f}]':>15}  {verdict}")


if __name__ == "__main__":
    main()
