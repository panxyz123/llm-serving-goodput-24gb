"""Reply identity of each variant against the baseline (greedy decoding).

For every variant on the same GPU, framework and dataset as the baseline,
prints the share of questions whose reply text is identical to the
baseline's, and for the questions that differ, the mean answer-F1 change
(variant minus baseline). Compare each speculative method with the
bf16-rerun row, which is the run-to-run noise floor.

Usage: python analysis/spec_identity.py --config configs/quality_spec.yaml
"""
import argparse
import csv
import json
from pathlib import Path

import yaml


def raw_name(key):
    return key.replace("|", "__").replace(" ", "_").replace("/", "_").removesuffix(".jsonl")


def load(raw_dir, key):
    return {r["id"]: r for r in map(json.loads, open(Path(raw_dir) / f"{raw_name(key)}.jsonl"))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    names = [v["name"] for v in cfg["variants"]]
    base_name = cfg["baseline_variant"]
    rows = list(csv.DictReader(open(Path(cfg["output_dir"]) / "summary.csv")))

    for (gpu, fw, ds) in sorted({(r["gpu"], r["framework"], r["dataset"]) for r in rows}):
        group = {r["variant"]: r for r in rows
                 if (r["gpu"], r["framework"], r["dataset"]) == (gpu, fw, ds)
                 and r["variant"] in names}
        if base_name not in group or len(group) < 2:
            continue
        base = load(cfg["raw_dir"], group[base_name]["quality_key"])
        print(f"\n{gpu} | {fw} | {ds} | baseline: {base_name}")
        print(f"{'variant':<12} {'identical':>10} {'differ':>7} {'dF1 on differ':>14}")
        for name in names:
            if name == base_name or name not in group:
                continue
            cand = load(cfg["raw_dir"], group[name]["quality_key"])
            ids = sorted(base.keys() & cand.keys())
            diff = [i for i in ids if base[i]["raw"] != cand[i]["raw"]]
            same = 1 - len(diff) / len(ids)
            df1 = (sum(cand[i]["f1"] - base[i]["f1"] for i in diff) / len(diff)) if diff else 0.0
            print(f"{name:<12} {same:>10.3f} {len(diff):>7d} {df1:>+14.4f}")


if __name__ == "__main__":
    main()
