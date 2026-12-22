"""Needle-in-a-haystack accuracy per KV cache format, with paired tests.

Reads the per-trial records in results/p3_needle (written by
notebooks/p3_needle_*.ipynb). Every format ran on the same prompts, so formats
are compared with an exact McNemar test on the prompts where they disagree.
Trials share needles across lengths and depths, so they are not fully
independent; read the p-values as a guide.

Usage: python analysis/needle_summary.py [--dir results/p3_needle]
"""
import argparse
import json
from math import comb
from pathlib import Path

MODELS = ["Qwen3-4B", "Qwen2.5-0.5B-Instruct"]
TASKS = ["single", "multikey"]
FORMATS = ["fp8_e4m3", "fp8_e5m2", "int4"]


def load(path):
    """{(length, depth, variant): correct} for completed trials."""
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    return {(r["length"], r["depth"], r["variant"]): r["correct"]
            for r in rows if r["status"] == "ok"}


def mcnemar(a, b):
    """(prompts only a got right, only b got right, exact two-sided p)."""
    assert a.keys() == b.keys(), "formats ran on different prompts"
    only_a = sum(a[k] and not b[k] for k in a)
    only_b = sum(b[k] and not a[k] for k in a)
    n = only_a + only_b
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1))
    return only_a, only_b, min(1.0, 2 * tail / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("results/p3_needle"))
    args = p.parse_args()

    for model in MODELS:
        for task in TASKS:
            runs = {}
            for fmt in ["fp16"] + FORMATS:
                path = args.dir / f"ruler_{task}_{model}_{fmt}.jsonl"
                if path.exists():
                    runs[fmt] = load(path)
            print(f"\n{model}, {task}")
            for fmt, run in runs.items():
                line = f"  {fmt:9s} {sum(run.values()):3d}/{len(run)} = {sum(run.values()) / len(run):6.1%}"
                if fmt != "fp16":
                    lost, gained, pval = mcnemar(runs["fp16"], run)
                    line += f"   vs fp16: lost {lost}, gained {gained}, p = {pval:.2g}"
                print(line)
            a, b, pval = mcnemar(runs["fp8_e4m3"], runs["fp8_e5m2"])
            print(f"  e4m3 vs e5m2: only e4m3 right {a}, only e5m2 right {b}, p = {pval:.2g}")


if __name__ == "__main__":
    main()
