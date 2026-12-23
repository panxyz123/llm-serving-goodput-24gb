"""Paired quality comparison of each variant against the baseline.

Production bar (configs/quality.yaml): a candidate passes if its answer-F1
recovery (candidate F1 / baseline F1) is >= recovery_target, judged on the
lower end of a paired bootstrap 95% CI, so sampling noise cannot pass a
model that is actually worse. Citation-F1 recovery and format compliance are
reported beside it, citation recovery with its own CI and an informational
verdict against the same target (not part of the bar unless the config sets
citation_bar: true). Only runs on the same GPU, framework and dataset are
compared, on the questions both scored.

Usage: python analysis/compare_quality.py --config configs/quality.yaml
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml



def raw_name(key):
    return key.replace("|", "__").replace(" ", "_").replace("/", "_").removesuffix(".jsonl")


def load(raw_dir, key):
    recs = [json.loads(l) for l in open(Path(raw_dir) / f"{raw_name(key)}.jsonl")]
    return {r["id"]: r for r in recs}


def recovery(base, cand, rng, boot):
    """Mean ratio and bootstrap 95% CI of cand.mean() / base.mean() (paired)."""
    idx = rng.integers(0, len(base), size=(boot, len(base)))
    ratio = cand[idx].mean(1) / np.maximum(base[idx].mean(1), 1e-12)
    lo, hi = np.percentile(ratio, [2.5, 97.5])
    return cand.mean() / max(base.mean(), 1e-12), lo, hi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--baseline", help="compare against this variant instead of the config's")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    target = cfg["recovery_target"]
    base_name = args.baseline or cfg["baseline_variant"]
    cite_bar = cfg.get("citation_bar", False)

    rows = list(csv.DictReader(open(Path(cfg["output_dir"]) / "summary.csv")))
    rng = np.random.default_rng(0)
    for (gpu, fw, ds) in sorted({(r["gpu"], r["framework"], r["dataset"]) for r in rows}):
        group = [r for r in rows if (r["gpu"], r["framework"], r["dataset"]) == (gpu, fw, ds)]
        base = next((r for r in group if r["variant"] == base_name), None)
        if base is None:
            continue
        bar = "answer-F1" + (" and citation-F1" if cite_bar else "")
        print(f"\n{gpu} | {fw} | {ds} | bar: {bar} recovery >= {target} (CI lower bound)")
        print(f"{'variant':<10} {'F1':>6} {'F1 rec [95% CI]':>24} {'cite F1':>8} "
              f"{'cite rec [95% CI]':>24} {'format':>7} {'out tok':>8}  answer / citation / overall")
        b = load(cfg["raw_dir"], base["quality_key"])
        for r in group:
            c = load(cfg["raw_dir"], r["quality_key"])
            ids = sorted(set(b) & set(c))
            bf, cf = (np.array([d[i]["f1"] for i in ids]) for d in (b, c))
            bc, cc = (np.array([d[i]["cite_f1"] for i in ids]) for d in (b, c))
            rec, lo, hi = recovery(bf, cf, rng, args.boot)
            crec, clo, chi = recovery(bc, cc, rng, args.boot)
            fmt = np.mean([c[i]["format_ok"] for i in ids])
            outs = [c[i]["output_tokens"] for i in ids if c[i]["output_tokens"]]
            judge = lambda l, h: "pass" if l >= target else ("fail" if h < target else "inconclusive")  # noqa: E731
            if r is base:
                verdict = "baseline"
            else:
                a, c_ = judge(lo, hi), judge(clo, chi) if bc.any() else "n/a"
                parts = [a, c_] if cite_bar else [a]
                overall = ("fail" if "fail" in parts else
                           "inconclusive" if "inconclusive" in parts else "pass")
                verdict = f"{a} / {c_}{'' if cite_bar else ' (info)'} / {overall}"
            ci = f"{rec:.3f} [{lo:.3f}, {hi:.3f}]"
            cci = f"{crec:.3f} [{clo:.3f}, {chi:.3f}]"
            print(f"{r['variant']:<10} {cf.mean():6.3f} {ci:>24} {cc.mean():8.3f} "
                  f"{cci:>24} {fmt:7.3f} {np.mean(outs) if outs else float('nan'):8.1f}  {verdict}")


if __name__ == "__main__":
    main()
