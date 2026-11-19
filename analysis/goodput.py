"""Goodput per framework, variant and SLO tier from a sweep CSV.

Goodput = the highest tested request rate at which mean SLO attainment
(across repeats) is >= attainment_target, counting up from the lowest rate
and stopping at the first rate that fails. Coarse: resolution is the rate
grid, so refine the grid near the knee once it is known.

Usage: python analysis/goodput.py --config configs/p0.yaml
"""
import argparse
import csv
import math
from collections import defaultdict

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    target = cfg["attainment_target"]
    tiers = list(cfg["slo_tiers"])

    by = defaultdict(lambda: defaultdict(list))  # (fw, var, tier) -> rate -> [attain]
    for r in csv.DictReader(open(cfg["output_csv"])):
        rate = float(r["request_rate"])
        for t in tiers:
            v = r.get(f"attain_{t}")
            if v not in (None, ""):
                by[(r["framework"], r["variant"], t)][rate].append(float(v))

    print(f"{'framework':<8} {'variant':<12} {'tier':<8} {'goodput(req/s)':>14}  per-rate attainment")
    for (fw, var, t), rates in sorted(by.items()):
        goodput = 0.0
        cells = []
        for rate in sorted(rates):
            a = sum(rates[rate]) / len(rates[rate])
            cells.append(f"{'inf' if math.isinf(rate) else f'{rate:g}'}:{a:.2f}")
            if a < target:
                break
            if not math.isinf(rate):
                goodput = rate
        print(f"{fw:<8} {var:<12} {t:<8} {goodput:>14g}  {' '.join(cells)}")


if __name__ == "__main__":
    main()
