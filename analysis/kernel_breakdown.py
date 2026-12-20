"""GPU kernel time breakdown from torch-profiler traces (bench/profile_run.py).

For each trace: GPU busy share of the traced window, then the top kernels by
total time with their share, call count and mean duration. Kernels launched
inside CUDA graphs (decode) are included when the profiler records them.

Busy share is reported two ways: "union" merges overlapping kernel intervals
(kernels on different streams count once), "sum" adds kernel durations (can
exceed the true busy share when streams overlap). The idle time between busy
intervals is then split by gap length: short gaps (under ~1 ms) are host-side
overhead between launches or scheduler steps; long gaps (over ~5 ms) are
mostly periods with no work, e.g. waiting for arrivals at low load. Profile
with `bench/profile_run.py --activities GPU` so CPU-side tracing does not
inflate the gaps.

Usage: python analysis/kernel_breakdown.py results/profile [--top 15]
"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


GAP_BUCKETS_US = [(0, 50), (50, 1000), (1000, 5000), (5000, float("inf"))]


def busy_intervals(ev):
    """Merge kernel intervals into disjoint busy intervals, sorted by start."""
    merged = []
    for s, e in sorted((e["ts"], e["ts"] + e["dur"]) for e in ev):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


def gap_report(merged, window):
    gaps = [b[0] - a[1] for a, b in zip(merged, merged[1:])]
    busy = sum(e - s for s, e in merged)
    print(f"  busy (union) {busy / window:.1%}; idle gaps: {len(gaps)}, "
          f"median {pct(gaps, 0.5):.1f} us, p90 {pct(gaps, 0.9):.1f} us, "
          f"max {max(gaps, default=0) / 1e3:.1f} ms")
    for lo, hi in GAP_BUCKETS_US:
        sel = [g for g in gaps if lo <= g < hi]
        label = f">= {lo / 1e3:g} ms" if hi == float("inf") else f"{lo:g} to {hi:g} us"
        print(f"    gaps {label:>16}: {len(sel):7d} gaps, {sum(sel) / window:6.1%} of window")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace_dir")
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()
    files = sorted(Path(args.trace_dir).glob("*.json*"))
    if not files:
        raise SystemExit(f"no traces in {args.trace_dir}")
    for path in files:
        ev = [e for e in load(path).get("traceEvents", [])
              if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        if not ev:
            print(f"\n{path.name}: no GPU events")
            continue
        start = min(e["ts"] for e in ev)
        end = max(e["ts"] + e["dur"] for e in ev)
        total = sum(e["dur"] for e in ev)
        by = defaultdict(lambda: [0.0, 0])
        for e in ev:
            by[e["name"]][0] += e["dur"]
            by[e["name"]][1] += 1
        print(f"\n{path.name}: window {(end - start) / 1e6:.2f} s, "
              f"GPU busy (sum) {total / (end - start):.0%}, {len(ev)} kernels")
        gap_report(busy_intervals(ev), end - start)
        print(f"{'share':>6} {'total ms':>9} {'calls':>7} {'mean us':>8}  kernel")
        for name, (dur, n) in sorted(by.items(), key=lambda x: -x[1][0])[:args.top]:
            print(f"{dur / total:6.1%} {dur / 1e3:9.1f} {n:7d} {dur / n:8.1f}  {name[:110]}")


if __name__ == "__main__":
    main()
