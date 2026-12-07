"""GPU kernel time breakdown from torch-profiler traces (bench/profile_run.py).

For each trace: GPU busy share of the traced window, then the top kernels by
total time with their share, call count and mean duration. Kernels launched
inside CUDA graphs (decode) are included when the profiler records them.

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
              f"GPU busy {total / (end - start):.0%}, {len(ev)} kernels")
        print(f"{'share':>6} {'total ms':>9} {'calls':>7} {'mean us':>8}  kernel")
        for name, (dur, n) in sorted(by.items(), key=lambda x: -x[1][0])[:args.top]:
            print(f"{dur / total:6.1%} {dur / 1e3:9.1f} {n:7d} {dur / n:8.1f}  {name[:110]}")


if __name__ == "__main__":
    main()
