"""Record the software and hardware environment for one framework venv.

Every benchmark row is tagged with this record, so results stay comparable
across machines (A5000, Colab L4, A100) and framework versions.

Usage: python env/check_env.py --framework sglang [--out results/env]
"""
import argparse
import importlib.metadata as md
import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def pkg_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def nvidia_smi():
    fields = "name,memory.total,driver_version"
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()
    gpus = []
    for line in out:
        name, mem, driver = [x.strip() for x in line.split(",")]
        # Containers (e.g. DSMLP) may hide some fields as
        # "[Insufficient Permissions]"; torch_info() still reports memory.
        mem_mib = int(mem) if mem.isdigit() else None
        gpus.append({"name": name, "memory_mib": mem_mib, "driver": driver})
    return gpus


def torch_info():
    try:
        import torch
    except ImportError:
        return {"torch": None}
    info = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        free, total = torch.cuda.mem_get_info(0)
        info.update({
            "compute_capability": f"{major}.{minor}",
            "gpu_free_gib": round(free / 2**30, 2),
            "gpu_total_gib": round(total / 2**30, 2),
        })
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--framework", required=True, choices=["sglang", "vllm"])
    p.add_argument("--out", default="results/env")
    args = p.parse_args()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "glibc": platform.libc_ver()[1],
        "framework": args.framework,
        "framework_version": pkg_version(args.framework),
        "gpus": nvidia_smi(),
        **torch_info(),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = record["gpus"][0]["name"].replace(" ", "_") if record["gpus"] else "nogpu"
    path = out_dir / f"{args.framework}_{gpu}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
