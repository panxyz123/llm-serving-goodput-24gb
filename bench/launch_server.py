"""Start an SGLang or vLLM OpenAI-compatible server, wait until healthy, stop it.

Used as a context manager by the sweep script, or run directly as a smoke test:

    python bench/launch_server.py --framework sglang --model Qwen/Qwen3-0.6B

Server flags can change between versions; check them against the pinned
version's docs when adding options.
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import requests


def build_cmd(framework, model, port, extra_args):
    if framework == "sglang":
        cmd = [sys.executable, "-m", "sglang.launch_server",
               "--model-path", model, "--port", str(port),
               "--enable-metrics"]
    elif framework == "vllm":
        cmd = ["vllm", "serve", model, "--port", str(port)]
    else:
        raise ValueError(f"unknown framework: {framework}")
    return cmd + list(extra_args)


ERROR_RE = re.compile(r"(Error|error:|fatal|Assert|Traceback|requires)")


def print_log_excerpt(log_path, context=3, tail=20):
    """On a failed start, show the first error (the root cause, usually)
    with some context, then the end of the log."""
    try:
        lines = Path(log_path).read_text(errors="replace").splitlines()
    except OSError:
        return
    print(f"----- {log_path} -----", file=sys.stderr)
    first = next((i for i, l in enumerate(lines) if ERROR_RE.search(l)), None)
    if first is not None:
        lo, hi = max(0, first - context), min(len(lines), first + context + 1)
        print(f"first error at line {first + 1}:", file=sys.stderr)
        for l in lines[lo:hi]:
            print("  " + l, file=sys.stderr)
        print("...", file=sys.stderr)
    print(f"last {tail} lines:", file=sys.stderr)
    for l in lines[-tail:]:
        print("  " + l, file=sys.stderr)
    print("-" * 40, file=sys.stderr)


def wait_healthy(port, proc, timeout_s):
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except requests.ConnectionError:
            pass
        time.sleep(2)
    raise TimeoutError(f"server not healthy after {timeout_s}s")


@contextmanager
def serve(framework, model, port=30000, extra_args=(), log_dir="logs",
          timeout_s=600):
    """Yield the base URL of a running server; always shut it down."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / f"{framework}_{int(time.time())}.log"
    cmd = build_cmd(framework, model, port, extra_args)
    print("launch:", " ".join(cmd))
    print("log:", log_path)
    with open(log_path, "w") as log:
        # New process group so the whole server tree can be stopped together.
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            try:
                wait_healthy(port, proc, timeout_s)
            except (RuntimeError, TimeoutError):
                log.flush()
                print_log_excerpt(log_path)
                raise
            yield f"http://127.0.0.1:{port}"
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)


def smoke_test(base_url, model):
    r = requests.post(f"{base_url}/v1/completions", json={
        "model": model, "prompt": "The capital of France is",
        "max_tokens": 16, "temperature": 0,
    }, timeout=60)
    r.raise_for_status()
    print("completion:", r.json()["choices"][0]["text"].strip())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--framework", required=True, choices=["sglang", "vllm"])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--timeout", type=int, default=600)
    args, extra = p.parse_known_args()

    with serve(args.framework, args.model, args.port, extra,
               timeout_s=args.timeout) as url:
        smoke_test(url, args.model)
    print("server stopped")


if __name__ == "__main__":
    main()
