"""Start an SGLang or vLLM OpenAI-compatible server, wait until healthy, stop it.

Used as a context manager by the sweep script, or run directly as a smoke test:

    python bench/launch_server.py --framework sglang --model Qwen/Qwen3-0.6B

Server flags can change between versions; check them against the pinned
version's docs when adding options.
"""
import argparse
import os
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
            wait_healthy(port, proc, timeout_s)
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
