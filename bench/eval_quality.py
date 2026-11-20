"""Answer quality of each server variant on HotpotQA (EM/F1).

Runs at bounded concurrency (not a latency test): greedy decoding, natural
end of sequence (no ignore_eos), short max_tokens. Scoring follows the
official HotpotQA answer metric (normalized exact match and token F1, with
yes/no/noanswer only matching exactly).

    source env/activate.sh sglang
    python data/prepare_dataset.py --config configs/quality.yaml
    python bench/eval_quality.py --config configs/quality.yaml --framework sglang

One summary row per (GPU, framework, variant, model) goes to
results/quality/summary.csv; already-scored keys are skipped. Per-question
records go to results/raw/quality/ for paired comparison
(analysis/compare_quality.py).
"""
import argparse
import asyncio
import csv
import json
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.launch_server import serve  # noqa: E402
from bench.run_sweep import append_row, load_env_record  # noqa: E402
from data.prepare_dataset import dataset_path  # noqa: E402


# --- official HotpotQA answer metric (hotpot_evaluate_v1.py) ----------------

def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def clean_prediction(text):
    """First non-empty line, minus an 'Answer:' prefix."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    first = lines[0] if lines else ""
    return re.sub(r"^(final\s+)?answer\s*[:：]\s*", "", first, flags=re.I)


# --- generation ---------------------------------------------------------------

async def generate_all(url, model, items, max_tokens, concurrency):
    sem = asyncio.Semaphore(concurrency)
    out = []
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)

    async def one(session, item):
        async with sem:
            payload = {"model": model, "prompt": item["prompt"],
                       "max_tokens": max_tokens, "temperature": 0}
            rec = {"id": item["id"], "source_id": item.get("source_id"),
                   "answer": item["answer"], "raw": None, "pred": "",
                   "finish_reason": None, "error": None}
            try:
                async with session.post(f"{url}/v1/completions", json=payload) as r:
                    body = await r.json()
                    if r.status != 200:
                        rec["error"] = f"HTTP {r.status}: {str(body)[:200]}"
                    else:
                        choice = body["choices"][0]
                        rec["raw"] = choice["text"]
                        rec["finish_reason"] = choice.get("finish_reason")
                        rec["pred"] = clean_prediction(choice["text"])
            except Exception as e:  # scored as wrong, run continues
                rec["error"] = f"{type(e).__name__}: {e}"[:200]
            rec["em"] = exact_match(rec["pred"], rec["answer"])
            rec["f1"] = f1(rec["pred"], rec["answer"])
            out.append(rec)

    async with aiohttp.ClientSession(timeout=timeout) as s:
        await asyncio.gather(*(one(s, it) for it in items))
    return sorted(out, key=lambda r: r["id"])


def quality_key(env, framework, var, model):
    return f"{env['gpu']}|{framework}|{var['name']}|{model}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--framework", required=True, choices=["sglang", "vllm"])
    p.add_argument("--port", type=int, default=30000)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_file = dataset_path(cfg)
    if not data_file.exists():
        sys.exit(f"missing {data_file}; run data/prepare_dataset.py first")
    items = [json.loads(l) for l in open(data_file)]
    env = load_env_record(args.framework)
    ev = cfg["eval"]
    out_csv = Path(cfg["output_dir"]) / "summary.csv"
    raw_dir = Path(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists():
        done = {r["quality_key"] for r in csv.DictReader(open(out_csv))}

    for var in [v for v in cfg["variants"] if v["framework"] == args.framework]:
        model = var.get("model", cfg["model"])  # P1: quantized checkpoints
        key = quality_key(env, args.framework, var, model)
        if key in done:
            print(f"[{var['name']}] already scored, skipping")
            continue
        with serve(args.framework, model, args.port,
                   var.get("server_args", [])) as url:
            t0 = time.perf_counter()
            recs = asyncio.run(generate_all(url, model, items, ev["max_tokens"],
                                            ev["concurrency"]))
            wall = time.perf_counter() - t0
        n = len(recs)
        row = {
            "quality_key": key,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "framework": args.framework, "variant": var["name"], "model": model,
            "server_args": " ".join(var.get("server_args", [])),
            "dataset": data_file.name, **env, "num_questions": n,
            "num_errors": sum(1 for r in recs if r["error"]),
            "num_truncated": sum(1 for r in recs if r["finish_reason"] == "length"),
            "em": round(sum(r["em"] for r in recs) / n, 4),
            "f1": round(sum(r["f1"] for r in recs) / n, 4),
            "wall_s": round(wall, 1),
        }
        append_row(out_csv, row)
        safe = key.replace("|", "__").replace(" ", "_").replace("/", "_")
        with open(raw_dir / f"{safe}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"[{var['name']}] {model}: EM={row['em']} F1={row['f1']} "
              f"errors={row['num_errors']} truncated={row['num_truncated']} "
              f"({wall:.0f}s)")


if __name__ == "__main__":
    main()
