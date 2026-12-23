"""Answer and citation quality of each server variant on HotpotQA.

The model replies "Answer: ... / Reason: ... [n]" (data/prepare_dataset.py),
the same format used as the serving workload, so quality is measured on what
would actually be served. From each reply:

  answer    the "Answer:" line, scored with the official HotpotQA metric
            (normalized exact match and token F1; yes/no only match exactly)
  citations the [n] document numbers, scored against the documents holding
            the gold supporting facts (precision, recall, F1)
  format    whether the reply followed the format at all

GSM8K (dataset kind gsm8k) is scored by its final number instead: 1 if it
equals the gold number, else 0, stored as both em and f1. It has no citations,
so the citation fields are 0.

Runs at bounded concurrency (not a latency test): greedy decoding, natural
end of sequence, max_tokens as a cap. Each reply's output length is kept,
so the bf16 run also supplies the lengths for replayed sweeps.

    source env/activate.sh sglang
    python data/prepare_dataset.py --config configs/quality.yaml
    python bench/eval_quality.py --config configs/quality.yaml --framework sglang

One summary row per (GPU, framework, variant, model, dataset) goes to
<output_dir>/summary.csv; already-scored keys are skipped. Per-question
records go to raw_dir for paired comparison (analysis/compare_quality.py).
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
import numpy as np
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


# --- parsing the reply --------------------------------------------------------

ANSWER_RE = re.compile(r"^\s*answer\s*[:：]\s*(.*)$", re.I | re.M)
REASON_RE = re.compile(r"^\s*reason\s*[:：]\s*(.*)", re.I | re.M | re.S)


def parse_reply(text):
    """-> (answer, reason, format_ok). Without an 'Answer:' line the first
    non-empty line is taken as the answer and the reply counts as off-format."""
    m = ANSWER_RE.search(text)
    r = REASON_RE.search(text)
    if m:
        answer, ok = m.group(1).strip(), r is not None
    else:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        answer, ok = (lines[0] if lines else ""), False
    reason = r.group(1).strip() if r else text
    return answer, reason, ok


def citation_scores(reason, gold_docs, num_docs=10):
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", reason) if 1 <= int(n) <= num_docs}
    gold = set(gold_docs)
    hit = len(cited & gold)
    prec = hit / len(cited) if cited else 0.0
    rec = hit / len(gold) if gold else 0.0
    f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f, sorted(cited)


NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"
FINAL_RE = re.compile(r"answer[^\w-]*(" + NUM + ")", re.I)


def parse_number(text):
    """-> (number or None, format_ok). The number on the last "Answer:" line,
    or the last number in the reply (off-format) when there is none."""
    hits, ok = FINAL_RE.findall(text), True
    if not hits:
        hits, ok = re.findall(NUM, text), False
    return (float(re.sub(r"[$,]", "", hits[-1])) if hits else None), ok


# --- generation ---------------------------------------------------------------

async def generate_all(url, model, items, max_tokens, concurrency, numeric=False):
    sem = asyncio.Semaphore(concurrency)
    out = []
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)

    async def one(session, item):
        async with sem:
            payload = {"model": model, "prompt": item["prompt"],
                       "max_tokens": max_tokens, "temperature": 0}
            rec = {"id": item["id"], "source_id": item.get("source_id"),
                   "answer": item["answer"], "gold_docs": item.get("gold_docs", []),
                   "raw": None, "pred": "", "cited": [], "format_ok": False,
                   "output_tokens": None, "finish_reason": None, "error": None}
            try:
                async with session.post(f"{url}/v1/completions", json=payload) as r:
                    body = await r.json()
                    if r.status != 200:
                        rec["error"] = f"HTTP {r.status}: {str(body)[:200]}"
                    else:
                        choice = body["choices"][0]
                        rec["raw"] = choice["text"]
                        rec["finish_reason"] = choice.get("finish_reason")
                        rec["output_tokens"] = (body.get("usage") or {}).get("completion_tokens")
            except Exception as e:  # scored as wrong, run continues
                rec["error"] = f"{type(e).__name__}: {e}"[:200]
            if numeric:
                num, rec["format_ok"] = parse_number(rec["raw"] or "")
                rec["pred"] = "" if num is None else f"{num:g}"
                hit = num is not None and abs(num - float(rec["answer"].replace(",", ""))) < 1e-6
                rec["em"] = rec["f1"] = float(hit)
                rec["cite_p"] = rec["cite_r"] = rec["cite_f1"] = 0.0
                out.append(rec)
                return
            answer, reason, ok = parse_reply(rec["raw"] or "")
            rec["pred"], rec["format_ok"] = answer, ok
            rec["em"] = exact_match(answer, rec["answer"])
            rec["f1"] = f1(answer, rec["answer"])
            (rec["cite_p"], rec["cite_r"], rec["cite_f1"],
             rec["cited"]) = citation_scores(reason, rec["gold_docs"])
            out.append(rec)

    async with aiohttp.ClientSession(timeout=timeout) as s:
        await asyncio.gather(*(one(s, it) for it in items))
    return sorted(out, key=lambda r: r["id"])


def quality_key(env, framework, var, model, dataset):
    return f"{env['gpu']}|{framework}|{var['name']}|{model}|{dataset}"


def raw_name(key):
    return key.replace("|", "__").replace(" ", "_").replace("/", "_").removesuffix(".jsonl")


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
        key = quality_key(env, args.framework, var, model, data_file.name)
        if key in done:
            print(f"[{var['name']}] already scored, skipping")
            continue
        with serve(args.framework, model, args.port,
                   var.get("server_args", [])) as url:
            t0 = time.perf_counter()
            recs = asyncio.run(generate_all(url, model, items, ev["max_tokens"],
                                            ev["concurrency"],
                                            numeric=cfg["dataset"]["kind"] == "gsm8k"))
            wall = time.perf_counter() - t0
        n = len(recs)
        outs = [r["output_tokens"] for r in recs if r["output_tokens"]]
        mean = lambda k: round(sum(r[k] for r in recs) / n, 4)  # noqa: E731
        row = {
            "quality_key": key,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "framework": args.framework, "variant": var["name"], "model": model,
            "server_args": " ".join(var.get("server_args", [])),
            "dataset": data_file.name, **env, "num_questions": n,
            "num_errors": sum(1 for r in recs if r["error"]),
            "num_truncated": sum(1 for r in recs if r["finish_reason"] == "length"),
            "format_ok": mean("format_ok"),
            "em": mean("em"), "f1": mean("f1"),
            "cite_p": mean("cite_p"), "cite_r": mean("cite_r"), "cite_f1": mean("cite_f1"),
            "output_tokens_mean": round(float(np.mean(outs)), 1) if outs else None,
            "output_tokens_p95": float(np.percentile(outs, 95)) if outs else None,
            "wall_s": round(wall, 1),
        }
        append_row(out_csv, row)
        with open(raw_dir / f"{raw_name(key)}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"[{var['name']}] {model}: F1={row['f1']} EM={row['em']} "
              f"cite_F1={row['cite_f1']} format_ok={row['format_ok']} "
              f"out_tokens mean/p95={row['output_tokens_mean']}/{row['output_tokens_p95']} "
              f"truncated={row['num_truncated']} errors={row['num_errors']} ({wall:.0f}s)")
        print(f"  raw: {raw_dir / (raw_name(key) + '.jsonl')}")


if __name__ == "__main__":
    main()
