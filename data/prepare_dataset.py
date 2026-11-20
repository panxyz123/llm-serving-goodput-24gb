"""Build a deterministic prompt set for a config.

Kinds:
  synthetic  Random token ids from the model's vocabulary, decoded to text,
             so every prompt has about input_len tokens and no shared prefix
             (no prefix cache hits). P0 timing only: it has no answers, and
             speculation acceptance on random text is meaningless.
  hotpotqa   HotpotQA distractor setting: each question comes with 10
             paragraphs (2 gold + 8 retrieved distractors), like a RAG prompt
             with noisy retrieval. The model answers in a fixed format, a
             short answer plus a reason that cites documents by number, so one
             output is scored for the answer (EM/F1) and for its citations
             (against the gold paragraphs), and the same prompts are the
             realistic serving workload.

Prompts are shuffled with `seed` and the first num_prompts kept, so a
smaller set is always a prefix of a larger one (the 200-prompt sweep set is
inside the 1,000-question quality set).

Length replay (optional): `lengths_from: <raw quality jsonl>` sets each
prompt's output_len to the output length recorded there, e.g. bf16's own
natural lengths, so other variants can be swept on exactly the same work.

Usage: python data/prepare_dataset.py --config configs/quality.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

PROMPT_VERSION = "ar1"  # answer + reason with citations; bump if the text changes
RAG_INSTRUCTION = (
    "Answer the question using only the documents below. Reply in exactly "
    "this format, with no other text:\n"
    "Answer: <the answer: a short phrase, or yes or no>\n"
    "Reason: <one or two sentences, citing the supporting documents by "
    "number, like [2][5]>"
)


def dataset_path(cfg):
    d = cfg["dataset"]
    model = cfg["model"].replace("/", "_")
    if d["kind"] == "synthetic":  # name kept stable: P0 rows reference it
        return Path("data") / (f"{d['kind']}_{model}_in{d['input_len']}"
                               f"_out{d['output_len']}_n{d['num_prompts']}"
                               f"_s{d['seed']}.jsonl")
    n = d.get("num_prompts") or "all"
    replay = "_replay-" + Path(d["lengths_from"]).stem[:40] if d.get("lengths_from") else ""
    return Path("data") / (f"{d['kind']}-{PROMPT_VERSION}_{d.get('split', 'validation')}"
                           f"_{model}_out{d['output_len']}_n{n}_s{d['seed']}{replay}.jsonl")


def synthetic(cfg, tok):
    d = cfg["dataset"]
    special = set(tok.all_special_ids)
    vocab = [i for i in range(tok.vocab_size) if i not in special]
    rng = np.random.default_rng(d["seed"])
    for i in range(d["num_prompts"]):
        ids = rng.choice(vocab, size=d["input_len"]).tolist()
        text = tok.decode(ids)
        yield {"id": i, "prompt": text,
               "prompt_tokens": len(tok.encode(text, add_special_tokens=False)),
               "output_len": d["output_len"]}


def format_hotpot_context(context):
    """context = {"title": [...], "sentences": [[...], ...]} -> numbered docs."""
    docs = []
    for k, (title, sents) in enumerate(zip(context["title"], context["sentences"]), 1):
        docs.append(f"[{k}] {title}\n{''.join(sents).strip()}")
    return "\n\n".join(docs)


def gold_doc_numbers(row):
    """1-based numbers of the documents holding the supporting facts."""
    gold = set(row["supporting_facts"]["title"])
    return sorted(k for k, t in enumerate(row["context"]["title"], 1) if t in gold)


def build_rag_prompt(tok, context_text, question):
    messages = [{"role": "user", "content":
                 f"{RAG_INSTRUCTION}\n\nDocuments:\n{context_text}\n\n"
                 f"Question: {question}"}]
    # Qwen3 thinks by default; a <think> block would distort both latency
    # and scoring, so render the non-thinking chat template here and send
    # the result as a plain completion prompt.
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True,
                                   enable_thinking=False)


def hotpotqa(cfg, tok):
    from datasets import load_dataset

    d = cfg["dataset"]
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor",
                      split=d.get("split", "validation"))
    ds = ds.shuffle(seed=d["seed"])
    if d.get("num_prompts"):
        ds = ds.select(range(d["num_prompts"]))
    replay = None
    if d.get("lengths_from"):
        replay = {}
        for l in open(d["lengths_from"]):
            r = json.loads(l)
            replay[r["source_id"]] = r["output_tokens"]
    for i, row in enumerate(ds):
        prompt = build_rag_prompt(tok, format_hotpot_context(row["context"]),
                                  row["question"])
        out_len = d["output_len"]
        if replay is not None:
            if not replay.get(row["id"]):
                raise SystemExit(f"no recorded length for {row['id']} in {d['lengths_from']}")
            out_len = replay[row["id"]]
        yield {"id": i, "source_id": row["id"], "prompt": prompt,
               "prompt_tokens": len(tok.encode(prompt, add_special_tokens=False)),
               "output_len": out_len, "answer": row["answer"],
               "gold_docs": gold_doc_numbers(row),
               "type": row["type"], "level": row["level"]}


KINDS = {"synthetic": synthetic, "hotpotqa": hotpotqa}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))

    kind = cfg["dataset"]["kind"]
    if kind not in KINDS:
        raise NotImplementedError(f"dataset kind {kind!r} not implemented")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])

    out = dataset_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(KINDS[kind](cfg, tok))
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lens = [r["prompt_tokens"] for r in rows]
    print(f"wrote {out}: {len(rows)} prompts, prompt tokens min/mean/p95/max = "
          f"{min(lens)}/{np.mean(lens):.0f}/{np.percentile(lens, 95):.0f}/{max(lens)}")
    outs = [r["output_len"] for r in rows]
    if len(set(outs)) > 1:
        print(f"  replayed output tokens mean/p95/max = "
              f"{np.mean(outs):.0f}/{np.percentile(outs, 95):.0f}/{max(outs)}")


if __name__ == "__main__":
    main()
