"""Build a deterministic prompt set for a sweep config.

synthetic: random token ids from the model's vocabulary, decoded to text,
so every prompt has about input_len tokens and no shared prefix (no prefix
cache hits). Good for P0 timing; useless for speculation (acceptance on
random text is meaningless), so P2 needs real data.

Usage: python data/prepare_dataset.py --config configs/p0.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def dataset_path(cfg):
    d = cfg["dataset"]
    model = cfg["model"].replace("/", "_")
    return Path("data") / (f"{d['kind']}_{model}_in{d['input_len']}"
                           f"_out{d['output_len']}_n{d['num_prompts']}"
                           f"_s{d['seed']}.jsonl")


def synthetic(cfg):
    from transformers import AutoTokenizer

    d = cfg["dataset"]
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    special = set(tok.all_special_ids)
    vocab = [i for i in range(tok.vocab_size) if i not in special]
    rng = np.random.default_rng(d["seed"])
    for i in range(d["num_prompts"]):
        ids = rng.choice(vocab, size=d["input_len"]).tolist()
        text = tok.decode(ids)
        yield {"id": i, "prompt": text,
               "prompt_tokens": len(tok.encode(text, add_special_tokens=False)),
               "output_len": d["output_len"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))

    kind = cfg["dataset"]["kind"]
    if kind != "synthetic":
        raise NotImplementedError(f"dataset kind {kind!r} not implemented yet")

    out = dataset_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        rows = list(synthetic(cfg))
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lens = [r["prompt_tokens"] for r in rows]
    print(f"wrote {out}: {len(rows)} prompts, "
          f"tokens min/mean/max = {min(lens)}/{np.mean(lens):.0f}/{max(lens)}")


if __name__ == "__main__":
    main()
