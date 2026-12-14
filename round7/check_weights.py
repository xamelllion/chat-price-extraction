"""Independently verify downloaded QA weights on the first validation chats using CPU."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from prepare import make_windows
from transformers import AutoConfig, AutoModel, AutoTokenizer


@torch.inference_mode()
def check(mode, rows, tokenizer, config, threshold):
    model = torch.nn.Module()
    model.encoder = AutoModel.from_config(config, attn_implementation="sdpa")
    model.head = torch.nn.Linear(config.hidden_size, 2)
    model.load_state_dict(
        torch.load(
            f"round7/checkpoints/{mode}.pt", map_location="cpu", weights_only=True
        )
    )
    model.eval()
    best = [("NONE", float("-inf"))] * len(rows)
    windows = make_windows(rows, tokenizer, mode == "normalized", False)
    for doc, ids, loc, _ in windows:
        tokens = torch.tensor([ids])
        hidden = model.encoder(
            input_ids=tokens, attention_mask=torch.ones_like(tokens)
        ).last_hidden_state
        logits = model.head(hidden)[0].numpy()
        coords = np.asarray(loc)
        n = len(ids)
        starts = np.arange(n)[:, None]
        ends = starts + np.arange(min(n, 48))
        clipped = ends.clip(max=n - 1)
        valid = (
            (ends < n)
            & (coords[:, 0, None] >= 0)
            & (coords[:, 0, None] == coords[clipped, 0])
        )
        scores = np.where(
            valid, logits[:, 0, None] + logits[clipped, 1] - logits[0].sum(), -np.inf
        )
        a, d = np.unravel_index(scores.argmax(), scores.shape)
        margin = float(scores[a, d])
        if margin > best[doc][1] and margin >= threshold:
            turn, start, _ = loc[a]
            best[doc] = (
                rows[doc]["messages"][turn]["text"][start : loc[a + d][2]],
                margin,
            )
    with Path(f"round7/results/{mode}_val.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        saved = {r["chat_id"]: r["target_price"] for r in csv.DictReader(stream)}
    return sum(
        saved[r["chat_id"]] == value for r, (value, _) in zip(rows, best, strict=True)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with Path("data/val.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[: args.limit]
    for r in rows:
        r.pop("target")
        r["messages"] = json.loads(r.pop("payload"))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    config = AutoConfig.from_pretrained(args.tokenizer)
    cuts = json.loads(Path("round7/results/thresholds.json").read_text())["0"]
    report = {"checked": len(rows)}
    for mode in ("clean", "normalized"):
        report[mode] = check(mode, rows, tokenizer, config, cuts[mode])
        print(mode, report[mode], len(rows), flush=True)
    Path("round7/results/reload.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
