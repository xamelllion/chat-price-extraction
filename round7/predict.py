"""Run round 7 on raw chats with CUDA. Other models are optional for confident answers."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from decision import NONE, confidence, decide_row, unpack
from prepare import make_windows
from worker import top_spans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))
from common import decide
from proposals import extract, load_reader
from qa import MODELS, tokenizer_for
from rerank import Ranker, passes, prepare

V7 = Path("round7")


def infer_reader(rows, tok, mode):
    windows = [
        (doc, ids, [0] * len(ids), np.asarray(loc, dtype=np.int32), gold)
        for doc, ids, loc, gold in make_windows(rows, tok, mode == "normalized", False)
    ]
    model = load_reader(V7 / "checkpoints" / f"{mode}.pt")
    raw = top_spans(model, windows, tok.pad_token_id, len(rows))
    return [unpack(r, spans) for r, spans in zip(rows, raw, strict=True)]


def opinions_for(rows, tok, clean_cut):
    clean = [confidence(v, clean_cut)[0] for v in infer_reader(rows, tok, "clean")]
    reader = load_reader("round1/checkpoints/base_merge/reader.pt")
    words = re.compile(
        Path("round1/checkpoints/catboost/words.txt").read_text(encoding="utf-8"),
        re.IGNORECASE,
    )
    features = extract(reader, tok, rows, words)
    del reader
    qa = []
    for row, (items, _) in zip(rows, features, strict=True):
        if not items or not items[0][2]:
            qa.append((NONE, -1e9))
            continue
        (turn, a, b), score, _, _ = items[0]
        qa.append((row["messages"][turn]["text"][a:b], score))
    q_cut = json.loads(Path("round1/results/base_merge.json").read_text())["threshold"]
    r_cut = json.loads(Path("round2/results/rerank.json").read_text())["threshold"]
    small = tokenizer_for(MODELS["small"])
    rank = Ranker()
    rank.load_state_dict(
        torch.load(
            "round2/checkpoints/reranker.pt", weights_only=True, map_location="cpu"
        )
    )
    ranked = passes(
        rank.cuda(), prepare(rows, features, small, False), small.pad_token_id
    )
    return list(zip(decide(qa, q_cut), decide(ranked, r_cut), clean, strict=True))


def predict(rows, mode="full"):
    tok = tokenizer_for(MODELS["base_merge"])
    cuts = json.loads((V7 / "results/thresholds.json").read_text())["0"]
    if mode == "clean":
        return [
            confidence(x, cuts["clean"])[0] for x in infer_reader(rows, tok, "clean")
        ]
    spans = infer_reader(rows, tok, "normalized")
    cutoff = cuts["normalized"]
    ids = [
        i
        for i, s in enumerate(spans)
        if mode == "vote" or (mode in ("full", "gated") and confidence(s, cutoff)[3])
    ]
    opinions = {}
    if ids:
        opinions = dict(
            zip(
                ids,
                opinions_for([rows[i] for i in ids], tok, cuts["clean"]),
                strict=True,
            )
        )
    return [
        decide_row(row, spans[i], cutoff, opinions.get(i, ()))[0][mode]
        for i, row in enumerate(rows)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode",
        choices=("clean", "normalized", "rules", "vote", "gated", "full"),
        default="full",
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output file")
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["chat_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate chat_id")
    for row in rows:
        row.pop("target", None)
        row["messages"] = json.loads(row.pop("payload"))
    answers = predict(rows, args.mode)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], p) for r, p in zip(rows, answers, strict=True))


if __name__ == "__main__":
    main()
