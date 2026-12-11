"""Apply the trained reader and one of the two second-stage models to new chats."""

import argparse
import csv
import json
import re
from pathlib import Path

import torch
from proposals import CHECKPOINTS, extract, load_reader
from qa import MODELS, tokenizer_for
from common import decide
from refine import Refiner, predict as refine
from rerank import Ranker, prepare, passes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["rerank", "char_cnn"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
    reader = load_reader("round1/checkpoints/base_merge/reader.pt")
    tok = tokenizer_for(MODELS["base_merge"])
    words = re.compile(Path("round1/checkpoints/catboost/words.txt").read_text(), re.I)
    features = extract(reader, tok, rows, words)
    del reader
    if args.model == "rerank":
        tok = tokenizer_for(MODELS["small"])
        model = Ranker().cuda()
        model.load_state_dict(
            torch.load(
                CHECKPOINTS / "reranker.pt", weights_only=True, map_location="cpu"
            )
        )
        scored = passes(model, prepare(rows, features, tok, False), tok.pad_token_id)
    else:
        model = Refiner().cuda()
        model.load_state_dict(
            torch.load(
                CHECKPOINTS / "refiner.pt", weights_only=True, map_location="cpu"
            )
        )
        scored = refine(model, rows, features)
    info = json.loads(Path(f"round2/results/{args.model}.json").read_text())
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(
            (r["chat_id"], p)
            for r, p in zip(rows, decide(scored, info["threshold"]), strict=True)
        )


if __name__ == "__main__":
    main()
