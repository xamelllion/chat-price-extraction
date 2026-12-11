"""Apply one of the trained models to an unlabeled chat CSV."""

import argparse
import csv
import json
import re
from pathlib import Path

from common import decide


def rules_scores(rows, checkpoint):
    from catboost import CatBoostRanker
    from rules import predict

    model = CatBoostRanker()
    model.load_model(str(checkpoint / "model.cbm"))
    words = re.compile((checkpoint / "words.txt").read_text(), re.IGNORECASE)
    return predict(model, rows, words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["catboost", "rubert", "small", "base_merge"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    checkpoint = base / "checkpoints" / args.model
    report = json.loads((base / "results" / f"{args.model}.json").read_text())
    with args.input.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
    if args.model == "catboost":
        scored = rules_scores(rows, checkpoint)
    else:
        import torch
        from qa import Reader, encode, predict, tokenizer_for

        tok = tokenizer_for(report["backbone"])
        model = Reader(report["backbone"])
        model.load_state_dict(
            torch.load(checkpoint / "reader.pt", map_location="cpu", weights_only=True)
        )
        scored = predict(model.cuda(), rows, encode(rows, tok), tok.pad_token_id)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(
            (r["chat_id"], p)
            for r, p in zip(rows, decide(scored, report["threshold"]), strict=True)
        )


if __name__ == "__main__":
    main()
