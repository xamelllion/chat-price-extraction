"""Predict from raw CSV chats with a saved Qwen3-4B adapter."""

import argparse
import csv
import json
import re
from pathlib import Path

from experiment import (
    MODEL,
    OUT,
    REVISION,
    AutoTokenizer,
    check_text,
    decide,
    generate,
    model_for,
    prompt,
    select,
)
from proposals import extract, load_reader
from qa import MODELS, tokenizer_for


def predict(rows, mode, direct=False):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if mode == "generate":
        examples = [prompt(row, tok) for row in rows]
        raw = generate(model_for(mode, trained=True), tok, examples)
        return [check_text(row, text) for row, text in zip(rows, raw, strict=True)]

    reader = load_reader("round1/checkpoints/base_merge/reader.pt")
    words = re.compile(
        Path("round1/checkpoints/catboost/words.txt").read_text(encoding="utf-8"),
        re.IGNORECASE,
    )
    features = extract(reader, tokenizer_for(MODELS["base_merge"]), rows, words)
    del reader
    examples = [
        prompt(row, tok, items) for row, (items, _) in zip(rows, features, strict=True)
    ]
    cutoff = (
        0.0 if direct else json.loads((OUT / "select.json").read_text())["threshold"]
    )
    return decide(select(model_for(mode, trained=True), tok, examples), cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "select"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--direct", action="store_true", help="Zero margin for selector"
    )
    args = parser.parse_args()
    if args.direct and args.mode != "select":
        parser.error("--direct only applies to select")
    with args.input.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.pop("target", None)
        row["messages"] = json.loads(row.pop("payload"))
    answers = predict(rows, args.mode, args.direct)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], p) for r, p in zip(rows, answers, strict=True))


if __name__ == "__main__":
    main()
