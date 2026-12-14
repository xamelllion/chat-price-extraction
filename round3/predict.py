"""Run the saved QA reader and the LoRA selector on raw chat CSV rows."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "round2"), str(ROOT / "round1")]
from common import decide
from proposals import extract, load_reader
from qa import MODELS, tokenizer_for
from selector import OUT, encode_prompt, load_model, score, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--direct", action="store_true", help="Use zero margin for NONE"
    )
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
    reader = load_reader("round1/checkpoints/base_merge/reader.pt")
    tok = tokenizer_for(MODELS["base_merge"])
    words = re.compile(
        Path("round1/checkpoints/catboost/words.txt").read_text(), re.IGNORECASE
    )
    features = extract(reader, tok, rows, words)
    del reader
    tok = tokenizer()
    prompts = [
        encode_prompt(row, items, tok)
        for row, (items, _) in zip(rows, features, strict=True)
    ]
    threshold = (
        0.0 if args.direct else json.loads((OUT / "qwen.json").read_text())["threshold"]
    )
    answers = decide(score(load_model(False), tok, prompts), threshold)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], p) for r, p in zip(rows, answers, strict=True))


if __name__ == "__main__":
    main()
