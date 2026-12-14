"""Run QA, generate scored prompts as in round 3 and apply the round 5 adapter."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round4"))
import experiment
from common import decide
from proposals import extract, load_reader
from qa import MODELS, tokenizer_for
from selector import encode_prompt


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
        row.pop("target", None)
        row["messages"] = json.loads(row.pop("payload"))
    reader = load_reader("round1/checkpoints/base_merge/reader.pt")
    words = re.compile(
        Path("round1/checkpoints/catboost/words.txt").read_text(encoding="utf-8"),
        re.IGNORECASE,
    )
    features = extract(reader, tokenizer_for(MODELS["base_merge"]), rows, words)
    del reader
    tok = experiment.AutoTokenizer.from_pretrained(
        experiment.MODEL, revision=experiment.REVISION
    )
    prompts = [
        encode_prompt(row, items, tok)
        for row, (items, _) in zip(rows, features, strict=True)
    ]
    experiment.WEIGHTS = Path("round5/checkpoints")
    scored = experiment.select(
        experiment.model_for("adapter", trained=True), tok, prompts
    )
    threshold = (
        0.0
        if args.direct
        else json.loads(Path("round5/results/qa.json").read_text())["threshold"]
    )
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(
            (row["chat_id"], p)
            for row, p in zip(rows, decide(scored, threshold), strict=True)
        )


if __name__ == "__main__":
    main()
