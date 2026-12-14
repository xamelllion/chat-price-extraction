"""Validate the submission format and score exact buyer spans when labels exist."""

import argparse
import csv
import json
from pathlib import Path

from .combine import read_predictions

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def read_chats(path, *, unique=True):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: no chats")
    seen = set()
    for row in rows:
        key = row["chat_id"]
        if not key or (unique and key in seen):
            raise ValueError(f"{path}: missing or duplicate chat_id {key!r}")
        if row["vertical"] not in VERTICALS:
            raise ValueError(f"{path}: unknown vertical for {key}")
        seen.add(key)
        row["messages"] = json.loads(row["payload"])
    return rows


def metrics(rows, predictions):
    result = {}
    pairs = list(zip(rows, predictions, strict=True))
    for vertical in VERTICALS:
        group = [(r["target"], p) for r, p in pairs if r["vertical"] == vertical]
        c = sum(t == p != "NONE" for t, p in group)
        n = sum((t != "NONE") + (p != "NONE") for t, p in group)
        result[vertical] = 2 * c / n if n else 0.0
    result["macro_F1"] = sum(result.values()) / len(VERTICALS)
    return result


def verify(rows, predictions):
    if {r["chat_id"] for r in rows} != predictions.keys():
        raise ValueError("Prediction IDs do not match the input chats")
    for row in rows:
        key = row["chat_id"]
        text = predictions[key]
        if text != "NONE" and not any(
            not m["side"] and text in m["text"] for m in row["messages"]
        ):
            raise ValueError(f"{key}: price missing from buyer messages")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chats", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = read_chats(args.chats)
    answers = read_predictions(args.predictions)
    verify(rows, answers)
    print(f"{len(rows)} chats validated")
    if "target" in rows[0]:
        report = metrics(rows, [answers[r["chat_id"]] for r in rows])
        for name, value in report.items():
            print(f"{name:10} {value:.6f}")


if __name__ == "__main__":
    main()
