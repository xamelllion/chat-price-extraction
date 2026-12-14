"""Common I/O for deployment. Input and output strings must be preserved exactly."""

import csv
import json
from pathlib import Path


def read_chats(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [
            {
                "chat_id": r["chat_id"],
                "vertical": r["vertical"],
                "messages": json.loads(r["payload"]),
            }
            for r in csv.DictReader(stream, strict=True)
        ]


def validate(rows, answers, unique=True):
    ids = set()
    for r, p in zip(rows, answers, strict=True):
        i = r["chat_id"]
        if not i or (unique and i in ids):
            raise ValueError(f"Missing or duplicate chat_id: {i!r}")
        ids.add(i)
        if (
            not isinstance(p, str)
            or not p.strip()
            or (
                p != "NONE"
                and not any(p in m["text"] for m in r["messages"] if not m["side"])
            )
        ):
            raise ValueError(f"Not a verbatim buyer answer for chat_id {i}")


def write_predictions(path, rows, answers):
    validate(rows, answers)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], v) for r, v in zip(rows, answers, strict=True))


def read_predictions(path, rows):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        lines = csv.reader(stream, strict=True)
        if next(lines) != ["chat_id", "target_price"]:
            raise ValueError("Invalid submission header")
        pairs = list(lines)
    by_id = {i: p for i, p in pairs}
    if len(by_id) != len(pairs) or set(by_id) != {r["chat_id"] for r in rows}:
        raise ValueError("Inconsistent chat IDs")
    answers = [by_id[r["chat_id"]] for r in rows]
    validate(rows, answers)
    return answers
