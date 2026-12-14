"""Validate saved CSVs and compare Qwen with the two previous leaders."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "round2"), str(ROOT / "round1")]
from common import VERTICALS, metrics
from evaluate import by_id, verify
from score_results import confidence

OUT = Path("round3/results")


def save_direct(split):
    scores = by_id(OUT / f"qwen_{split}_scores.csv")
    with (OUT / f"direct_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for chat_id, row in scores.items():
            value = row["best_candidate"] if float(row["margin"]) >= 0 else "NONE"
            writer.writerow([chat_id, value])


def main():
    save_direct("val")
    save_direct("test")
    val = by_id("data/val.csv")
    test = by_id("data/test.csv")
    gold = list(val.values())
    answers = {}
    table = []
    for name, directory in [
        ("base_merge", "round1"),
        ("rerank", "round2"),
        ("qwen", "round3"),
        ("direct", "round3"),
    ]:
        root = Path(directory) / "results"
        predictions = verify(name, "val", val, root)
        verify(name, "test", test, root)
        pred = [predictions[k]["target_price"] for k in val]
        answers[name] = pred
        m = metrics(gold, pred)
        report = "qwen" if name == "direct" else name
        key = "validation_uncalibrated" if name == "direct" else "validation"
        assert m == json.loads((root / f"{report}.json").read_text())[key]
        table.append(
            {
                "model": name,
                "macro_F1": m["macro"],
                **{v: m[v]["F1"] for v in VERTICALS},
                "exact_price": sum(m[v]["C"] for v in VERTICALS),
                "false_positive": sum(
                    r["target"] == "NONE" and p != "NONE" for r, p in zip(gold, pred)
                ),
                "missed": sum(
                    r["target"] != "NONE" and p == "NONE" for r, p in zip(gold, pred)
                ),
                "wrong_price": sum(
                    r["target"] != "NONE" and p != "NONE" and p != r["target"]
                    for r, p in zip(gold, pred)
                ),
            }
        )
    differences = {}
    for variant in ("qwen", "direct"):
        differences[variant] = {}
        for name in ("base_merge", "rerank"):
            old, new = answers[name], answers[variant]
            differences[variant][name] = {
                "delta_CI95": confidence(gold, old, new),
                "fixed": sum(a != b == r["target"] for r, a, b in zip(gold, old, new)),
                "lost": sum(b != a == r["target"] for r, a, b in zip(gold, old, new)),
            }
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    (OUT / "comparison.json").write_text(json.dumps(differences, indent=2))
    print((OUT / "metrics.csv").read_text(), differences)


if __name__ == "__main__":
    main()
