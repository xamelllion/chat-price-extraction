"""Recompute exact F1 from CSVs and compare paired errors against BaseTripleMerge."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round1"))
from common import VERTICALS, metrics
from evaluate import by_id, verify

OUT = Path("round2/results")


def confidence(observed, old, new):
    rng = np.random.default_rng(42)
    reps = 5000
    delta = np.zeros(reps)
    for v in VERTICALS:
        ids = [i for i, r in enumerate(observed) if r["vertical"] == v]
        gold = np.array([observed[i]["target"] for i in ids])
        pairs = []
        for predicted in (old, new):
            pred = np.array([predicted[i] for i in ids])
            pairs.append(
                np.stack(
                    ((gold == pred) & (gold != "NONE"), gold != "NONE", pred != "NONE"),
                    axis=1,
                )
            )
        values = np.stack(pairs, axis=1)
        for k in range(0, reps, 100):
            sample = rng.integers(len(ids), size=(100, len(ids)))
            c, t, p = values[sample].sum(axis=1).transpose(2, 0, 1)
            scores = 2 * c / np.maximum(t + p, 1)
            delta[k : k + 100] += (scores[:, 1] - scores[:, 0]) / 4
    return np.quantile(delta, [0.025, 0.975]).tolist()


def main():
    val, test = by_id("data/val.csv"), by_id("data/test.csv")
    gold = list(val.values())
    rows, details = [], {}
    for model in ["base_merge", "rerank", "char_cnn", "suffix_control"]:
        root = Path("round1/results") if model == "base_merge" else OUT
        pred = verify(model, "val", val, root)
        verify(model, "test", test, root)
        report = json.loads((root / f"{model}.json").read_text())
        answers = [pred[k]["target_price"] for k in val]
        score = metrics(gold, answers)
        assert score == report["validation"]
        if model == "base_merge":
            base = answers
        rows.append(
            {
                "model": model,
                "macro_F1": score["macro"],
                **{v: score[v]["F1"] for v in VERTICALS},
            }
        )
        same_digits = lambda a, b: (
            bool(re.search(r"\d", a)) and re.findall(r"\d", a) == re.findall(r"\d", b)
        )
        details[model] = {
            "delta_CI95": confidence(gold, base, answers)
            if model != "base_merge"
            else [0, 0],
            "changed": sum(a != b for a, b in zip(base, answers)),
            "fixed_price": sum(
                a != b and b == r["target"] != "NONE"
                for r, a, b in zip(gold, base, answers)
            ),
            "lost_price": sum(
                a != b and a == r["target"] != "NONE"
                for r, a, b in zip(gold, base, answers)
            ),
            "fixed_false_positive_NONE": sum(
                r["target"] == b == "NONE" and a != b
                for r, a, b in zip(gold, base, answers)
            ),
            "new_false_positive_NONE": sum(
                r["target"] == a == "NONE" and a != b
                for r, a, b in zip(gold, base, answers)
            ),
            "fixed_baseline_same_digits_wrong_string": sum(
                same_digits(a, r["target"]) and a != b == r["target"]
                for r, a, b in zip(gold, base, answers)
            ),
            "baseline_same_digits_wrong_string": sum(
                same_digits(a, r["target"]) and a != r["target"]
                for r, a in zip(gold, base)
            ),
        }
    with (OUT / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "comparison.json").write_text(json.dumps(details, indent=2))
    print((OUT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
