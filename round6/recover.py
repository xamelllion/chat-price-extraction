"""Decode the frozen ranking scores and check both models against round 1 and 2."""

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

from combine import OUT, read_predictions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round1"))
from common import decide, metrics, read_data


def price(row, item):
    (turn, a, b), _, _, _ = item
    msg = row["messages"][turn]
    assert not msg["side"]
    return msg["text"][a:b]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, help="Directory with Kaggle output files")
    source = parser.parse_args().output
    OUT.mkdir(exist_ok=True, parents=True)
    _, cal, val, _ = read_data()
    for name, rows in (("val", val), ("cal", cal)):
        with Path(f"round2/cache/{name}.pkl").open("rb") as stream:
            ids, features = pickle.load(stream)
        assert ids == [r["chat_id"] for r in rows]
        choices = json.loads((source / f"{name}.json").read_text())
        qa, rerank = [], []
        for row, (items, _), (index, score) in zip(
            rows, features, choices, strict=True
        ):
            qa.append(
                (price(row, items[0]), items[0][1])
                if items and items[0][2]
                else ("NONE", -1e9)
            )
            if index == "NONE":
                assert not items
                rerank.append(("NONE", score))
            else:
                rerank.append((price(row, items[int(index)]), score))
        for base, scores in (
            ("round1/results/base_merge", qa),
            ("round2/results/rerank", rerank),
        ):
            report = json.loads(Path(base + ".json").read_text())
            pred = decide(scores, report["threshold"])
            if name == "val":
                original = read_predictions(base + "_val.csv")
                assert pred == [original[i] for i in ids], base
            else:
                assert metrics(rows, pred) == report["calibration"], base
            print(name, base, "verified")
        if name == "cal":
            with (OUT / "cal_scores.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["chat_id", "qa", "qa_margin", "rerank", "rerank_margin"]
                )
                for key, a, b in zip(ids, qa, rerank, strict=True):
                    writer.writerow([key, *a, *b])


if __name__ == "__main__":
    main()
