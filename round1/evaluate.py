"""Recompute the official score by chat_id and validate both prediction files."""

import csv
import json
from pathlib import Path

OUT = Path("round1/results")
VERTICALS = ("Goods", "Transport", "Realty", "Services")
MODELS = ("catboost", "rubert", "small", "base_merge")


def by_id(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lookup = {r["chat_id"]: r for r in rows}
    assert len(rows) == len(lookup), f"Duplicate chat_id in {path}"
    return lookup


def verify(name, split, source, directory=OUT):
    path = directory / f"{name}_{split}.csv"
    pred = by_id(path)
    assert source.keys() == pred.keys(), f"Different chat IDs in {path}"
    for i, row in pred.items():
        assert list(row) == ["chat_id", "target_price"]
        text = row["target_price"]
        assert text and (
            text == "NONE"
            or any(
                not m["side"] and text in m["text"]
                for m in json.loads(source[i]["payload"])
            )
        ), (path, i, text)
    return pred


def main():
    val, test = by_id("data/val.csv"), by_id("data/test.csv")
    table = []
    for model in MODELS:
        pred = verify(model, "val", val)
        verify(model, "test", test)
        log = json.loads((OUT / f"{model}.json").read_text())
        record = {"model": model}
        for v in VERTICALS:
            rows = [
                (r["target"], pred[i]["target_price"])
                for i, r in val.items()
                if r["vertical"] == v
            ]
            c = sum(t == p and t != "NONE" for t, p in rows)
            p = sum(p != "NONE" for _, p in rows)
            t = sum(t != "NONE" for t, _ in rows)
            f1 = 2 * c / (p + t)
            assert log["validation"][v] == {"C": c, "P": p, "T": t, "F1": f1}
            record[v] = f1
        record["macro_F1"] = sum(record[v] for v in VERTICALS) / 4
        record["train_seconds"] = log["seconds"]
        table.append(record)
    table.sort(key=lambda r: r["macro_F1"], reverse=True)
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "macro_F1", *VERTICALS, "train_seconds"]
        )
        writer.writeheader()
        writer.writerows(table)
    print((OUT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
