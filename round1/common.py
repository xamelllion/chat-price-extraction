"""Shared split, NONE calibration, exact-match scoring and CSV output."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def read_data():
    def read(name):
        with open(f"data/{name}.csv", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            payload = row.pop("payload")
            row["key"] = hashlib.sha256(payload.encode()).hexdigest()
            row["messages"] = json.loads(payload)
        return rows

    train, val, test = map(read, ("train", "val", "test"))
    held_out = {r["key"] for r in val}
    train = [r for r in train if r["key"] not in held_out]
    groups = {r["key"]: (r["vertical"], r["target"] != "NONE") for r in train}
    keys = list(groups)
    _, calib = train_test_split(
        keys, test_size=0.12, random_state=42, stratify=[str(groups[k]) for k in keys]
    )
    calib = set(calib)
    return (
        [r for r in train if r["key"] not in calib],
        [r for r in train if r["key"] in calib],
        val,
        test,
    )


def metrics(rows, predictions):
    result = {}
    for v in VERTICALS:
        pairs = [
            (r["target"], p)
            for r, p in zip(rows, predictions, strict=True)
            if r["vertical"] == v
        ]
        t = sum(a != "NONE" for a, _ in pairs)
        p = sum(b != "NONE" for _, b in pairs)
        c = sum(a == b and a != "NONE" for a, b in pairs)
        result[v] = {"C": c, "P": p, "T": t, "F1": 2 * c / (p + t) if p + t else 0}
    result["macro"] = sum(row["F1"] for row in result.values()) / 4
    return result


def decide(scored, threshold):
    return [s if score >= threshold else "NONE" for s, score in scored]


def finish(name, splits, scores, seconds, metadata):
    calib, val, test = splits
    cal, valid, blind = scores
    thresholds = np.unique(
        np.quantile([p for s, p in cal if s != "NONE"], np.linspace(0, 1, 401))
    )
    threshold = max(thresholds, key=lambda x: metrics(calib, decide(cal, x))["macro"])
    out = Path("round1/results")
    out.mkdir(parents=True, exist_ok=True)
    for label, rows, scored in (("val", val, valid), ("test", test, blind)):
        preds = decide(scored, threshold)
        with (out / f"{name}_{label}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["chat_id", "target_price"])
            writer.writerows(
                (r["chat_id"], p) for r, p in zip(rows, preds, strict=True)
            )
    report = dict(
        model=name,
        seconds=seconds,
        threshold=float(threshold),
        calibration=metrics(calib, decide(cal, threshold)),
        validation=metrics(val, decide(valid, threshold)),
        **metadata,
    )
    (out / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)
