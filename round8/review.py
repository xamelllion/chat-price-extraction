"""Internal evaluation only. Never use official val to select a threshold."""

import argparse
import csv
import json

import numpy as np
from collect import OUT, load, read_data
from common import VERTICALS, metrics


def answers(proposals, cut=0.0):
    return [opts[0][0] if opts and opts[0][1] >= cut else "NONE" for opts in proposals]


def tune(rows, proposals):
    scores = np.array([p[0][1] if p else -1e9 for p in proposals])
    first = np.array([p[0][0] if p else "NONE" for p in proposals])
    gold = np.array([r["target"] for r in rows])
    vertical = np.array([r["vertical"] for r in rows])
    # A coarse grid and an explicit preference for the default on ties.
    grid = np.arange(-6, 6.01, 0.5)
    result = np.zeros_like(grid)
    for v in VERTICALS:
        mask = vertical == v
        use = (first[mask, None] != "NONE") & (scores[mask, None] >= grid)
        exact = first[mask] == gold[mask]
        result += (
            2
            * use[exact].sum(0)
            / np.maximum(1, use.sum(0) + (gold[mask] != "NONE").sum())
        )
    return float(
        grid[min(np.flatnonzero(result == result.max()), key=lambda i: abs(grid[i]))]
    )


def folds(cal):
    with open("round6/results/cal_oof.csv", newline="") as f:
        old = list(csv.DictReader(f))
    assert [r["chat_id"] for r in cal] == [r["chat_id"] for r in old]
    fold = np.array([int(r["fold"]) for r in old])
    for k in range(1, 6):
        assert {r["key"] for r, f in zip(cal, fold, strict=True) if f == k}.isdisjoint(
            r["key"] for r, f in zip(cal, fold, strict=True) if f != k
        )
    return fold


def calibrate(rows, proposals):
    fold = folds(rows)
    cuts = {0: tune(rows, proposals)}
    for k in range(1, 6):
        idx = np.flatnonzero(fold != k)
        cuts[k] = tune([rows[i] for i in idx], [proposals[i] for i in idx])
    predicted = [
        p[0][0] if p and p[0][1] >= cuts[k] else "NONE"
        for k, p in zip(fold, proposals, strict=True)
    ]
    return cuts, predicted


def brief(rows, pred):
    report = metrics(rows, pred)
    return [round(report[k]["F1"], 5) for k in VERTICALS] + [round(report["macro"], 6)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+")
    args = parser.parse_args()
    cal = read_data()[1]
    print(*VERTICALS, "macro")
    for trial in args.trials:
        folder = OUT / trial
        prop = load(folder / "cal.json.gz", cal)
        direct = answers(prop, -1e10 if trial.startswith("qwen/") else 0.0)
        print(trial, "direct", brief(cal, direct))
        if not trial.startswith("qwen/"):
            cuts, pred = calibrate(cal, prop)
            print(trial, "OOF", brief(cal, pred), cuts)
            (folder / "cuts.json").write_text(json.dumps(cuts, indent=2))
