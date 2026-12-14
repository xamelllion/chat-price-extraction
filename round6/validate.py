"""Reproduce the val result and cross-fit only the two NONE thresholds on train calibration."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from combine import OUT, choose, saved
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "round4"), str(ROOT / "round1")]
from common import VERTICALS, decide, metrics, read_data
from compare import summarize
from evaluate import by_id, verify


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def threshold(rows, scores):
    # Same 401 quantiles and lowest-threshold tie break as round1.common.finish.
    cuts = np.unique(
        np.quantile([s for p, s in scores if p != "NONE"], np.linspace(0, 1, 401))
    )
    return float(max(cuts, key=lambda t: metrics(rows, decide(scores, t))["macro"]))


def cross_fit(cal):
    with (OUT / "cal_scores.csv").open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream))
    # Three repeated IDs in cal. Preserve row order, including duplicated payloads.
    assert [r["chat_id"] for r in scores] == [r["chat_id"] for r in cal]
    groups = np.array([r["key"] for r in cal])
    strat = [r["vertical"] + str(r["target"] != "NONE") for r in cal]
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    result = [None] * len(cal)
    reports = []
    for fold, (fit, hold) in enumerate(folds.split(groups, strat, groups), 1):
        assert not set(groups[fit]).intersection(groups[hold])
        report = {"fold": fold, "fit": len(fit), "hold": len(hold)}
        fitted = [cal[i] for i in fit]
        actual = [cal[i] for i in hold]
        preds = {}
        for model in ("qa", "rerank"):
            raw = [(r[model], float(r[model + "_margin"])) for r in scores]
            cutoff = threshold(fitted, [raw[i] for i in fit])
            report[model + "_threshold"] = cutoff
            preds[model] = decide([raw[i] for i in hold], cutoff)
        preds["combined"] = [
            choose(a, b) for a, b in zip(preds["qa"], preds["rerank"], strict=True)
        ]
        for model, pred in preds.items():
            report[model + "_F1"] = metrics(actual, pred)["macro"]
        reports.append(report)
        for j, i in enumerate(hold):
            assert result[i] is None
            result[i] = {
                "row": int(i),
                "chat_id": cal[i]["chat_id"],
                "fold": fold,
                **{m: preds[m][j] for m in preds},
            }
    assert all(result)
    write("folds.csv", reports)
    write("cal_oof.csv", result)
    return {m: [r[m] for r in result] for m in preds}


def intervals(rows, answers):
    # Paired cluster bootstrap by payload within each vertical, fixed predictions.
    rng = np.random.default_rng(42)
    names = list(answers)
    reps = 5000
    f1 = np.zeros((reps, len(names)))
    for vertical in VERTICALS:
        clusters = {}
        for i, row in enumerate(rows):
            if row["vertical"] != vertical:
                continue
            gold = row["target"]
            stats = clusters.setdefault(
                row["key"], np.zeros((len(names), 2), dtype=np.int32)
            )
            for j, name in enumerate(names):
                p = answers[name][i]
                stats[j, 0] += 2 * int(p == gold != "NONE")
                stats[j, 1] += int(gold != "NONE") + int(p != "NONE")
        values = np.stack(list(clusters.values()))
        for k in range(0, reps, 100):
            idx = rng.integers(len(values), size=(100, len(values)))
            sample = values[idx].sum(axis=1)
            f1[k : k + 100] += (
                sample[:, :, 0] / np.maximum(sample[:, :, 1], 1) / len(VERTICALS)
            )
    point = {n: metrics(rows, a)["macro"] for n, a in answers.items()}
    return {
        n: {
            "delta": point["combined"] - point[n],
            "CI95": np.quantile(
                f1[:, names.index("combined")] - f1[:, j], [0.025, 0.975]
            ).tolist(),
        }
        for j, n in enumerate(names)
        if n != "combined"
    }


def transitions(answers, rows=None):
    counts = {}
    for i, (a, b, c) in enumerate(
        zip(answers["qa"], answers["rerank"], answers["combined"], strict=True)
    ):
        assert c == choose(a, b) and (c == "NONE") == (a == "NONE")
        if a == b:
            continue
        kind = "add" if a == "NONE" else "drop" if b == "NONE" else "replace"
        block = counts.setdefault(kind, {"count": 0})
        block["count"] += 1
        if rows is not None:
            t = rows[i]["target"]
            key = "fixed" if b == t else "lost" if a == t else "both_wrong"
            block[key] = block.get(key, 0) + 1
    return counts


def main():
    saved()
    train, cal, val, _ = read_data()
    assert {r["key"] for r in cal}.isdisjoint(r["key"] for r in train + val)
    reports = {}
    table = []
    for split in ("val", "test", "cal_oof"):
        if split == "cal_oof":
            answers = cross_fit(cal)
            rows = cal
        else:
            source = by_id(f"data/{split}.csv")
            answers = {}
            for name, prefix, folder in (
                ("qa", "base_merge", Path("round1/results")),
                ("rerank", "rerank", Path("round2/results")),
                ("combined", "combined", OUT),
            ):
                pred = verify(prefix, split, source, folder)
                answers[name] = [pred[i]["target_price"] for i in source]
            if split == "val":
                assert list(source) == [r["chat_id"] for r in val]
            rows = val if split == "val" else None
        reports[split] = {
            "rows": len(answers["qa"]),
            "qa_to_rerank": transitions(answers, rows),
        }
        if rows is not None:
            for model, pred in answers.items():
                table.append({"split": split, **summarize(model, rows, pred)})
            reports[split]["combined_minus"] = intervals(rows, answers)
        print(split, reports[split], flush=True)
    write("metrics.csv", table)
    (OUT / "comparison.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
