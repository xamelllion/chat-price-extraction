"""Recalibrate on the fixed folds and compare all variants without using val labels to fit."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from decision import NONE, confidence, decide_row, unpack

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("round6", "round4", "round1")]
from common import VERTICALS, metrics, read_data
from compare import summarize
from evaluate import by_id, verify

OUT = Path("round7/results")
ARMS = ("clean", "normalized")
PREVIOUS = {
    "qa": "round1/results/base_merge",
    "rerank": "round2/results/rerank",
    "combined": "round6/results/combined",
}
MODELS = (*PREVIOUS, "clean", "normalized", "rules", "vote", "gated", "full")


def table(path, rows, columns=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or rows[0])
        writer.writeheader()
        writer.writerows(rows)


def import_run(work):
    folder = Path("round7/checkpoints")
    folder.mkdir(exist_ok=True, parents=True)
    for artifact in ("preparation.json", "excluded.csv"):
        shutil.copy2(work / artifact, OUT / artifact)
    for mode in ARMS:
        source = work / "output"
        report = json.loads((source / f"{mode}.json").read_text())
        model = source / f"{mode}.pt"
        dest = folder / model.name
        shutil.copy2(model, dest)
        with dest.open("rb") as f, model.open("rb") as g:
            report["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            assert report["sha256"] == hashlib.file_digest(g, "sha256").hexdigest()
        (OUT / f"{mode}_training.json").write_text(json.dumps(report, indent=2))
        for split in ("cal", "val", "test"):
            path = source / f"{mode}_{split}.json"
            with gzip.open(OUT / f"{mode}_{split}.json.gz", "wb") as stream:
                stream.write(path.read_bytes())


def load_spans(mode, name, rows):
    with gzip.open(OUT / f"{mode}_{name}.json.gz", "rt") as stream:
        values = json.load(stream)
    return [unpack(r, x) for r, x in zip(rows, values, strict=True)]


def threshold(rows, spans):
    # Same quantiles, metric and first-maximum tie break as round1.common.finish.
    cuts = np.unique(
        np.quantile([s[0].score for s in spans if s], np.linspace(0, 1, 401))
    )
    score = np.zeros(len(cuts))
    for v in VERTICALS:
        pairs = [
            (r["target"], s)
            for r, s in zip(rows, spans, strict=True)
            if r["vertical"] == v
        ]
        gold = sum(t != NONE for t, s in pairs)
        accept = (
            np.array([s[0].score if s else -np.inf for t, s in pairs])[:, None] >= cuts
        )
        correct = np.array([bool(s) and t == s[0].text and t != NONE for t, s in pairs])
        score += (
            2 * accept[correct].sum(axis=0) / np.maximum(gold + accept.sum(axis=0), 1)
        )
    return float(cuts[score.argmax()])


def calibrate(rows, spans, assignments):
    thresholds = {}
    for fold in [0, *sorted(set(assignments))]:
        ix = [i for i, f in enumerate(assignments) if f != fold]
        hold = {r["key"] for r, f in zip(rows, assignments, strict=True) if f == fold}
        assert hold.isdisjoint(rows[i]["key"] for i in ix)
        thresholds[fold] = {
            m: threshold([rows[i] for i in ix], [spans[m][i] for i in ix]) for m in ARMS
        }
    return thresholds


def previous(rows, name):
    if name == "cal":
        with open("round6/results/cal_oof.csv", encoding="utf-8", newline="") as f:
            old = list(csv.DictReader(f))
        assert [x["chat_id"] for x in old] == [r["chat_id"] for r in rows]
        return old, [int(r["fold"]) for r in old]
    files = {m: by_id(f"{prefix}_{name}.csv") for m, prefix in PREVIOUS.items()}
    keys = {r["chat_id"] for r in rows}
    assert all(f.keys() == keys for f in files.values())
    return [
        {m: f[r["chat_id"]]["target_price"] for m, f in files.items()} for r in rows
    ], [0] * len(rows)


def reconstruct(rows, spans, old, folds, cuts):
    decisions = []
    for i, (r, prev, fold) in enumerate(zip(rows, old, folds, strict=True)):
        c = cuts[fold]
        clean = confidence(spans["clean"][i], c["clean"])[0]
        normalized = spans["normalized"][i]
        preds, meta = decide_row(
            r, normalized, c["normalized"], [prev["qa"], prev["rerank"], clean]
        )
        decisions.append(
            {
                "chat_id": r["chat_id"],
                "vertical": r["vertical"],
                "fold": fold,
                **{m: prev[m] for m in PREVIOUS},
                "clean": clean,
                **preds,
                **meta,
                "first": normalized[0].text if normalized else "",
                "second": next(
                    (s.text for s in normalized[1:] if s.text != normalized[0].text), ""
                ),
            }
        )
    return decisions


def compare(rows, answers):
    # Paired cluster bootstrap, sampling whole payloads inside verticals.
    rng = np.random.default_rng(42)
    reps = 5000
    f1 = np.zeros((reps, len(MODELS)))
    for v in VERTICALS:
        grouped = {}
        for i, r in enumerate(rows):
            if r["vertical"] != v:
                continue
            stats = grouped.setdefault(
                r["key"], np.zeros((len(MODELS), 2), dtype=np.int32)
            )
            t = r["target"]
            for j, m in enumerate(MODELS):
                p = answers[m][i]
                stats[j, 0] += 2 * int(p == t != NONE)
                stats[j, 1] += int(t != NONE) + int(p != NONE)
        values = np.stack(list(grouped.values()))
        for k in range(0, reps, 100):
            idx = rng.integers(len(values), size=(100, len(values)))
            sample = values[idx].sum(axis=1)
            f1[k : k + 100] += sample[:, :, 0] / np.maximum(sample[:, :, 1], 1) / 4
    comparisons = {}
    pairs = [
        ("clean", "qa"),
        ("normalized", "clean"),
        ("rules", "normalized"),
        ("vote", "normalized"),
        ("gated", "normalized"),
        ("gated", "vote"),
        ("full", "gated"),
        ("full", "qa"),
        ("full", "rerank"),
        ("full", "combined"),
        ("full", "normalized"),
    ]
    for new, old in pairs:
        delta = f1[:, MODELS.index(new)] - f1[:, MODELS.index(old)]
        changes = [
            (r["target"], a, b)
            for r, a, b in zip(rows, answers[old], answers[new], strict=True)
            if a != b
        ]
        comparisons[f"{new}-{old}"] = {
            "delta": metrics(rows, answers[new])["macro"]
            - metrics(rows, answers[old])["macro"],
            "CI95": np.quantile(delta, [0.025, 0.975]).tolist(),
            "changed": len(changes),
            "fixed": sum(t == b for t, a, b in changes),
            "lost": sum(t == a for t, a, b in changes),
        }
    return comparisons


def slices(name, rows, decisions):
    """Report where the fixed interventions act. Slices may overlap."""
    report = []
    for flag in (
        "uncertain",
        "confident",
        "range",
        "multiple",
        "delivery",
        "discount",
        "exchange",
    ):
        if flag in ("uncertain", "confident"):
            ix = [
                i
                for i, d in enumerate(decisions)
                if bool(d["uncertain"]) == (flag == "uncertain")
            ]
        else:
            ix = [i for i, d in enumerate(decisions) if flag in d["flags"].split("|")]
        changes = [i for i in ix if decisions[i]["full"] != decisions[i]["normalized"]]
        record = {
            "split": name,
            "subset": flag,
            "rows": len(ix),
            "changed": len(changes),
            "errors_before": "",
            "errors_after": "",
            "fixed": "",
            "lost": "",
        }
        if name != "test":
            record.update(
                errors_before=sum(
                    decisions[i]["normalized"] != rows[i]["target"] for i in ix
                ),
                errors_after=sum(decisions[i]["full"] != rows[i]["target"] for i in ix),
                fixed=sum(decisions[i]["full"] == rows[i]["target"] for i in changes),
                lost=sum(
                    decisions[i]["normalized"] == rows[i]["target"] for i in changes
                ),
            )
        report.append(record)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-run", type=Path)
    work = parser.parse_args().import_run
    OUT.mkdir(exist_ok=True, parents=True)
    if work:
        import_run(work)
    train, cal, val, test = read_data()
    assert {r["key"] for r in cal}.isdisjoint(r["key"] for r in train + val)
    summary = []
    details = []
    report = {}
    for split, rows in (("cal", cal), ("val", val), ("test", test)):
        old, folds = previous(rows, split)
        spans = {m: load_spans(m, split, rows) for m in ARMS}
        if split == "cal":
            cuts = calibrate(rows, spans, folds)
            (OUT / "thresholds.json").write_text(json.dumps(cuts, indent=2))
        decisions = reconstruct(rows, spans, old, folds, cuts)
        name = "cal_oof" if split == "cal" else split
        table(OUT / f"{name}_decisions.csv", decisions)
        details.extend(slices(name, rows, decisions))
        if split == "test":
            table(
                OUT / "uncertain_test.csv",
                [d for d in decisions if d["uncertain"]],
                decisions[0],
            )
            table(
                OUT / "review_test.csv",
                [
                    d
                    for d in decisions
                    if d["uncertain"] or d["applied"] or d["full"] != d["qa"]
                ],
                decisions[0],
            )
        answers = {m: [d[m] for d in decisions] for m in MODELS}
        if split != "cal":
            source = by_id(f"data/{split}.csv")
            for m in MODELS:
                if m in PREVIOUS:
                    continue
                table(
                    OUT / f"{m}_{split}.csv",
                    [
                        {"chat_id": d["chat_id"], "target_price": d[m]}
                        for d in decisions
                    ],
                )
                saved = verify(m, split, source, OUT)
                assert [saved[r["chat_id"]]["target_price"] for r in rows] == answers[m]
        uncertain = [i for i, d in enumerate(decisions) if d["uncertain"]]
        stats = {
            "rows": len(rows),
            "uncertain": len(uncertain),
            "gated_changes": sum(d["normalized"] != d["gated"] for d in decisions),
            "reasons": {
                flag: sum(flag in d["flags"].split("|") for d in decisions)
                for flag in ("range", "multiple", "delivery", "discount", "exchange")
            },
            "rule_changes": {
                rule: sum(d["applied"] == rule for d in decisions)
                for rule in ("fee", "upper_bound", "higher_offer")
            },
        }
        if split != "test":
            for m in MODELS:
                summary.append({"split": name, **summarize(m, rows, answers[m])})
            stats["comparisons"] = compare(rows, answers)
            stats["uncertain_errors"] = {
                m: sum(rows[i]["target"] != answers[m][i] for i in uncertain)
                for m in ("normalized", "gated", "full")
            }
        report[name] = stats
        print(name, stats["uncertain"], stats["rule_changes"], flush=True)
    table(OUT / "slices.csv", details)
    table(OUT / "metrics.csv", summary)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    shutil.copyfile(OUT / "full_test.csv", "round7/answer.csv")
    print((OUT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
