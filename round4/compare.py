"""Verify predictions by ID and compare exact macro-F1 on the same validation rows."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "round2"), str(ROOT / "round1")]
from common import VERTICALS, metrics
from evaluate import by_id, verify
from score_results import confidence

OUT = Path("round4/results")
# Each entry identifies prediction CSVs and the independently saved training report.
RUNS = {
    "base_merge": (1, "base_merge", "base_merge", "validation"),
    "rerank": (2, "rerank", "rerank", "validation"),
    "qwen_0.6b_direct": (3, "direct", "qwen", "validation_uncalibrated"),
    "qwen_0.6b_calibrated": (3, "qwen", "qwen", "validation"),
    "qwen_4b_generate": (4, "generate", "generate", "validation"),
    "qwen_4b_direct": (4, "direct", "select", "direct_validation"),
    "qwen_4b_calibrated": (4, "select", "select", "validation"),
}


def summarize(name, gold, predictions):
    scores = metrics(gold, predictions)
    pairs = [(r["target"], p) for r, p in zip(gold, predictions, strict=True)]
    return {
        "model": name,
        "macro_F1": scores["macro"],
        **{v: scores[v]["F1"] for v in VERTICALS},
        "exact_price": sum(scores[v]["C"] for v in VERTICALS),
        "false_positive": sum(a == "NONE" != b for a, b in pairs),
        "missed": sum(a != "NONE" == b for a, b in pairs),
        "wrong_price": sum(a != b and "NONE" not in (a, b) for a, b in pairs),
    }


def compare(gold, old, new):
    triples = [(r["target"], a, b) for r, a, b in zip(gold, old, new, strict=True)]
    return {
        "delta": metrics(gold, new)["macro"] - metrics(gold, old)["macro"],
        "delta_CI95": confidence(gold, old, new),
        "changed": sum(a != b for _, a, b in triples),
        "fixed": sum(a != b == g for g, a, b in triples),
        "lost": sum(b != a == g for g, a, b in triples),
    }


def main():
    val, test = by_id("data/val.csv"), by_id("data/test.csv")
    gold = list(val.values())
    answers = {}
    table = []
    for name, (n, prefix, log, field) in RUNS.items():
        root = Path(f"round{n}/results")
        pred = verify(prefix, "val", val, root)
        verify(prefix, "test", test, root)
        answers[name] = [pred[k]["target_price"] for k in val]
        report = json.loads((root / f"{log}.json").read_text())
        assert metrics(gold, answers[name]) == report[field], name
        table.append(summarize(name, gold, answers[name]))
    raw = by_id(OUT / "generate_val_raw.csv")
    assert val.keys() == raw.keys()
    raw_score = metrics(gold, [raw[k]["target_price"] for k in val])
    assert (
        raw_score == json.loads((OUT / "generate.json").read_text())["raw_validation"]
    )
    table.sort(key=lambda r: r["macro_F1"], reverse=True)
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    print((OUT / "metrics.csv").read_text(), flush=True)
    diffs = {}
    for variant, new in answers.items():
        if variant.startswith("qwen_4b"):
            refs = ["rerank", "base_merge", "qwen_0.6b_direct"]
            if variant != "qwen_4b_generate":
                refs.append("qwen_4b_generate")
            diffs[variant] = {ref: compare(gold, answers[ref], new) for ref in refs}
    (OUT / "comparison.json").write_text(json.dumps(diffs, indent=2))


if __name__ == "__main__":
    main()
