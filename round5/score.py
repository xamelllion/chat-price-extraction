"""Recompute exact validation macro-F1 from CSVs and bootstrap paired differences."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round4"))
from compare import RUNS, by_id, compare, metrics, summarize, verify

OUT = Path("round5/results")
DIRECT = "qwen_4b_qa_direct"
CAL = "qwen_4b_qa_calibrated"


def main():
    val, test = by_id("data/val.csv"), by_id("data/test.csv")
    gold = list(val.values())
    answers = {}
    table = []
    runs = {
        **RUNS,
        DIRECT: (5, "direct", "qa", "direct_validation"),
        CAL: (5, "qa", "qa", "validation"),
    }
    for name, (n, prefix, report, key) in runs.items():
        folder = Path(f"round{n}/results")
        saved = json.loads((folder / f"{report}.json").read_text())
        for split, source in (("val", val), ("test", test)):
            pred = verify(prefix, split, source, folder)
            if n == 5:
                scores = by_id(OUT / f"qa_{split}_scores.csv")
                assert source.keys() == scores.keys()
                threshold = 0.0 if name == DIRECT else saved["threshold"]
                for i, row in scores.items():
                    expected = (
                        row["best_candidate"]
                        if float(row["margin"]) >= threshold
                        else "NONE"
                    )
                    assert pred[i]["target_price"] == expected
            if split == "val":
                answers[name] = [pred[i]["target_price"] for i in val]
                assert metrics(gold, answers[name]) == saved[key]
                table.append(summarize(name, gold, answers[name]))
    table.sort(key=lambda t: t["macro_F1"], reverse=True)
    with (OUT / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    print((OUT / "metrics.csv").read_text(), flush=True)
    deltas = {}
    for name, method in ((DIRECT, "direct"), (CAL, "calibrated")):
        references = [
            "rerank",
            "base_merge",
            f"qwen_0.6b_{method}",
            f"qwen_4b_{method}",
        ]
        if name == CAL:
            references.append(DIRECT)
        deltas[name] = {
            old: compare(gold, answers[old], answers[name]) for old in references
        }
    (OUT / "comparison.json").write_text(json.dumps(deltas, indent=2))


if __name__ == "__main__":
    main()
