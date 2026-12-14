"""Regression checks using the published Round6 predictions, without PyTorch."""

import csv
import tempfile
import unittest
from pathlib import Path

from price_extraction.combine import SAVED, combine, read_predictions
from price_extraction.evaluate import metrics, read_chats, verify


class ResultsTests(unittest.TestCase):
    def test_exact_prices(self):
        chats = [
            {"vertical": "Goods", "target": x}
            for x in ("12,5к", "1 000", "500", "NONE", "NONE")
        ]
        answers = ["12500", "1 000", "NONE", "100", "NONE"]
        self.assertAlmostEqual(metrics(chats, answers)["Goods"], 2 / 6)

    def test_seller_price_rejected(self):
        rows = [{"chat_id": "007", "messages": [{"text": "За 100", "side": True}]}]
        with self.assertRaises(ValueError):
            verify(rows, {"007": "100"})

    def test_submissions(self):
        with Path("results/metrics.csv").open(newline="", encoding="utf-8") as f:
            report = {r["model"]: r for r in csv.DictReader(f) if r["split"] == "val"}
        for split, expected, size in (
            ("test", Path("submission.csv"), 3349),
            ("val", SAVED / "combined_val.csv", 3621),
        ):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as tmp:
                rows = read_chats(f"data/{split}.csv")
                self.assertEqual(len(rows), size)
                paths = {
                    "qa": SAVED / f"qa_{split}.csv",
                    "rerank": SAVED / f"rerank_{split}.csv",
                    "combined": Path(tmp) / "combined.csv",
                }
                combine(paths["qa"], paths["rerank"], paths["combined"])
                self.assertEqual(expected.read_bytes(), paths["combined"].read_bytes())
                for name, path in paths.items():
                    answers = read_predictions(path)
                    verify(rows, answers)
                    if split == "val":
                        scores = metrics(rows, [answers[r["chat_id"]] for r in rows])
                        for metric, score in scores.items():
                            self.assertAlmostEqual(score, float(report[name][metric]))
