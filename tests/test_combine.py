"""Run from the root with python -m unittest discover."""

import tempfile
import unittest
from pathlib import Path

from price_extraction.combine import choose, combine, read_predictions


class CombineTests(unittest.TestCase):
    def test_decisions(self):
        for qa, rerank, expected in (
            ("NONE", "NONE", "NONE"),
            ("NONE", "50", "NONE"),
            ("50", "NONE", "50"),
            ("50", "60", "60"),
            ("50", "50", "50"),
        ):
            with self.subTest(qa=qa, rerank=rerank):
                self.assertEqual(choose(qa, rerank), expected)

    def test_preserve_id_and_price(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = (Path(tmp) / s for s in ("a.csv", "b.csv", "c.csv"))
            header = "chat_id,target_price\n"
            a.write_text(header + "007,1 тыс\n7,NONE\n8,2 000 ₽\n", encoding="utf-8")
            b.write_text(header + '8,NONE\n7,10\n007,"12,5к"\n', encoding="utf-8")
            combine(a, b, c)
            self.assertEqual(
                read_predictions(c), {"007": "12,5к", "7": "NONE", "8": "2 000 ₽"}
            )
            for bad in ("7,5\n", "7,5\n7,1\n", "7,\n", "7,12,5\n"):
                b.write_text(header + bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    combine(a, b, c)


if __name__ == "__main__":
    unittest.main()
