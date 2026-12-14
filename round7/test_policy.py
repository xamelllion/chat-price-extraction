"""Small regression cases with known answers, independent of validation data."""

import unittest

from decision import confidence, decide_row, unpack, vote
from preprocess import clean, normalize, transform


def chat(*lines, target="NONE"):
    return {
        "messages": [{"text": t, "side": False} for t in lines],
        "target": target,
        "vertical": "Goods",
    }


def predict(lines, answers):
    row = chat(*lines)
    scores = []
    for i, answer in enumerate(answers):
        pos = lines[i].index(answer)
        scores.append((i, pos, pos + len(answer), 10 - i))
    return decide_row(row, unpack(row, scores), 0, ("NONE", "NONE", answers[0]))[0][
        "full"
    ]


class PolicyTests(unittest.TestCase):
    def test_map(self):
        text = " <PERSON_NAME-#42>  12\u00a0  5０0₽ " + r"\uD83D\uDE00"
        normalized, offsets = normalize(text)
        i = normalized.index("12 500₽")
        self.assertEqual(text[offsets[i][0] : offsets[-1][1]], "12\u00a0  5０0₽")
        self.assertNotIn("42", normalized)
        self.assertNotIn("D83D", normalized)

    def test_roles(self):
        row = chat("5к", "5к", "5к")
        row["messages"][-1]["side"] = True
        edited, mapping = transform(row)
        self.assertEqual([x["side"] for x in edited["messages"]], [False, True])
        self.assertEqual([m[0] for m in mapping], [0, 2])

    def test_clean(self):
        rows = [
            chat("5к", target="5к"),
            chat("5к"),
            chat("скажу", target="999"),
            chat("повтор"),
            chat("повтор"),
            chat("да"),
        ]
        kept, _, _ = clean(rows, [], [chat("ДА")])
        self.assertEqual(kept, [rows[3]])

    def test_case_rules(self):
        for text, answer, expected in [
            ("бюджет 10–12,5к", "10", "12,5к"),
            ("могу от 15 до 20 тыс", "15 до 20 тыс", "20 тыс"),
            ("доставка за 500 р", "500 р", "NONE"),
            ("скидку 2 тысячи", "2 тысячи", "NONE"),
            ("с моей доплатой 2000", "2000", "NONE"),
            ("с доставкой 2000 заберу", "2000", "2000"),
            ("12 500 ₽ с доставкой", "12 500 ₽", "12 500 ₽"),
            ("с 10-12 приеду", "10", "10"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(predict([text], [answer]), expected)
        self.assertEqual(
            predict(["беру, дам 10к", "максимум 12к"], ["10к", "12к"]), "12к"
        )

    def test_confidence(self):
        row = chat("1", "1", "2")
        spans = unpack(row, [(0, 0, 1, 7), (1, 0, 1, 6.9), (2, 0, 1, 4)])
        self.assertEqual(confidence(spans, 0), ("1", 7, 3, False))
        self.assertTrue(confidence(spans, 6)[3])
        self.assertEqual(vote("1", ["2", "2", "1"]), "1")
        self.assertEqual(vote("1", ["2", "2", "2"]), "2")
        self.assertEqual(decide_row(row, spans, 0, ["2"] * 3)[0]["gated"], "1")
        self.assertEqual(decide_row(row, spans, 6, ["2"] * 3)[0]["gated"], "2")
        self.assertEqual(confidence([], 0)[0], "NONE")


if __name__ == "__main__":
    unittest.main()
