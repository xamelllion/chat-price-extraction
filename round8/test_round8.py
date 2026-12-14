"""Small offline regression tests. No network access or GPU."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE / p) for p in ("bert", "qwen")]
import price
from encoding import SPAN, decode, encode, hint
from io_utils import read_predictions, validate, write_predictions
from joint import JointReader, inputs, loss, predict_windows


def chat(buyer="За 12,5к заберу", seller="Могу за 14000"):
    return {
        "chat_id": "001",
        "vertical": "Goods",
        "messages": [{"side": True, "text": seller}, {"side": False, "text": buyer}],
    }


class CharacterTokenizer:
    """One code point per token, to exercise offset logic without a model download."""

    def __call__(self, text, **kw):
        return {
            "input_ids": [[1] + [ord(c) for c in text] + [2]],
            "offset_mapping": [
                [(0, 0)] + [(k, k + 1) for k in range(len(text))] + [(0, 0)]
            ],
        }

    def apply_chat_template(self, dialogue, **kw):
        return "<user>" + dialogue[0]["content"] + "<end>"

    def encode(self, text, **kw):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.emb = torch.nn.Embedding(50, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class TestReader(unittest.TestCase):
    def test_exact_quote_and_speaker(self):
        r = chat()
        self.assertEqual(price.exact(r, "12,5к"), "12,5к")
        for s in ("14000", "12500", "12,5К", "", "NONE"):
            self.assertEqual(price.exact(r, s), "NONE")
        with self.assertRaises(ValueError):
            validate([r], ["14000"])

    def test_prompt_without_gold_or_id(self):
        r = chat()
        a = price.encode(r, CharacterTokenizer())
        self.assertEqual(
            a, price.encode(dict(r, chat_id="55", target="n/a"), CharacterTokenizer())
        )
        self.assertEqual(
            price.encode(chat("Дорого"), CharacterTokenizer()), ([], False)
        )
        self.assertTrue(price.encode(chat("Пять тысяч"), CharacterTokenizer())[0])

    def test_prompt_limit(self):
        r = chat("текст " * 800 + "12000")
        ids, short = price.encode(r, CharacterTokenizer())
        self.assertTrue(short)
        self.assertLessEqual(len(ids), price.LIMIT)
        self.assertIn("12000", CharacterTokenizer().decode(ids))

    def test_hint_never_returned(self):
        r = chat("12к или 5000? максимум 12к", "за 12к")
        r["target"] = "12к"
        s = hint(r["messages"])
        self.assertLess(s.index("5000"), s.index("12к"))
        tok = CharacterTokenizer()
        [(_ids, loc, ps)] = encode(r, tok, 500, training=True)
        self.assertEqual(len(ps), 2)
        self.assertEqual({m for m, _, _ in loc}, {-1, 1})
        self.assertEqual(
            decode(
                [r], [(0, loc)], [[[a, b, float(i)] for i, (a, b) in enumerate(ps)]]
            ),
            [[("12к", 1.0)]],
        )
        self.assertEqual(encode(r, tok, 500)[0][2], [])

    def test_joint_mask_and_gradients(self):
        torch.manual_seed(42)
        net = JointReader(TinyEncoder(), rank=3)
        examples = [
            ([1, 2, 3, 4], [-1, 0, 0, 1], [(1, 2)], 1.0),
            ([1, 4], [-1, -1], [], 2.0),
        ]
        s = net(*inputs(examples, 0, "cpu"))
        self.assertEqual(s.shape, (2, 1 + 4 * SPAN))
        self.assertGreater(s[0, 1 + SPAN + 1], -1000)
        self.assertLess(s[0, 1 + SPAN + 2], -1000)
        self.assertTrue((s[1, 1:] < -1000).all())
        l = loss(s, examples)
        l.backward()
        self.assertTrue(torch.isfinite(l))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertEqual(predict_windows(net, examples, 0)[1], [])

    def test_format(self):
        row = chat()
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "answer.csv"
            write_predictions(p, [row], ["12,5к"])
            self.assertIn('001,"12,5к"', p.read_text())
            self.assertEqual(read_predictions(p, [row]), ["12,5к"])
            for answers in ([], [""], ["12,5к", "NONE"]):
                with self.assertRaises(ValueError):
                    write_predictions(p, [row], answers)
            with self.assertRaises(ValueError):
                write_predictions(p, [row, row], ["NONE", "NONE"])


if __name__ == "__main__":
    unittest.main()
