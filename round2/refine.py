"""Approach 4. Character CNN trained on the top three out-of-fold QA neighborhoods."""

import random
import re
import time
from pathlib import Path

from proposals import CHECKPOINTS, read_cached
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from common import finish
from rules import candidates

OUT = Path("round2/results")


def examples(rows, features, training):
    out = []
    for d, (row, (items, patches)) in enumerate(zip(rows, features, strict=True)):
        priors = {k: margin for k, margin, _, _ in items}
        for key, lo, feat in patches:
            m, a, b = key
            if len(feat) > 192:
                continue
            text = row["messages"][m]["text"][lo : lo + len(feat)]
            left, right = a - lo, b - lo
            pairs = []
            if training:
                target = row["target"]
                if target == "NONE":
                    continue
                pos = text.find(target)
                while pos != -1:
                    if pos < right and pos + len(target) > left:
                        pairs.append((pos, pos + len(target) - 1))
                    pos = text.find(target, pos + 1)
                if not pairs:
                    continue
            ids = torch.tensor([1 + ord(c) % 2047 for c in text])
            out.append(
                (
                    d,
                    ids,
                    torch.from_numpy(feat.astype(np.float32)),
                    text,
                    left,
                    right,
                    priors[key],
                    pairs,
                )
            )
    return out


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(2048, 24, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(29, 48, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 2, 3, padding=1),
        )

    def forward(self, rows):
        ids = pad_sequence([r[1] for r in rows], batch_first=True).cuda()
        feat = pad_sequence([r[2] for r in rows], batch_first=True).cuda()
        x = torch.cat((self.embedding(ids), feat), dim=-1)
        scores = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return scores.masked_fill(ids[:, :, None] == 0, -1e5)


def rule_control(rows, features):
    out = []
    for row, (items, patches) in zip(rows, features):
        if not patches:
            out.append(("NONE", -1e9))
            continue
        (m, a, b), _, _ = patches[0]
        msg = row["messages"][m]["text"]
        nearby = [
            end
            for start, end in candidates(msg, re.compile(r"(?!)"))
            if start == a and abs(end - b) <= 12
        ]
        end = max(nearby, default=b)
        out.append(
            (
                msg[a:end],
                next(margin for key, margin, _, _ in items if key == (m, a, b)),
            )
        )
    return out


@torch.inference_mode()
def predict(model, rows, features):
    model.eval()
    scores = [("NONE", -1e9) for _ in rows]
    # Keep a first-stage fallback for unusually wide spans.
    for i, (items, patches) in enumerate(features):
        if patches and len(patches[0][2]) > 192:
            (m, a, b), _, _ = patches[0]
            margin = next(s for k, s, _, _ in items if k == (m, a, b))
            scores[i] = (rows[i]["messages"][m]["text"][a:b], margin)
    ex = examples(rows, features, False)
    for start in range(0, len(ex), 128):
        chunk = ex[start : start + 128]
        prob = model(chunk).log_softmax(1).cpu().numpy()
        for (d, _, _, text, left, right, prior, _), p in zip(chunk, prob):
            n = len(text)
            idx = np.arange(n)
            legal = (
                (idx[:, None] <= idx[None, :])
                & (idx[:, None] < right)
                & (idx[None, :] >= left)
            )
            both = np.where(legal, p[:n, 0, None] + p[None, :n, 1], -1e9)
            a, b = np.unravel_index(both.argmax(), both.shape)
            value = float(prior + 0.25 * both[a, b])
            if value > scores[d][1]:
                scores[d] = (text[a : b + 1], value)
    return scores


def run():
    data = read_cached()
    torch.manual_seed(42)
    random.seed(42)
    ex = examples(*data[0], True)
    model = Refiner().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    begin = time.monotonic()
    for _ in range(10):
        random.shuffle(ex)
        for start in range(0, len(ex), 96):
            chunk = ex[start : start + 96]
            probs = model(chunk).log_softmax(1)
            # Supervise every overlapping exact occurrence, marginalizing repeats.
            width = max(len(r[-1]) for r in chunk)
            pairs = torch.tensor(
                [r[-1] + [(-1, -1)] * (width - len(r[-1])) for r in chunk],
                device="cuda",
            )
            indices = pairs.clamp_min(0)
            joint = probs[:, :, 0].gather(1, indices[:, :, 0]) + probs[:, :, 1].gather(
                1, indices[:, :, 1]
            )
            loss = -joint.masked_fill(pairs[:, :, 0] < 0, -1e5).logsumexp(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    seconds = time.monotonic() - begin
    torch.save(model.state_dict(), CHECKPOINTS / "refiner.pt")
    rows = [r for r, _ in data[1:]]
    finish(
        "char_cnn",
        rows,
        [predict(model, *split) for split in data[1:]],
        seconds,
        {"stage2_training_patches": len(ex), "epochs": 10},
        out=OUT,
    )
    finish(
        "suffix_control",
        rows,
        [rule_control(*split) for split in data[1:]],
        0,
        {"trained": False},
        out=OUT,
    )


if __name__ == "__main__":
    run()
