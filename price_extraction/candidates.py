"""Merge the best five QA spans and up to eight rule matches per chat."""

import re

import numpy as np
import torch

from .reader import batches, encode, tensors
from .rules import candidates

TOP_K = 5


def vocabulary(rows):
    words = sorted(
        {
            r["target"].lower()
            for r in rows
            if r["target"] != "NONE" and not re.search(r"\d", r["target"])
        },
        key=lambda x: (-len(x), x),
    )
    if not words:
        return re.compile(r"(?!)")
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(w) for w in words) + r")(?!\w)",
        re.IGNORECASE,
    )


@torch.inference_mode()
def extract(reader, tok, rows, words):
    windows = encode(rows, tok)
    # Rule candidates survive even when no pair of token boundaries represents them exactly.
    rule_scores = []
    for row in rows:
        rule_scores.append(
            {
                (m, a, b): -35.0
                for m, msg in enumerate(row["messages"])
                if not msg["side"]
                for a, b in candidates(msg["text"], words)
            }
        )
    qa = [{} for _ in rows]
    reader.eval()
    device = next(reader.parameters()).device
    for ix in batches(windows, False):
        items = [windows[i] for i in ix]
        ids, attention, _ = tensors(items, tok.pad_token_id, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            raw = reader(ids, attention)
        for (doc, _, loc, _), logits in zip(items, raw.cpu().numpy()):
            n = len(loc)
            logits = logits[:n] - logits[0]
            idx = np.arange(n)[:, None]
            ends = idx + np.arange(min(48, n))
            clipped = np.minimum(ends, n - 1)
            legal = (
                (ends < n)
                & (loc[:, 0, None] >= 0)
                & (loc[:, 0, None] == loc[clipped, 0])
            )
            scores = np.where(legal, logits[:, 0, None] + logits[clipped, 1], -np.inf)
            starts_map = {(m, a): i for i, (m, a, b) in enumerate(loc) if m >= 0}
            ends_map = {(m, b): i for i, (m, a, b) in enumerate(loc) if m >= 0}
            rules = rule_scores[doc]
            for key, prev in rules.items():
                m, a, b = key
                x, y = starts_map.get((m, a)), ends_map.get((m, b))
                if x is not None and y is not None:
                    rules[key] = max(prev, float(logits[x, 0] + logits[y, 1]))
            k = min(TOP_K, scores.size)
            for flat in np.argpartition(scores.ravel(), -k)[-k:]:
                x, d = divmod(int(flat), scores.shape[1])
                score = float(scores[x, d])
                if not np.isfinite(score):
                    continue
                m, a, _ = map(int, loc[x])
                b = int(loc[x + d, 2])
                key = (m, a, b)
                qa[doc][key] = max(score, qa[doc].get(key, -np.inf))
    out = []
    for q, r in zip(qa, rule_scores):
        best = sorted(q, key=lambda k: -q[k])[:TOP_K]
        keys = list(dict.fromkeys(best + sorted(r, key=r.get, reverse=True)[:8]))
        items = [
            (
                k,
                float(max(q.get(k, -1e9), r.get(k, -1e9))),
                k in best,
                k in r,
            )
            for k in keys
        ]
        out.append(items)
    return out


def qa_answer(row, items):
    """The first span is QA's best, unless the group only contains rule matches."""
    if not items or not items[0][2]:
        return "NONE", -float("inf")
    (m, a, b), margin, _, _ = items[0]
    return row["messages"][m]["text"][a:b], margin
