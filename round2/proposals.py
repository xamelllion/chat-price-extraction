"""Generate held-out QA scores, rule candidates, and character boundary features."""

import pickle
import re
from pathlib import Path

from folds import CHECKPOINTS, split_folds
import numpy as np
import torch

from common import read_data
from qa import MODELS, Reader, batches, encode, tensors, tokenizer_for
from rules import candidates

CACHE = Path("round2/cache")
TOP_K = 5
RADIUS = 15


def vocabulary(rows):
    words = sorted(
        {
            r["target"].lower()
            for r in rows
            if r["target"] != "NONE" and not re.search(r"\d", r["target"])
        },
        key=lambda x: (-len(x), x),
    )
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(w) for w in words) + r")(?!\w)", re.I
    )


def char_patch(text, start, end, loc, logits, turn):
    lo, hi = max(0, start - RADIUS), min(len(text), end + RADIUS)
    features = np.zeros((hi - lo, 5), np.float16)
    features[:, :2] = -1
    features[start - lo : end - lo, 4] = 1
    for (m, a, b), score in zip(loc, logits):
        if m != turn or b <= lo or a >= hi:
            continue
        x, y = max(a, lo) - lo, min(b, hi) - lo
        features[x:y, :2] = np.clip(score / 12, -2, 2)
        if a >= lo:
            features[x, 2] = 1
        if b <= hi:
            features[y - 1, 3] = 1
    return lo, features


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
    for ix in batches(windows, False):
        items = [windows[i] for i in ix]
        ids, types, attention, _ = tensors(items, tok.pad_token_id)
        with torch.autocast("cuda", dtype=torch.float16):
            raw = reader(ids, types, attention)
        for (doc, _, _, loc, _), logits in zip(items, raw.cpu().numpy()):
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
                if score > qa[doc].get(key, (-np.inf, None))[0]:
                    patch = char_patch(
                        rows[doc]["messages"][m]["text"], a, b, loc, logits, m
                    )
                    qa[doc][key] = (score, patch)
    out = []
    for q, r in zip(qa, rule_scores):
        best = sorted(q, key=lambda k: -q[k][0])[:TOP_K]
        keys = list(dict.fromkeys(best + sorted(r, key=r.get, reverse=True)[:8]))
        items = [
            (
                k,
                float(max(q[k][0] if k in q else -1e9, r.get(k, -1e9))),
                k in best,
                k in r,
            )
            for k in keys
        ]
        patches = [(k, *q[k][1]) for k in best[:3]]
        out.append((items, patches))
    return out


def load_reader(path):
    model = Reader(MODELS["base_merge"])
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.cuda()


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    train, cal, val, test = read_data()
    tok = tokenizer_for(MODELS["base_merge"])
    train_features = [None] * len(train)
    for i, (fit, hold) in enumerate(split_folds(train)):
        model = load_reader(CHECKPOINTS / f"fold{i}.pt")
        feats = extract(
            model, tok, [train[k] for k in hold], vocabulary([train[k] for k in fit])
        )
        for k, f in zip(hold, feats, strict=True):
            train_features[k] = f
        del model
        print("Generated out-of-fold candidates", i, len(hold), flush=True)
    assert all(v is not None for v in train_features)
    model = load_reader("round1/checkpoints/base_merge/reader.pt")
    words = vocabulary(train)
    for name, rows in [("train", train), ("cal", cal), ("val", val), ("test", test)]:
        feats = train_features if name == "train" else extract(model, tok, rows, words)
        with (CACHE / f"{name}.pkl").open("wb") as stream:
            pickle.dump(([r["chat_id"] for r in rows], feats), stream)
        print(name, len(rows), flush=True)


def read_cached():
    result = []
    for rows, name in zip(read_data(), ("train", "cal", "val", "test"), strict=True):
        with (CACHE / f"{name}.pkl").open("rb") as stream:
            ids, feats = pickle.load(stream)
        assert ids == [r["chat_id"] for r in rows]
        result.append((rows, feats))
    return result


if __name__ == "__main__":
    main()
