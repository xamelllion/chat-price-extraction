"""Train two-stage extraction on CUDA, then calibrate both NONE thresholds."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .candidates import extract, qa_answer, vocabulary
from .evaluate import metrics, read_chats
from .reader import BASE, SMALL, fit_reader, tokenizer_for
from .rerank import fit_ranker, prepare, run_epoch


def split_data(data):
    rows = read_chats(data / "train.csv", unique=False)
    val = read_chats(data / "val.csv")
    for row in rows + val:
        row["key"] = hashlib.sha256(row.pop("payload").encode()).hexdigest()
    excluded = {r["key"] for r in val}
    rows = [r for r in rows if r["key"] not in excluded]
    groups = {r["key"]: (r["vertical"], r["target"] != "NONE") for r in rows}
    keys = list(groups)
    _, cal = train_test_split(
        keys, test_size=0.12, random_state=42, stratify=[str(groups[k]) for k in keys]
    )
    cal = set(cal)
    return [r for r in rows if r["key"] not in cal], [
        r for r in rows if r["key"] in cal
    ]


def split_folds(rows):
    return StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42).split(
        rows,
        [r["vertical"] + str(r["target"] != "NONE") for r in rows],
        [r["key"] for r in rows],
    )


def held_out_candidates(train, tok):
    """No training chat is scored by a reader that trained on its payload."""
    groups = [None] * len(train)
    for i, (fit, hold) in enumerate(split_folds(train), 1):
        print(f"Training fold {i}/2", flush=True)
        subset = [train[k] for k in fit]
        reader = fit_reader(subset, tok)
        features = extract(reader, tok, [train[k] for k in hold], vocabulary(subset))
        for k, group in zip(hold, features, strict=True):
            groups[k] = group
        del reader
    return groups


def threshold(rows, scores):
    values = [s for text, s in scores if text != "NONE"]
    cuts = np.unique(np.quantile(values, np.linspace(0, 1, 401)))

    def score(cut):
        return metrics(rows, [p if s >= cut else "NONE" for p, s in scores])["macro_F1"]

    return float(max(cuts, key=score))


def train_models(data, folder):
    train, cal = split_data(data)
    tok = tokenizer_for(BASE)
    small = tokenizer_for(SMALL)
    train_groups = held_out_candidates(train, tok)
    print("Training final reader", flush=True)
    reader = fit_reader(train, tok)
    torch.save(reader.state_dict(), folder / "reader.pt")
    tok.save_pretrained(folder / "base")
    reader.encoder.config.save_pretrained(folder / "base")
    words = vocabulary(train)
    (folder / "words.txt").write_text(words.pattern, encoding="utf-8")
    cal_groups = extract(reader, tok, cal, words)
    del reader
    qa = [qa_answer(row, group) for row, group in zip(cal, cal_groups, strict=True)]
    print("Training reranker", flush=True)
    random.seed(42)
    docs = prepare(train, train_groups, small, training=True)
    ranker = fit_ranker(docs, small.pad_token_id)
    torch.save(ranker.state_dict(), folder / "reranker.pt")
    small.save_pretrained(folder / "small")
    ranker.encoder.config.save_pretrained(folder / "small")
    scores = run_epoch(
        ranker, prepare(cal, cal_groups, small, False), small.pad_token_id
    )
    cuts = {"qa": threshold(cal, qa), "rerank": threshold(cal, scores)}
    (folder / "thresholds.json").write_text(
        json.dumps(cuts, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Models and thresholds saved to {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    if any(args.artifacts.iterdir()):
        parser.error(
            "Choose an empty --artifacts directory to preserve existing weights"
        )
    train_models(args.data, args.artifacts)


if __name__ == "__main__":
    main()
