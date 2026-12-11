"""Fit the first-stage readers on complementary halves of round-one train."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round1"))

import torch
from sklearn.model_selection import StratifiedGroupKFold
from common import read_data
from qa import fit_reader

CHECKPOINTS = Path("round2/checkpoints")


def split_folds(rows):
    return list(
        StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42).split(
            rows,
            [r["vertical"] + str(r["target"] != "NONE") for r in rows],
            [r["key"] for r in rows],
        )
    )


if __name__ == "__main__":
    train, *_ = read_data()
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for i, (fit, _) in enumerate(split_folds(train)):
        path = CHECKPOINTS / f"fold{i}.pt"
        if path.exists():
            continue
        model, _, _, _ = fit_reader("base_merge", [train[k] for k in fit])
        torch.save(model.state_dict(), path)
        del model
        torch.cuda.empty_cache()
