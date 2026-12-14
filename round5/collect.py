"""Interleave Kaggle shards, map indices locally, calibrate on train only, save CSVs."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round1"))
from common import decide, finish, metrics, read_data

OUT = Path("round5/results")
CHECKPOINT = Path("round5/checkpoints/adapter")


def restore(work, name, rows, menu, world):
    shards = [
        json.loads((work / "output" / f"{name}_{rank}.json").read_text())
        for rank in range(world)
    ]
    merged = [None] * len(rows)
    for rank, shard in enumerate(shards):
        assert len(shard["values"]) == len(rows[rank::world])
        merged[rank::world] = shard["values"]
    values = []
    for row, (chat_id, options), (index, margin) in zip(
        rows, menu, merged, strict=True
    ):
        assert (
            row["chat_id"] == chat_id and options[0] == "NONE" and math.isfinite(margin)
        )
        if index == "NONE":
            assert len(options) == 1
            price = "NONE"
        else:
            assert 0 < int(index) < len(options)
            price = options[int(index)]
        values.append((price, margin))
    with (OUT / f"qa_{name}_scores.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "best_candidate", "margin"])
        writer.writerows(
            (row["chat_id"], p, m) for row, (p, m) in zip(rows, values, strict=True)
        )
    if name != "cal":
        with (OUT / f"direct_{name}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["chat_id", "target_price"])
            writer.writerows(
                (row["chat_id"], p)
                for row, p in zip(rows, decide(values, 0.0), strict=True)
            )
    return values, [shard["seconds"] for shard in shards]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    work = parser.parse_args().work
    OUT.mkdir(exist_ok=True, parents=True)
    artifact = work / "output"
    meta = json.loads((artifact / "run.json").read_text())
    meta["reload"] = json.loads((artifact / "reload.json").read_text())
    meta["inputs"] = json.loads((work / "inputs.json").read_text())
    assert meta["train_chats"] == meta["inputs"]["train"]["used"]
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        original = artifact / "adapter" / name
        CHECKPOINT.mkdir(parents=True, exist_ok=True)
        copy = Path(shutil.copy2(original, CHECKPOINT))
        assert original.read_bytes() == copy.read_bytes()
    meta["adapter_sha256"] = hashlib.sha256(copy.read_bytes()).hexdigest()
    menu = json.loads((work / "choices.json").read_text())
    splits = read_data()[1:]
    meta["inference_seconds_per_gpu"] = {}
    scores = []
    for name, rows in zip(("cal", "val", "test"), splits, strict=True):
        values, times = restore(work, name, rows, menu[name], meta["gpus"])
        meta["inference_seconds_per_gpu"][name] = times
        scores.append(values)
    meta["direct_validation"] = metrics(splits[1], decide(scores[1], 0.0))
    seconds = meta.pop("seconds")
    finish("qa", splits, scores, seconds, meta, out=OUT)


if __name__ == "__main__":
    main()
