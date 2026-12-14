"""Reconstruct local candidates from anonymous span indices or generated token IDs."""

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

from bert.encoding import decode
from io_utils import validate
from qwen.price import exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "round1"))
from common import read_data

SPLITS = ("cal", "val", "test")
OUT = ROOT / "round8/results"


def signature(rows):
    # Include row order and text but never gold labels.
    return hashlib.sha256(
        json.dumps(
            [(r["chat_id"], r["vertical"], r["key"]) for r in rows], ensure_ascii=False
        ).encode()
    ).hexdigest()


def save(candidates, rows, path):
    assert len(candidates) == len(rows)
    validate(rows, [c[0][0] if c else "NONE" for c in candidates], unique=False)
    with gzip.open(path, "wt", compresslevel=5) as f:
        json.dump(
            {"digest": signature(rows), "candidates": candidates},
            f,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )


def load(path, rows):
    with gzip.open(path, "rt") as f:
        values = json.load(f)
    if signature(rows) != values["digest"]:
        raise ValueError(f"Raw data or row order differs from {path}")
    return values["candidates"]


def spans(work, trial, data):
    base = work / "bert"
    run = base / trial
    info = json.loads((run / "run.json").read_text())
    folder = base / info["model"]
    if "plain" in trial:
        folder = base / (info["model"] + "_plain")
    target = OUT / "bert" / trial
    target.mkdir(exist_ok=True, parents=True)
    for name, rows in zip(SPLITS, data, strict=True):
        with gzip.open(folder / f"{name}_coords.json.gz", "rt") as f:
            coords = json.load(f)
        scores = json.loads((run / f"{name}.json").read_text())
        results = decode(rows, coords, scores)
        save(results, rows, target / f"{name}.json.gz")
    for f in ("model.sha256", "run.json"):
        shutil.copyfile(run / f, target / f)
    shutil.copyfile(folder / "pack.json", target / "pack.json")


def generated(work, trial, data, source):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(work / "tokenizer")
    base = work / source
    run = base / "output"
    info = json.loads((run / f"{trial}.json").read_text())
    target = OUT / "qwen" / (source + "_" + trial)
    target.mkdir(exist_ok=True, parents=True)
    for name, rows in zip(SPLITS, data, strict=True):
        inputs = json.loads((base / f"{name}.json").read_text())
        scores = [[] for _ in rows]
        shard_times = []
        rejected = 0
        for rank in range(info["world"]):
            payload = json.loads((run / f"{trial}_{name}_{rank}.json").read_text())
            shard_times.append(payload["seconds"])
            results = payload["results"]
            assert [i for i, _, _ in results] == [
                i for i, _ in inputs[rank :: info["world"]]
            ]
            for i, seq, margin in results:
                text = tok.decode(
                    seq, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ).strip()
                answer = exact(rows[i], text)
                rejected += int(answer != text)
                scores[i] = [(answer, margin)]
        info[name] = {"seconds_per_gpu": shard_times, "rejected": rejected}
        save(scores, rows, target / f"{name}.json.gz")
    shutil.copyfile(base / "pack.json", target / "pack.json")
    adapter = run / ("adapter" + str(info["epoch"]))
    dest = ROOT / "round8/checkpoints" / (source + "_" + trial)
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(adapter / file, dest / file)
    with (dest / "adapter_model.safetensors").open("rb") as f:
        info["adapter_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (target / "run.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("trial")
    parser.add_argument("--qwen")
    args = parser.parse_args()
    splits = read_data()[1:]
    if args.qwen:
        generated(args.work, args.trial, splits, args.qwen)
    else:
        spans(args.work, args.trial, splits)
