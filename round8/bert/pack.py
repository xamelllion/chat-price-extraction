"""Build the input to the span model. Reversible tokens stay private."""

import argparse
import gzip
import json
import sys
import tarfile
from pathlib import Path

from encoding import MODELS, encode
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("round1", "round7")]
from common import read_data
from preprocess import clean


def run(work, model, use_hint):
    tok = AutoTokenizer.from_pretrained(work / model)
    train, cal, val, test = read_data()
    train, _, filtered = clean(train, cal, val)
    report = {
        "model": model,
        "hint": use_hint,
        "name": MODELS[model][0],
        "excluded": filtered,
        "pad": tok.pad_token_id,
    }
    dest = work / (model if use_hint else model + "_plain")
    with tarfile.open(dest / "data.tgz", "w:gz", compresslevel=2) as bundle:
        for name, rows in zip(
            ["train", "cal", "val", "test"], [train, cal, val, test], strict=True
        ):
            train_mode = name == "train"
            items = []
            coords = []
            dropped = 0
            max_gold = 0
            for doc, row in enumerate(rows):
                windows = encode(
                    row, tok, MODELS[model][2], training=train_mode, use_hint=use_hint
                )
                if not windows:
                    dropped += 1
                for ids, loc, pairs in windows:
                    ids_plain = [int(t) for t in ids]
                    if pairs:
                        max_gold = max(max_gold, max(b - a + 1 for a, b in pairs))
                    weight = {"Services": 2.0, "Realty": 1.3}.get(row["vertical"], 1.0)
                    items.append([ids_plain, [k for k, a, b in loc], pairs, weight])
                    if not train_mode:
                        coords.append((doc, loc))
            if not train_mode:
                with gzip.open(
                    dest / f"{name}_coords.json.gz", "wt", compresslevel=2
                ) as f:
                    json.dump(coords, f, separators=(",", ":"))
            path = dest / f"{name}.json"
            path.write_text(json.dumps(items, separators=(",", ":")))
            bundle.add(path, arcname=path.name)
            report[name] = {
                "rows": len(rows),
                "windows": len(items),
                "tokens": sum(len(i[0]) for i in items),
                "max_gold": max_gold,
                "dropped": dropped,
            }
            print(model, name, report[name], flush=True)
        path = dest / "pack.json"
        path.write_text(json.dumps(report, indent=2))
        bundle.add(path, arcname=path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--plain", action="store_true")
    a = p.parse_args()
    if a.plain:
        (a.work / (a.model + "_plain")).mkdir(exist_ok=True)
    run(a.work, a.model, not a.plain)
