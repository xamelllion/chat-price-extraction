"""Create private, tokenized splits. Labels and IDs for evaluation stay local."""

import argparse
import json
import sys
import tarfile
from pathlib import Path

from price import encode
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("round1", "round7")]
from common import read_data
from preprocess import clean


def pack(work):
    tok = AutoTokenizer.from_pretrained(work / "tokenizer")
    train, cal, val, test = read_data()
    train, _, filtered = clean(train, cal, val)
    out = work / "q14"
    (out / "input").mkdir(parents=True, exist_ok=True)
    stats = {"excluded": filtered}
    with tarfile.open(out / "input" / "tokens.bin", "w:gz", compresslevel=2) as bundle:
        for name, rows in zip(
            ("train", "cal", "val", "test"), (train, cal, val, test), strict=True
        ):
            data = []
            clipped = 0
            dropped = 0
            for i, r in enumerate(rows):
                x, short = encode(r, tok)
                if not x:
                    if name == "train" and r["target"] != "NONE":
                        dropped += 1
                        print("Missed train label", r["target"])
                    continue
                clipped += int(short)
                if name == "train":
                    if (
                        short
                        and r["target"] != "NONE"
                        and r["target"] not in tok.decode(x)
                    ):
                        dropped += 1
                        continue
                    y = tok.encode(r["target"], add_special_tokens=False) + [
                        tok.eos_token_id
                    ]
                    data.append([x, y])
                else:
                    data.append([i, x])
            ids = 0 if name == "train" else 1
            stats[name] = {
                "rows": len(rows),
                "used": len(data),
                "clipped": clipped,
                "dropped_positive_train": dropped,
                "tokens": sum(len(z[ids]) for z in data),
                "max_len": max(len(z[ids]) for z in data),
            }
            path = out / f"{name}.json"
            path.write_text(json.dumps(data, separators=(",", ":")))
            bundle.add(path, arcname=path.name)
            print(name, stats[name], flush=True)
    (out / "pack.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    pack(p.parse_args().work)
