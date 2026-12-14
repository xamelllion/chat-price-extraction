"""Encode inputs locally, check parity with round 3 and keep calibration/validation labels local."""

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / sub) for sub in ("round3", "round2", "round1")]
from proposals import read_cached
from selector import encode_prompt

SPLITS = ("train", "cal", "val", "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("tokenizer4", type=Path)
    args = parser.parse_args()
    work = args.work
    (work / "input").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer4)
    previous = AutoTokenizer.from_pretrained(work / "tokenizer06")
    meta = {}
    choices = {}
    with tarfile.open(
        work / "input" / "prompts.bin", "w:gz", compresslevel=3
    ) as bundle:
        for split, (rows, features) in zip(SPLITS, read_cached(), strict=True):
            encoded = []
            menu = []
            clipped = 0
            for row, (items, _) in zip(rows, features, strict=True):
                example = encode_prompt(row, items, tok)
                if example != encode_prompt(row, items, previous):
                    raise ValueError(f"{split} prompt mismatch at row {len(encoded)}")
                clipped += example.clipped
                if split == "train":
                    if example.label is None or len(example.choices) < 2:
                        continue
                    label = example.label
                else:
                    label = None
                    menu.append([row["chat_id"], example.choices])
                assert example.choices[0] == "NONE"
                encoded.append([example.ids, len(example.choices), label])
            if split != "train":
                choices[split] = menu
            path = work / f"{split}.json"
            path.write_text(json.dumps(encoded, separators=(",", ":")))
            bundle.add(path, arcname=path.name)
            meta[split] = {
                "rows": len(rows),
                "used": len(encoded),
                "clipped_before_filter": clipped,
                "tokens": sum(len(x[0]) for x in encoded),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            print(split, meta[split], flush=True)
        for file in (
            "round1/common.py",
            "round1/qa.py",
            "round1/rules.py",
            "round2/proposals.py",
            "round2/folds.py",
            "round3/selector.py",
            "round4/experiment.py",
            "round5/train.py",
        ):
            bundle.add(file)
    (work / "choices.json").write_text(json.dumps(choices, ensure_ascii=False))
    (work / "inputs.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
