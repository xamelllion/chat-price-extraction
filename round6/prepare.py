"""Pack only token IDs and features for private inference with the frozen reranker."""

import argparse
import json
import sys
import tarfile
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))
from proposals import read_cached
from qa import MODELS, tokenizer_for
from rerank import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    tok = (
        AutoTokenizer.from_pretrained(args.tokenizer)
        if args.tokenizer
        else tokenizer_for(MODELS["small"])
    )
    dest = args.work / "input"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest / "frozen.bin", "w") as archive:
        for name, (rows, features) in zip(
            ("cal", "val"), read_cached()[1:3], strict=True
        ):
            docs = prepare(rows, features, tok, False)
            groups = [
                [[t.tolist(), [float(x) for x in feat]] for t, feat, _, _ in group]
                for group, _ in docs
            ]
            source = args.work / f"{name}.json"
            source.write_text(json.dumps(groups, separators=(",", ":")))
            archive.add(source, arcname=source.name)
            print(name, len(groups), flush=True)
        for file in (
            "round1/common.py",
            "round1/qa.py",
            "round1/rules.py",
            "round2/proposals.py",
            "round2/folds.py",
            "round2/rerank.py",
            "round2/checkpoints/reranker.pt",
        ):
            archive.add(file)


if __name__ == "__main__":
    main()
