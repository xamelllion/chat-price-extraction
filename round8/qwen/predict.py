"""An independent Qwen reader. Only raw chats, the base model and one adapter are needed."""

import argparse
import sys
from pathlib import Path

from engine import generate, load_adapter
from price import MODEL, REVISION, encode, exact
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from io_utils import read_chats, write_predictions


def infer(rows, tok, model, shards=2):
    prompts = []
    answers = ["NONE"] * len(rows)
    for i, r in enumerate(rows):
        ids, _ = encode(r, tok)
        if ids:
            prompts.append((i, ids))
    # Preserve the training job's batch grouping even on a single card.
    for rank in range(shards):
        for i, seq, margin in generate(model, tok, prompts[rank::shards]):
            text = tok.decode(
                seq, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            answers[i] = exact(rows[i], text)
    return answers


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--adapter", type=Path, required=True)
    args = p.parse_args()
    if args.input.resolve() == args.output.resolve():
        p.error("Choose a separate output CSV")
    chats = read_chats(args.input)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    write_predictions(
        args.output, chats, infer(chats, tokenizer, load_adapter(args.adapter))
    )
