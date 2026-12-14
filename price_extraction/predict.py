"""Predict verbatim prices with the fine-tuned reader and reranker."""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .candidates import extract, qa_answer
from .combine import choose, write_predictions
from .evaluate import read_chats, verify
from .reader import Reader
from .rerank import Ranker, prepare, run_epoch


def load_stage(folder, name, filename, cls, device):
    source = folder / name
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    model = cls(AutoModel.from_config(config, attn_implementation="sdpa"))
    weights = torch.load(
        folder / filename, weights_only=True, map_location="cpu", mmap=True
    )
    model.load_state_dict(weights, assign=True)
    return model.to(device).eval(), tokenizer


@torch.inference_mode()
def predict(rows, folder, device):
    cuts = json.loads((folder / "thresholds.json").read_text(encoding="utf-8"))
    words = re.compile(
        (folder / "words.txt").read_text(encoding="utf-8"), re.IGNORECASE
    )
    reader, tok = load_stage(folder, "base", "reader.pt", Reader, device)
    groups = extract(reader, tok, rows, words)
    answers = {}
    keep = []
    for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
        text, margin = qa_answer(row, group)
        answer = text if margin >= cuts["qa"] else "NONE"
        answers[row["chat_id"]] = answer
        if answer != "NONE":
            keep.append(i)
    if keep:
        del reader
        ranker, tok = load_stage(folder, "small", "reranker.pt", Ranker, device)
        docs = prepare([rows[i] for i in keep], [groups[i] for i in keep], tok, False)
        scores = run_epoch(ranker, docs, tok.pad_token_id)
        for i, (text, score) in zip(keep, scores, strict=True):
            key = rows[i]["chat_id"]
            answers[key] = choose(
                answers[key], text if score >= cuts["rerank"] else "NONE"
            )
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output path different from input")
    if not (args.artifacts / "thresholds.json").is_file():
        parser.error(
            f"Missing artifacts in {args.artifacts}. Run python -m price_extraction.train first or pass --artifacts."
        )
    torch.set_num_threads(3 if args.device == "cpu" else 2)
    rows = read_chats(args.input)
    answers = predict(rows, args.artifacts, args.device)
    verify(rows, answers)
    write_predictions(answers, args.output)
    print(f"{len(rows)} chats written to {args.output}")


if __name__ == "__main__":
    main()
