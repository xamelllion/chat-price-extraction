"""Standalone joint-span inference from a local checkpoint and raw Avito CSV."""

import argparse
import sys
from pathlib import Path

import torch
from encoding import MODELS, decode, encode
from joint import JointReader, predict_windows
from transformers import AutoConfig, AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from io_utils import read_chats, write_predictions


def reader(name, checkpoint, device, local_config=None):
    repo, rev, _ = MODELS[name]
    if local_config is not None:
        repo, rev = local_config, None
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    cfg = AutoConfig.from_pretrained(repo, revision=rev)
    model = JointReader(AutoModel.from_config(cfg, attn_implementation="sdpa"))
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    model.load_state_dict(state, assign=True)
    return model.to(device).eval(), tok


def infer(rows, model, tok, name, use_hint=True):
    data = []
    coords = []
    for doc, r in enumerate(rows):
        for ids, loc, _ in encode(r, tok, MODELS[name][2], use_hint=use_hint):
            data.append([ids, [m for m, a, b in loc]])
            coords.append((doc, loc))
    return decode(rows, coords, predict_windows(model, data, tok.pad_token_id))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", choices=MODELS, default="deepvk")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.input.resolve() == a.output.resolve():
        p.error("Choose a separate output CSV")
    rows = read_chats(a.input)
    if a.cpu:
        torch.set_num_threads(3)
    model, tok = reader(a.model, a.checkpoint, "cpu" if a.cpu else "cuda", a.config)
    candidates = infer(rows, model, tok, a.model, not a.plain)
    predictions = [
        scores[0][0] if scores and scores[0][1] >= a.threshold else "NONE"
        for scores in candidates
    ]
    write_predictions(a.output, rows, predictions)
