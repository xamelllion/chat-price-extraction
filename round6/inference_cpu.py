"""Reproduce the frozen ranker on CPU in FP32, using the local files from prepare.py."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))
from rerank import passes


class CpuRanker(nn.Module):
    """Same parameters as round2.rerank.Ranker, with no CUDA-specific operations."""

    def __init__(self, config):
        super().__init__()
        self.encoder = AutoModel.from_config(config, attn_implementation="sdpa")
        self.scorer = nn.Sequential(
            nn.Linear(config.hidden_size + 8, 96), nn.GELU(), nn.Linear(96, 1)
        )
        self.prior_scale = nn.Parameter(torch.tensor(0.65))

    def forward(self, candidates, pad):
        ids = pad_sequence(
            [c[0] for c in candidates], batch_first=True, padding_value=pad
        )
        feat = torch.tensor([c[1] for c in candidates], dtype=torch.float32)
        cls = self.encoder(input_ids=ids, attention_mask=ids.ne(pad)).last_hidden_state[
            :, 0
        ]
        residual = self.scorer(torch.cat((cls, feat), 1)).flatten()
        return residual.float() + self.prior_scale * feat[:, 0] * 12


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    work = parser.parse_args().work
    torch.set_num_threads(3)
    model = CpuRanker(AutoConfig.from_pretrained(work / "tokenizer"))
    model.load_state_dict(
        torch.load(
            "round2/checkpoints/reranker.pt", weights_only=True, map_location="cpu"
        )
    )
    tok = AutoTokenizer.from_pretrained(work / "tokenizer")
    (work / "cpu").mkdir(exist_ok=True)
    for name in ("cal", "val"):
        groups = json.loads((work / f"{name}.json").read_text())
        docs = [
            (
                [
                    (torch.tensor(ids), feat, str(k), 0.0)
                    for k, (ids, feat) in enumerate(group)
                ],
                None,
            )
            for group in groups
        ]
        scores = passes(model, docs, tok.pad_token_id)
        (work / "cpu" / f"{name}.json").write_text(json.dumps(scores, allow_nan=False))
        print(name, len(scores), flush=True)


if __name__ == "__main__":
    main()
