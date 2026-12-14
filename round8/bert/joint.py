"""One encoder. A single distribution over buyer spans and the no-answer outcome."""

import math
import random

import torch
from encoding import SPAN
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class JointReader(nn.Module):
    def __init__(self, encoder, rank=96):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(0.12)
        self.ends = nn.Linear(hidden, 2)
        self.left = nn.Linear(hidden, rank)
        self.right = nn.Linear(hidden, rank)
        self.null = nn.Linear(hidden, 1)
        self.length = nn.Parameter(torch.zeros(SPAN))

    @classmethod
    def from_base(cls, repo, revision):
        return cls(
            AutoModel.from_pretrained(
                repo, revision=revision, attn_implementation="sdpa"
            )
        )

    def forward(self, ids, mask, turn):
        h = self.dropout(
            self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        )
        s, e = self.ends(h).float().unbind(-1)
        a, b = self.left(h), self.right(h)
        # A banded bilinear score avoids a full L by L matrix.
        b = F.pad(b, (0, 0, 0, SPAN - 1)).unfold(1, SPAN, 1)
        interaction = (a.unsqueeze(-2) @ b).squeeze(-2).float() / math.sqrt(a.size(-1))
        spans = (
            s[:, :, None]
            + F.pad(e, (0, SPAN - 1)).unfold(1, SPAN, 1)
            + interaction
            + self.length
        )
        right = F.pad(turn, (0, SPAN - 1), value=-2).unfold(1, SPAN, 1)
        legal = (turn[:, :, None] >= 0) & (turn[:, :, None] == right)
        spans = spans.masked_fill(~legal, -1e5)
        return torch.cat([self.null(h[:, 0]).float(), spans.flatten(1)], dim=1)


def loss(scores, items):
    targets = [[1 + a * SPAN + b - a for a, b in item[2]] or [0] for item in items]
    width = max(map(len, targets))
    ids = torch.tensor(
        [t + [-1] * (width - len(t)) for t in targets], device=scores.device
    )
    correct = scores.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, -1e5)
    # Marginalize over all exact occurrences of the same price.
    nll = scores.logsumexp(1) - correct.logsumexp(1)
    margin = scores[:, 1:].logsumexp(1) - scores[:, 0]
    present = F.binary_cross_entropy_with_logits(
        margin, (ids[:, 0] > 0).float(), reduction="none"
    )
    weight = torch.tensor([r[3] for r in items], device=scores.device)
    return ((nll + 0.25 * present) * weight).sum() / weight.sum()


def batches(data, budget, seed=None):
    rng = random.Random(seed)
    idx = list(range(len(data)))
    if seed is not None:
        rng.shuffle(idx)
    idx.sort(key=lambda i: len(data[i][0]))
    result = []
    group = []
    for i in idx:
        if group and (len(group) >= 32 or (len(group) + 1) * len(data[i][0]) > budget):
            result.append(group)
            group = []
        group.append(i)
    if group:
        result.append(group)
    if seed is not None:
        rng.shuffle(result)
    return result


def inputs(items, pad, device):
    n = max(len(r[0]) for r in items)
    ids = torch.tensor([r[0] + [pad] * (n - len(r[0])) for r in items], device=device)
    turns = torch.tensor([r[1] + [-1] * (n - len(r[1])) for r in items], device=device)
    return ids, ids.ne(pad), turns


@torch.inference_mode()
def predict_windows(model, data, pad, budget=4096):
    model.eval()
    device = next(model.parameters()).device
    answers = [None] * len(data)
    for indices in batches(data, budget):
        items = [data[i] for i in indices]
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            scores = model(*inputs(items, pad, device))
        margins = scores[:, 1:] - scores[:, :1]
        vals, idx = margins.topk(12, dim=1)
        for i, spans, ss in zip(indices, idx.tolist(), vals.tolist(), strict=True):
            answers[i] = [
                [k // SPAN, k // SPAN + k % SPAN, v]
                for k, v in zip(spans, ss, strict=True)
                if v > -10000
            ]
    return answers
