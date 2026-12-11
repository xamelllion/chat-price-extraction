"""Approach 3. Listwise cross-encoder for QA and rule candidates plus NONE."""

import math
import random
import time
from pathlib import Path

from proposals import CHECKPOINTS, read_cached
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, get_linear_schedule_with_warmup

from common import finish
from qa import MODELS, REVISIONS, tokenizer_for
from rules import amount

OUT = Path("round2/results")


def marked_input(tok, row, key):
    m, a, b = key
    msg = row["messages"][m]["text"]
    before = " ".join(
        ("Продавец: " if s["side"] else "Покупатель: ") + s["text"]
        for s in row["messages"][:m]
    )
    after = " ".join(
        ("Продавец: " if s["side"] else "Покупатель: ") + s["text"]
        for s in row["messages"][m + 1 :]
    )
    left = (before + " Покупатель: " + msg[:a])[-400:]
    right = (msg[b:] + " " + after)[:400]
    # Reserve space for the marked span even late in a long dialogue.
    parts = tok(
        [
            row["vertical"] + " Покупатель предлагает: «" + msg[a:b] + "»",
            left,
            "«" + msg[a:b] + "»",
            right,
        ],
        add_special_tokens=False,
    )["input_ids"]
    prompt, left_ids, focus, right_ids = parts
    return (
        [tok.cls_token_id]
        + prompt[:24]
        + [tok.sep_token_id]
        + left_ids[-44:]
        + focus[:28]
        + right_ids[:40]
        + [tok.sep_token_id]
    )


def prepare(rows, features, tok, training):
    docs = []
    for row, (items, _) in zip(rows, features, strict=True):
        vals = [
            amount(row["messages"][key[0]]["text"][key[1] : key[2]])
            for key, _, _, _ in items
        ]
        group = []
        for (key, margin, qa, rule), value in zip(items, vals):
            m, a, b = key
            text = row["messages"][m]["text"][a:b]
            numeric = [
                np.clip(margin, -35, 35) / 12,
                qa,
                rule,
                value / 16,
                sum(v > value for v in vals) / max(len(vals), 1),
                m / max(1, len(row["messages"]) - 1),
                math.log1p(len(text)) / 5,
                any(ch.isdigit() for ch in text),
            ]
            group.append(
                (torch.tensor(marked_input(tok, row, key)), numeric, text, margin)
            )
        if training and (
            not group
            or row["target"] != "NONE"
            and all(c[2] != row["target"] for c in group)
        ):
            continue
        docs.append((group, row.get("target")))
    return docs


def packs(docs, shuffle):
    order = list(range(len(docs)))
    if shuffle:
        random.shuffle(order)
    batch = []
    size = 0
    for i in order:
        length = len(docs[i][0])
        if size + length > 56 and batch:
            yield batch
            batch, size = [], 0
        batch.append(i)
        size += max(1, length)
    if batch:
        yield batch


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        model = MODELS["small"]
        self.encoder = AutoModel.from_pretrained(
            model, revision=REVISIONS[model], attn_implementation="sdpa"
        )
        self.scorer = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size + 8, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        self.prior_scale = nn.Parameter(torch.tensor(0.65))

    def forward(self, candidates, pad):
        ids = pad_sequence(
            [c[0] for c in candidates], batch_first=True, padding_value=pad
        ).cuda()
        feat = torch.tensor(
            [c[1] for c in candidates], device="cuda", dtype=torch.float32
        )
        with torch.autocast("cuda", dtype=torch.float16):
            cls = self.encoder(
                input_ids=ids, attention_mask=ids.ne(pad)
            ).last_hidden_state[:, 0]
            residual = self.scorer(torch.cat((cls, feat), 1)).flatten()
        return residual.float() + self.prior_scale * feat[:, 0] * 12


def passes(
    model, docs, pad, training=False, optimizer=None, scheduler=None, scaler=None
):
    model.train(training)
    answers = [("NONE", -1e9)] * len(docs)
    for step, indices in enumerate(packs(docs, training), 1):
        groups = [docs[i][0] for i in indices]
        flat = [c for g in groups for c in g]
        if not flat:
            continue
        with torch.set_grad_enabled(training):
            scores = model(flat, pad)
            by_chat = scores.split([len(g) for g in groups])
            losses = []
            for idx, g, s in zip(indices, groups, by_chat):
                if not g:
                    continue
                if training:
                    all_scores = torch.cat((s, s.new_zeros(1)))
                    wanted = [i for i, c in enumerate(g) if c[2] == docs[idx][1]] or [
                        len(g)
                    ]
                    losses.append(
                        all_scores.logsumexp(0) - all_scores[wanted].logsumexp(0)
                    )
                else:
                    best = int(s.argmax())
                    answers[idx] = (g[best][2], float(s[best]))
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(torch.stack(losses).mean()).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                if step % 500 == 0:
                    print("Ranker update", step, flush=True)
    return answers


def run():
    torch.manual_seed(42)
    random.seed(42)
    data = read_cached()
    tok = tokenizer_for(MODELS["small"])
    docs = [
        prepare(rows, features, tok, i == 0) for i, (rows, features) in enumerate(data)
    ]
    model = Ranker().cuda()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": model.scorer.parameters(), "lr": 5e-4},
            {"params": [model.prior_scale], "lr": 2e-4},
        ],
        weight_decay=0.01,
    )
    steps = 2 * sum(1 for _ in packs(docs[0], False))
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    begin = time.monotonic()
    for epoch in range(2):
        passes(model, docs[0], tok.pad_token_id, True, optimizer, scheduler, scaler)
        print("Ranker epoch", epoch + 1, round(time.monotonic() - begin), flush=True)
    seconds = time.monotonic() - begin
    torch.save(model.state_dict(), CHECKPOINTS / "reranker.pt")
    scores = [passes(model, d, tok.pad_token_id) for d in docs[1:]]
    finish(
        "rerank",
        [rows for rows, _ in data[1:]],
        scores,
        seconds,
        {"stage2_train_chats": len(docs[0]), "epochs": 2},
        out=OUT,
    )


if __name__ == "__main__":
    run()
