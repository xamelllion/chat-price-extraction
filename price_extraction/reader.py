"""Fine-tune a token-boundary reader. Run from the repository root."""

import math
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

BASE = "MTSAIR/RuModernBertBaseTripleMerge"
SMALL = "MTSAIR/RuModernBertSmall"
REVISIONS = {
    SMALL: "d3a019b2d1dab84c71763c9eb1bd29635bd0ee37",
    BASE: "b34670b0e4d3db74bbb2e4f7607238b05669821e",
}


def tokenizer_for(backbone):
    return AutoTokenizer.from_pretrained(
        backbone, revision=REVISIONS[backbone], use_fast=True
    )


QUESTION = "Какую максимальную цену покупатель предложил или назвал приемлемой?"
MAX_LENGTH = 384


def encode(rows, tokenizer, training=False):
    """Store native string offsets, permitted turn IDs and all gold alignments."""
    windows = []
    for doc, row in enumerate(rows):
        context = row["vertical"] + "\n"
        turns, gold = [], []
        target = row.get("target", "NONE")
        for i, msg in enumerate(row["messages"]):
            context += "Продавец: " if msg["side"] else "Покупатель: "
            at = len(context)
            value = msg["text"]
            context += value + "\n"
            if msg["side"]:
                continue
            turns.append((i, at, at + len(value)))
            if training and target != "NONE":
                pos = value.find(target)
                while pos >= 0:
                    end = pos + len(target)
                    embedded = (
                        pos and value[pos - 1].isdigit() and target[0].isdigit()
                    ) or (
                        end < len(value)
                        and value[end].isdigit()
                        and target[-1].isdigit()
                    )
                    if not embedded:
                        gold.append((at + pos, at + end))
                    pos = value.find(target, pos + 1)
        batch = tokenizer(
            QUESTION,
            context,
            max_length=MAX_LENGTH,
            stride=112,
            truncation="only_second",
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )
        local = []
        for j, ids in enumerate(batch["input_ids"]):
            loc = np.full((len(ids), 3), -1, dtype=np.int32)
            turn = 0
            starts, ends = {}, {}
            for k, ((a, b), seq) in enumerate(
                zip(batch["offset_mapping"][j], batch.sequence_ids(j))
            ):
                if seq != 1 or a == b:
                    continue
                while turn < len(turns) and a >= turns[turn][2]:
                    turn += 1
                if turn < len(turns):
                    i, left, right = turns[turn]
                    if left <= a < b <= right:
                        loc[k] = (i, a - left, b - left)
                        starts[a], ends[b] = k, k
            pairs = [(starts[a], ends[b]) for a, b in gold if a in starts and b in ends]
            local.append((doc, ids, loc, pairs))
        if training and target != "NONE" and not any(w[-1] for w in local):
            continue
        windows.extend(local)
    return windows


def batches(windows, shuffle):
    indices = sorted(range(len(windows)), key=lambda i: len(windows[i][1]))
    rng = random.Random(random.randrange(2**32))
    if shuffle:
        for i in range(0, len(indices), 96):
            group = indices[i : i + 96]
            rng.shuffle(group)
            indices[i : i + 96] = group
    result, start = [], 0
    while start < len(indices):
        length = len(windows[indices[min(start + 31, len(indices) - 1)]][1])
        size = min(32, max(4, 2400 // length))
        result.append(indices[start : start + size])
        start += size
    if shuffle:
        rng.shuffle(result)
    return result


class Reader(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 2)

    def forward(self, ids, attention):
        hidden = self.encoder(input_ids=ids, attention_mask=attention).last_hidden_state
        return self.head(hidden).float()


def pretrained(name):
    return AutoModel.from_pretrained(
        name, revision=REVISIONS[name], attn_implementation="sdpa"
    )


def tensors(items, pad, device):
    width = math.ceil(max(len(w[1]) for w in items) / 8) * 8
    ids = np.full((len(items), width), pad, dtype=np.int64)
    attention = np.zeros_like(ids)
    allowed = np.zeros_like(ids, dtype=bool)

    for i, (_, tokens, loc, _) in enumerate(items):
        n = len(tokens)
        ids[i, :n], attention[i, :n] = tokens, 1
        allowed[i, :n] = loc[:, 0] >= 0
        allowed[i, 0] = True
    return tuple(torch.as_tensor(x, device=device) for x in (ids, attention, allowed))


def fit_reader(train, tok, epochs=2):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    windows = encode(train, tok, True)
    reader = Reader(pretrained(BASE)).cuda()
    optimizer = torch.optim.AdamW(
        reader.parameters(), lr=3e-5, weight_decay=0.01, fused=True
    )
    schedule = [batches(windows, True) for _ in range(epochs)]
    steps = sum(map(len, schedule))
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    begin = time.monotonic()
    print(BASE, "training", len(windows), "windows", steps, "steps", flush=True)
    reader.train()
    for epoch, groups in enumerate(schedule, 1):
        for step, ix in enumerate(groups, 1):
            items = [windows[i] for i in ix]
            ids, attention, allowed = tensors(items, tok.pad_token_id, "cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = reader(ids, attention)
            logp = logits.masked_fill(~allowed[:, :, None], -1e5).log_softmax(dim=1)
            pairs = [w[-1] or [(0, 0)] for w in items]
            width = max(map(len, pairs))
            padded = [v + [(0, 0)] * (width - len(v)) for v in pairs]
            idx = torch.tensor(padded, device="cuda")
            valid = (
                torch.arange(width, device="cuda")[None, :]
                < torch.tensor(list(map(len, pairs)), device="cuda")[:, None]
            )
            prob = logp[:, :, 0].gather(1, idx[:, :, 0]) + logp[:, :, 1].gather(
                1, idx[:, :, 1]
            )
            loss = -prob.masked_fill(~valid, -1e5).logsumexp(1).mean() / 2
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step % 150 == 0 or step == len(groups):
                print(
                    BASE,
                    epoch,
                    step,
                    len(groups),
                    round(loss.item(), 3),
                    round(time.monotonic() - begin),
                    flush=True,
                )
    torch.cuda.synchronize()
    return reader
