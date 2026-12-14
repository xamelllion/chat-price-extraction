"""Fit BaseTripleMerge on packed windows. Return scored offsets, never generated text."""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round1"))
from qa import MODELS, Reader, batches, tensors, tokenizer_for


def load(path, training=False):
    size, encoded = json.loads(path.read_text())
    windows = []
    for doc, ids, loc, gold in encoded:
        coords = np.array(loc, dtype=np.int32)
        if training:
            coords = coords[:, None]
        windows.append((doc, ids, [0] * len(ids), coords, gold))
    return size, windows


def fit_reader(name, windows, epochs=2):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    model_id = MODELS["base_merge"]
    tok = tokenizer_for(model_id)
    reader = Reader(model_id).cuda()
    optimizer = torch.optim.AdamW(
        reader.parameters(), lr=3e-5, weight_decay=0.01, fused=True
    )
    schedule = [batches(windows, True) for _ in range(epochs)]
    steps = sum(map(len, schedule))
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")
    begin = time.monotonic()
    print(name, "training", len(windows), "windows", steps, "steps", flush=True)
    reader.train()
    for epoch, groups in enumerate(schedule, 1):
        for step, ix in enumerate(groups, 1):
            items = [windows[i] for i in ix]
            ids, types, attention, allowed = tensors(items, tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = reader(ids, types, attention)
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
                    name,
                    epoch,
                    step,
                    len(groups),
                    round(loss.item(), 3),
                    round(time.monotonic() - begin),
                    flush=True,
                )
    torch.cuda.synchronize()
    seconds = time.monotonic() - begin
    return reader, tok, seconds, len(windows)


@torch.inference_mode()
def top_spans(model, windows, pad, size):
    model.eval()
    docs = [{} for _ in range(size)]
    for ix in batches(windows, False):
        items = [windows[i] for i in ix]
        ids, types, mask, _ = tensors(items, pad)
        with torch.autocast("cuda", dtype=torch.float16):
            raw = model(ids, types, mask)
        for (doc, _, _, loc, _), logits in zip(items, raw.cpu().numpy(), strict=True):
            n = len(loc)
            begins = np.arange(n)[:, None]
            ends = begins + np.arange(min(n, 48))
            clipped = np.minimum(ends, n - 1)
            valid = (
                (ends < n)
                & (loc[:, 0, None] >= 0)
                & (loc[:, 0, None] == loc[clipped, 0])
            )
            scores = np.where(
                valid,
                logits[:n, 0, None] + logits[clipped, 1] - logits[0].sum(),
                -np.inf,
            )
            k = min(12, scores.size)
            for flat in np.argpartition(scores.ravel(), -k)[-k:]:
                score = float(scores.flat[flat])
                if not np.isfinite(score):
                    continue
                a, d = divmod(int(flat), scores.shape[1])
                key = (int(loc[a, 0]), int(loc[a, 1]), int(loc[a + d, 2]))
                if key[2] > key[1]:
                    docs[doc][key] = max(docs[doc].get(key, -1e9), score)
    return [
        [
            [*key, score]
            for key, score in sorted(doc.items(), key=lambda x: (-x[1], x[0]))[:12]
        ]
        for doc in docs
    ]


def run(mode, output):
    output.mkdir(exist_ok=True, parents=True)
    _, train = load(Path(f"{mode}_train.json"), True)
    model, tok, seconds, count = fit_reader(mode, train)
    del train
    torch.save(model.state_dict(), output / f"{mode}.pt")
    meta = {
        "seconds": seconds,
        "train_windows": count,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "epoch_count": 2,
        "seed": 42,
    }
    (output / f"{mode}.json").write_text(json.dumps(meta, indent=2))
    for split in ("cal", "val", "test"):
        size, windows = load(Path(f"{mode}_{split}.json"))
        scores = top_spans(model, windows, tok.pad_token_id, size)
        (output / f"{mode}_{split}.json").write_text(
            json.dumps(scores, allow_nan=False)
        )
        print(mode, split, size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
