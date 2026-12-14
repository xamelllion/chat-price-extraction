"""Train a single span reader. Evaluation answers never enter the GPU job."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from encoding import MODELS
from joint import JointReader, batches, inputs, loss, predict_windows
from transformers import get_cosine_schedule_with_warmup


def run(folder, out, seed, epochs):
    def read(split):
        return json.loads((folder / (split + ".json")).read_text())

    out.mkdir(exist_ok=True, parents=True)
    pack = read("pack")
    pad = pack["pad"]
    name = pack["model"]
    repo, revision, _ = MODELS[name]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = JointReader.from_base(repo, revision).cuda()
    large = name in ("rurob", "bge")
    data = read("train")
    schedule = [batches(data, 2048 if large else 3328, seed + i) for i in range(epochs)]
    total = sum(map(len, schedule))
    params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 1.4e-5 if large else 2.5e-5},
            {"params": params, "lr": 1.8e-4},
        ],
        weight_decay=0.01,
        fused=True,
    )
    lr = get_cosine_schedule_with_warmup(opt, round(total * 0.08), total)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    print(repo, revision, "seed", seed, "steps", total, flush=True)
    meta = {
        "model": name,
        "seed": seed,
        "epochs": epochs,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "params": sum(p.numel() for p in model.parameters()),
        "steps": total,
        "epoch_s": [],
        "skipped": 0,
    }
    for epoch, groups in enumerate(schedule, 1):
        model.train()
        start = time.monotonic()
        running = 0.0
        for step, ix in enumerate(groups, 1):
            items = [data[i] for i in ix]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                scores = model(*inputs(items, pad, "cuda"))
            objective = loss(scores, items)
            scaler.scale(objective).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            meta["skipped"] += int(scaler.get_scale() < scale)
            lr.step()
            running += objective.item()
            if step in (1, 20, len(groups)) or step % 200 == 0:
                print(
                    name,
                    epoch,
                    step,
                    len(groups),
                    round(running / step, 4),
                    "s",
                    round(time.monotonic() - start),
                    "skipped",
                    meta["skipped"],
                    "MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
            if meta["skipped"] > 45:
                raise RuntimeError("Unstable precision")
        meta["epoch_s"].append(time.monotonic() - start)
    meta["peak_mib"] = torch.cuda.max_memory_allocated() // 2**20
    del opt, lr, scaler, data
    torch.save(model.state_dict(), out / "model.pt")
    for split in ("cal", "val", "test"):
        batch = read(split)
        start = time.monotonic()
        values = predict_windows(model, batch, pad)
        meta[split + "_s"] = time.monotonic() - start
        (out / (split + ".json")).write_text(
            json.dumps(values, separators=(",", ":"), allow_nan=False)
        )
        print(split, len(values), round(meta[split + "_s"], 1), flush=True)
    (out / "run.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    a = p.parse_args()
    run(a.folder, a.out, a.seed, a.epochs)
