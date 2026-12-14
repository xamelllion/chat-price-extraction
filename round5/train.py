"""One QLoRA epoch on the exact round-three prompts, two microbatches per update."""

import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.functional import cross_entropy
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round4"))
from experiment import (
    MODEL,
    REVISION,
    TRAIN_TOKENS,
    Example,
    batches,
    letter_weights,
    logits,
    model_for,
    select,
)

OUT = Path("/kaggle/working")


def examples(name):
    rows = json.loads(Path(f"{name}.json").read_text())
    return [
        Example(ids, ["NONE"] + [str(i) for i in range(1, n)], label, False)
        for ids, n, label in rows
    ]


def average_grads(params):
    # Only the small, trainable adapters cross the process boundary.
    grads = [p.grad for p in params]
    flat = torch.cat([g.flatten() for g in grads]).cpu()
    dist.all_reduce(flat)
    chunks = flat.div_(2).cuda().split([g.numel() for g in grads])
    for grad, chunk in zip(grads, chunks, strict=True):
        grad.copy_(chunk.view_as(grad))


def train(model, tok, rank, world):
    data = examples("train")
    assert all(e.label is not None and 0 <= e.label < len(e.choices) for e in data)
    random.seed(42)
    groups = batches(data, TRAIN_TOKENS, True)
    steps = (len(groups) + 1) // 2
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, fused=True)
    schedule = get_cosine_schedule_with_warmup(optimizer, round(0.04 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    model.train()
    weights = letter_weights(model, tok)
    # Start with identical parameters and independent dropout on each GPU.
    if world == 2:
        for p in params:
            values = p.detach().cpu()
            dist.broadcast(values, src=0)
            p.data.copy_(values)
    torch.manual_seed(42 + rank)
    start = time.monotonic()
    running = 0.0
    skipped = 0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pair = groups[2 * step : 2 * step + 2]
        assigned = pair if world == 1 else [pair[rank % len(pair)]]
        for ix in assigned:
            batch = [data[i] for i in ix]
            labels = torch.tensor([e.label for e in batch], device="cuda")
            loss = cross_entropy(
                logits(model, batch, tok.pad_token_id, weights), labels
            )
            scaler.scale(loss / len(assigned)).backward()
            running += loss.item() / len(assigned)
        if world == 2:
            average_grads(params)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < before)
        schedule.step()
        if step + 1 in (1, 5, 20, steps) or (step + 1) % 100 == 0:
            avg = torch.tensor(running / (step + 1), dtype=torch.float64)
            if world == 2:
                dist.all_reduce(avg)
            if rank == 0:
                print(
                    "step",
                    step + 1,
                    steps,
                    "mean loss",
                    round(avg.item() / world, 4),
                    "elapsed",
                    round(time.monotonic() - start),
                    "skipped",
                    skipped,
                    "peak MiB",
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    peak = torch.tensor(torch.cuda.max_memory_allocated() // 2**20)
    if world == 2:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        model.save_pretrained(OUT / "adapter")
        meta = {
            "backbone": MODEL,
            "revision": REVISION,
            "seconds": elapsed,
            "epochs": 1,
            "train_chats": len(data),
            "gpus": world,
            "gpu": torch.cuda.get_device_name(),
            "peak_train_mib": int(peak),
            "steps": steps,
            "skipped": skipped,
            "seed": 42,
            "torch": torch.__version__,
        }
        (OUT / "run.json").write_text(json.dumps(meta, indent=2))
    if world == 2:
        dist.barrier()


def main(rank, world):
    random.seed(42)
    torch.manual_seed(42)
    if world == 2:
        dist.init_process_group(
            "gloo",
            init_method=Path("sync").resolve().as_uri(),
            rank=rank,
            world_size=world,
        )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = model_for("select")
    train(model, tok, rank, world)
    if world == 2:
        dist.destroy_process_group()
    model.eval()
    for name in ("val", "test", "cal"):
        data = examples(name)[rank::world]
        start = time.monotonic()
        values = select(model, tok, data)
        elapsed = time.monotonic() - start
        result = {"values": values, "seconds": elapsed}
        (OUT / f"{name}_{rank}.json").write_text(json.dumps(result, allow_nan=False))
        print("predicted", rank, name, len(data), round(elapsed), flush=True)
    if rank == 0:
        # Check that reloading the saved adapter recovers the first 100 decisions.
        import experiment

        ref = examples("val")[:100]
        expected = select(model, tok, ref)
        del model
        torch.cuda.empty_cache()
        experiment.WEIGHTS = OUT
        actual = select(model_for("adapter", trained=True), tok, ref)
        check = {
            "checked": len(ref),
            "exact": sum(a == b for a, b in zip(expected, actual, strict=True)),
        }
        (OUT / "reload.json").write_text(json.dumps(check))
        print("reload", check, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
