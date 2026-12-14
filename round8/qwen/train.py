"""Answer-only QLoRA on one or two cards. All labels here come from train."""

import gc
import json
import random
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from engine import generate, load_base
from peft import LoraConfig, get_peft_model
from price import MODEL, REVISION
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

TOKENS = 1728
SEED = 42
EPOCHS = 2
OUT = Path("/kaggle/working")


def make_batches(rows, seed):
    # Each optimizer update sees 32 chats. Mix two different length groups.
    rng = random.Random(seed)
    rows = rows.copy()
    rng.shuffle(rows)
    rows.sort(key=lambda t: len(t[0]) + len(t[1]))
    groups = [rows[i : i + 16] for i in range(0, len(rows), 16)]
    rng.shuffle(groups)
    return [
        groups[i] + (groups[i + 1] if i + 1 < len(groups) else [])
        for i in range(0, len(groups), 2)
    ]


def split(rows):
    batch = []
    for x, y in sorted(rows, key=lambda t: len(t[0]) + len(t[1])):
        if batch and (len(batch) + 1) * (len(x) + len(y)) > TOKENS:
            yield batch
            batch = []
        batch.append((x, y))
    if batch:
        yield batch


def loss_sum(model, rows, pad):
    seq = [x + y[:-1] for x, y in rows]
    n = max(map(len, seq))
    ids = torch.tensor([s + [pad] * (n - len(s)) for s in seq], device="cuda")
    indices = [
        (i, len(x) - 1 + j) for i, (x, y) in enumerate(rows) for j in range(len(y))
    ]
    a, b = torch.tensor(indices, device="cuda").T
    target = torch.tensor([token for x, y in rows for token in y], device="cuda")
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.float16):
        # Causal attention hides right padding. Project only the answer positions.
        h = base.model(input_ids=ids, use_cache=False).last_hidden_state
        logits = base.get_output_embeddings()(h[a, b])
        return F.cross_entropy(logits.float(), target, reduction="sum")


def share(params, initialize=False):
    # No peer-to-peer/NCCL requirement. Keep synchronization buffers small.
    for i in range(0, len(params), 64):
        group = params[i : i + 64]
        tensors = [p.detach() if initialize else p.grad for p in group]
        flat = torch.cat([g.flatten() for g in tensors]).cpu()
        if initialize:
            dist.broadcast(flat, src=0)
        else:
            dist.all_reduce(flat)
        for t, x in zip(
            tensors, flat.cuda().split([g.numel() for g in tensors]), strict=True
        ):
            t.copy_(x.view_as(t))


def read(name):
    return json.loads(Path(name + ".json").read_text())


def evaluate(model, tok, epoch, rank, world):
    model.eval()
    for name in ("cal", "val", "test"):
        data = read(name)[rank::world]
        start = time.monotonic()
        result = generate(model, tok, data)
        elapsed = time.monotonic() - start
        (OUT / f"e{epoch}_{name}_{rank}.json").write_text(
            json.dumps({"results": result, "seconds": elapsed}, allow_nan=False)
        )
        print("inference", epoch, name, rank, len(result), round(elapsed), flush=True)


def main(rank, world):
    torch.manual_seed(SEED)
    random.seed(SEED)
    if world > 1:
        dist.init_process_group(
            "gloo",
            rank=rank,
            world_size=world,
            init_method=Path("sync").resolve().as_uri(),
            timeout=timedelta(minutes=40),
        )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = load_base()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        share(params, True)
    torch.manual_seed(SEED + rank)
    rows = read("train")
    steps = len(make_batches(rows, SEED))
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, fused=True)
    schedule = get_cosine_schedule_with_warmup(
        optimizer, round(0.05 * steps * EPOCHS), steps * EPOCHS
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=32)
    print(
        "start",
        rank,
        len(rows),
        "steps/epoch",
        steps,
        "MiB",
        torch.cuda.memory_allocated() // 2**20,
        flush=True,
    )
    start_all = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start = time.monotonic()
        skipped = 0
        total = 0.0
        for step, group in enumerate(make_batches(rows, SEED + epoch), 1):
            optimizer.zero_grad(set_to_none=True)
            count = sum(len(y) for x, y in group)
            for batch in split(group[rank::world]):
                loss = loss_sum(model, batch, tok.pad_token_id) / count
                scaler.scale(loss).backward()
                total += loss.item()
            if world > 1:
                share(params)
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < before)
            schedule.step()
            if step in (1, 2, 5, 10, steps) or step % 20 == 0:
                value = torch.tensor(total / step, dtype=torch.float64)
                if world > 1:
                    dist.all_reduce(value)
                if rank == 0:
                    print(
                        "epoch",
                        epoch,
                        "step",
                        step,
                        steps,
                        "loss",
                        round(value.item(), 4),
                        "s",
                        round(time.monotonic() - start),
                        "skipped",
                        skipped,
                        "norm",
                        round(norm.item(), 3),
                        "MiB",
                        torch.cuda.max_memory_allocated() // 2**20,
                        flush=True,
                    )
                if skipped > max(12, step // 5):
                    raise RuntimeError("unstable training")
        elapsed = time.monotonic() - start
        optimizer.zero_grad(set_to_none=True)
        if rank == 0:
            model.save_pretrained(OUT / f"adapter{epoch}")
            (OUT / f"e{epoch}.json").write_text(
                json.dumps(
                    {
                        "epoch": epoch,
                        "elapsed": elapsed,
                        "model": MODEL,
                        "revision": REVISION,
                        "world": world,
                        "train_size": len(rows),
                        "steps": steps,
                        "skipped": skipped,
                        "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
                        "gpu": torch.cuda.get_device_name(),
                        "torch": torch.__version__,
                        "seed": SEED,
                    }
                )
            )
        if world > 1:
            dist.barrier()
        gc.collect()
        torch.cuda.empty_cache()
        evaluate(model, tok, epoch, rank, world)
        if world > 1:
            dist.barrier()
        if time.monotonic() - start_all > 18000:
            break
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
