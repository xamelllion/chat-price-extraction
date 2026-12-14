"""One-token choice over extractive price candidates using a LoRA-tuned Qwen."""

import csv
import json
import random
import string
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.functional import cross_entropy, linear
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "round2"), str(ROOT / "round1")]
from common import decide, finish, metrics
from proposals import read_cached

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
ADAPTER = Path("round3/checkpoints/qwen")
OUT = Path("round3/results")
LETTERS = string.ascii_uppercase[:14]
LIMIT = 768
BATCH_TOKENS = 3000
PROMPT = (
    "Выбери максимальную цену, которую покупатель сам предложил или назвал приемлемой. "
    "Для диапазона бери верхнюю границу. Исключи доставку, скидку и доплату при обмене. "
    "Если подходящей цены нет, выбери NONE. Ответь одной буквой."
)


@dataclass
class Example:
    ids: list[int]
    choices: list[str]
    label: int | None
    clipped: bool


def options(row, items):
    choices = ["NONE"]
    turns = []
    margins = []
    for (turn, start, end), score, _, _ in items:
        price = row["messages"][turn]["text"][start:end]
        if price and price not in choices:
            choices.append(price)
            turns.append(turn)
            margins.append(round(score))
    if len(choices) > len(LETTERS):
        raise ValueError("Too many options")
    return choices, turns, margins


def encode_prompt(row, items, tok):
    choices, turns, margins = options(row, items)
    lines = ["A NONE"]
    for letter, text, margin in zip(LETTERS[1:], choices[1:], margins):
        lines.append(f"{letter} {json.dumps(text, ensure_ascii=False)} ({margin})")
    menu = "\nВарианты (в скобках оценка QA)\n" + "\n".join(lines)
    dialog = [
        ("Продавец" if m["side"] else "Покупатель") + " — " + m["text"]
        for m in row["messages"]
    ]
    prompt = PROMPT + "\n" + row["vertical"] + "\n"

    def render(context):
        messages = [{"role": "user", "content": prompt + context + menu}]
        return tok.apply_chat_template(
            messages, tokenize=False, enable_thinking=False, add_generation_prompt=True
        )

    ids = tok.encode(render("\n".join(dialog)), add_special_tokens=False)
    clipped = len(ids) > LIMIT
    if clipped:
        # Keep the candidate turns and their neighbors first, in chronological order.
        selected = set()
        budget = max(
            0, LIMIT - len(tok.encode(render(""), add_special_tokens=False)) - 12
        )
        for offset in (0, -1, 1, -2, 2):
            for turn in turns:
                i = turn + offset
                if i not in selected and 0 <= i < len(dialog):
                    cost = len(tok.encode(dialog[i], add_special_tokens=False)) + 1
                    if cost <= budget:
                        selected.add(i)
                        budget -= cost
        if selected:
            context = "\n".join(dialog[i] for i in sorted(selected))
        elif turns:
            msg = dialog[turns[0]]
            pos = msg.find(choices[1])
            context = "Покупатель — …" + msg[max(0, pos - 180) : pos + 220]
        else:
            context = ""
        ids = tok.encode(render(context), add_special_tokens=False)
    target = row.get("target")
    label = choices.index(target) if target in choices else None
    return Example(ids, choices, label, clipped)


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def load_model(train):
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).cuda()
    base.config.use_cache = False
    if train:
        n = base.config.num_hidden_layers
        config = LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj", "o_proj", "down_proj"],
            layers_to_transform=list(range(n - 12, n)),
        )
        model = get_peft_model(base, config)
        model.print_trainable_parameters()
    else:
        model = PeftModel.from_pretrained(base, ADAPTER)
    return model


def groups(examples, train):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].ids))
    batches = []
    group = []
    for i in order:
        if group and (len(group) + 1) * len(examples[i].ids) > BATCH_TOKENS:
            batches.append(group)
            group = []
        group.append(i)
    if group:
        batches.append(group)
    if train:
        random.shuffle(batches)
    return batches


def letter_weights(model, tok):
    codes = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in codes)
    head = model.get_base_model().get_output_embeddings()
    assert head.bias is None and not head.weight.requires_grad
    return head.weight.detach()[[x[0] for x in codes]]


def logits(model, examples, pad, weights):
    lengths = torch.tensor([len(e.ids) for e in examples], device="cuda")
    width = max(len(e.ids) for e in examples)
    width = ((width + 7) // 8) * 8
    ids = torch.tensor(
        [e.ids + [pad] * (width - len(e.ids)) for e in examples], device="cuda"
    )
    mask = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
    with torch.autocast("cuda", dtype=torch.float16):
        hidden = (
            model.get_base_model()
            .model(input_ids=ids, attention_mask=mask, use_cache=False)
            .last_hidden_state
        )
        final = hidden[torch.arange(len(examples), device="cuda"), lengths - 1]
        scores = linear(final, weights).float()
    sizes = torch.tensor([len(e.choices) for e in examples], device="cuda")
    return scores.masked_fill(
        torch.arange(len(LETTERS), device="cuda")[None, :] >= sizes[:, None], -1e5
    )


@torch.inference_mode()
def score(model, tok, examples):
    model.eval()
    weights = letter_weights(model, tok)
    results = [("NONE", -1e9)] * len(examples)
    for indices in groups(examples, False):
        batch = [examples[i] for i in indices]
        values = logits(model, batch, tok.pad_token_id, weights).cpu()
        for i, s in zip(indices, values):
            if len(examples[i].choices) > 1:
                best = int(s[1:].argmax()) + 1
                results[i] = (examples[i].choices[best], float(s[best] - s[0]))
    return results


def fit(model, tok, examples):
    batches = groups(examples, True)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1.5e-4,
        weight_decay=0.01,
        fused=True,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optim, round(0.05 * len(batches)), len(batches)
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    weights = letter_weights(model, tok)
    model.train()
    start = time.monotonic()
    running = 0.0
    for step, indices in enumerate(batches, 1):
        batch = [examples[i] for i in indices]
        labels = torch.tensor([e.label for e in batch], device="cuda")
        optim.zero_grad(set_to_none=True)
        loss = cross_entropy(logits(model, batch, tok.pad_token_id, weights), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        scheduler.step()
        running += loss.item()
        if step in (1, 10) or step % 100 == 0 or step == len(batches):
            print(
                "step",
                step,
                len(batches),
                "avg_loss",
                round(running / step, 4),
                "elapsed",
                round(time.monotonic() - start),
                "MiB",
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    torch.cuda.synchronize()
    return time.monotonic() - start


def main():
    random.seed(42)
    torch.manual_seed(42)
    tok = tokenizer()
    data = read_cached()
    encoded = []
    for rows, features in data:
        examples = [
            encode_prompt(row, items, tok)
            for row, (items, _) in zip(rows, features, strict=True)
        ]
        print(
            "prompts",
            len(rows),
            "tokens",
            sum(len(e.ids) for e in examples),
            "clipped",
            sum(e.clipped for e in examples),
            "max",
            max(len(e.ids) for e in examples),
            flush=True,
        )
        encoded.append(examples)
    train = [e for e in encoded[0] if e.label is not None and len(e.choices) > 1]
    model = load_model(True)
    seconds = fit(model, tok, train)
    model.save_pretrained(ADAPTER)
    results = []
    for name, ex in zip(("cal", "val", "test"), encoded[1:]):
        start = time.monotonic()
        results.append(score(model, tok, ex))
        print("predicted", name, round(time.monotonic() - start), flush=True)
    metadata = {
        "backbone": MODEL,
        "revision": REVISION,
        "epochs": 1,
        "train_chats": len(train),
        "clipped_prompts": [sum(e.clipped for e in batch) for batch in encoded],
        "validation_uncalibrated": metrics(data[2][0], decide(results[1], 0.0)),
    }
    finish("qwen", [rows for rows, _ in data[1:]], results, seconds, metadata, out=OUT)
    for name, (rows, _), scores in zip(
        ("cal", "val", "test"), data[1:], results, strict=True
    ):
        with (OUT / f"qwen_{name}_scores.csv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["chat_id", "best_candidate", "margin"])
            writer.writerows(
                (row["chat_id"], s, p) for row, (s, p) in zip(rows, scores, strict=True)
            )


if __name__ == "__main__":
    main()
