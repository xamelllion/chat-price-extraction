"""Train two independent Qwen3-4B adapters for buyer price extraction."""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.functional import cross_entropy
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("round3", "round2", "round1")]
from common import decide, finish, metrics, read_data
from proposals import read_cached
from selector import LETTERS, PROMPT, Example, letter_weights, logits, options

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
OUT = Path("round4/results")
WEIGHTS = Path("round4/checkpoints")
LIMIT = 768
TRAIN_TOKENS = 2560
INFER_TOKENS = 4800
INSTRUCTION = (
    "Найди максимальную цену, которую покупатель сам предложил или назвал приемлемой. "
    "Для диапазона бери верхнюю границу. Исключи доставку, скидку и доплату при обмене. "
    "Скопируй только сумму из реплики покупателя с исходными пробелами и валютой. "
    "Если подходящей цены нет, ответь NONE."
)


def model_for(mode, trained=False):
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        device_map={"": 0},
        dtype=torch.float16,
        quantization_config=config,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    if trained:
        return PeftModel.from_pretrained(base, WEIGHTS / mode).eval()
    n = base.config.num_hidden_layers
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "o_proj", "down_proj"],
        layers_to_transform=list(range(n - 12, n)),
    )
    model = get_peft_model(base, lora)
    model.print_trainable_parameters()
    return model


def prompt(row, tok, items=None):
    """The generator never receives candidates. The selector only sees their text."""
    lines = [
        ("Продавец" if m["side"] else "Покупатель") + " — " + m["text"]
        for m in row["messages"]
    ]
    choices = []
    menu = ""
    if items is not None:
        choices = options(row, items)[0]
        # Scramble even the position of NONE. ID is used as a seed and never enters the prompt.
        random.Random("42|" + row["chat_id"]).shuffle(choices)
        menu = "\nВарианты\n" + "\n".join(
            f"{letter} {json.dumps(value, ensure_ascii=False)}"
            for letter, value in zip(LETTERS, choices)
        )
    instructions = INSTRUCTION if items is None else PROMPT

    def render(dialogue):
        content = instructions + "\n" + row["vertical"] + "\n" + dialogue + menu
        text = tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        return tok.encode(text, add_special_tokens=False)

    ids = render("\n".join(lines))
    clipped = len(ids) > LIMIT
    if clipped:
        # Keep buyer turns with numbers plus neighboring turns, restoring chronological order.
        remaining = max(0, LIMIT - len(render("")) - 12)
        selected = set()
        buyers = [i for i, m in enumerate(row["messages"]) if not m["side"]]
        priority = [i for i in buyers if any(ch.isdigit() for ch in lines[i])]
        order = (
            priority
            + buyers
            + [i - 1 for i in buyers if i > 0]
            + list(range(len(lines)))
        )
        for i in dict.fromkeys(order):
            cost = len(tok.encode(lines[i], add_special_tokens=False)) + 1
            if cost <= remaining:
                selected.add(i)
                remaining -= cost
        if selected:
            ids = render("\n".join(lines[i] for i in sorted(selected)))
        else:
            ids = render(lines[order[0]][:400] if order else "")
    target = row.get("target")
    label = choices.index(target) if target in choices else None
    return Example(ids, choices, label, clipped)


def prepare(mode, tok, smoke):
    if mode == "generate":
        data = [(rows, None) for rows in read_data()]
    else:
        data = read_cached()
    splits = []
    for i, (rows, features) in enumerate(data):
        if smoke:
            rows = rows[:96]
        examples = []
        for j, row in enumerate(rows):
            e = prompt(row, tok, None if features is None else features[j][0])
            if i == 0:
                if mode == "select":
                    if len(e.choices) < 2 or e.label is None:
                        continue
                else:
                    target = row["target"]
                    if (
                        target != "NONE"
                        and e.clipped
                        and target not in tok.decode(e.ids)
                    ):
                        continue
                    e.label = tok.encode(target, add_special_tokens=False) + [
                        tok.eos_token_id
                    ]
            examples.append(e)
        print(
            "split",
            i,
            "used",
            len(examples),
            "clipped",
            sum(e.clipped for e in examples),
            "tokens",
            sum(len(e.ids) for e in examples),
            flush=True,
        )
        splits.append((rows, examples))
    return splits


def batches(examples, budget, training=False):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].ids))
    grouped = []
    group = []
    for index in order:
        if group and (len(group) + 1) * (len(examples[index].ids) + 16) > budget:
            grouped.append(group)
            group = []
        group.append(index)
    if group:
        grouped.append(group)
    if training:
        random.shuffle(grouped)
    return grouped


def generation_loss(model, examples, pad):
    # Only the continuation, including the stop token, is supervised.
    seqs = [e.ids + e.label[:-1] for e in examples]
    width = max(map(len, seqs))
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device="cuda")
    positions = []
    targets = []
    for i, e in enumerate(examples):
        positions.extend((i, len(e.ids) - 1 + j) for j in range(len(e.label)))
        targets.extend(e.label)
    indices = torch.tensor(positions, device="cuda")
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.float16):
        # Causal attention makes right padding invisible to every supervised position.
        hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
        output = base.get_output_embeddings()(hidden[indices[:, 0], indices[:, 1]])
        return cross_entropy(output.float(), torch.tensor(targets, device="cuda"))


def fit(mode, model, tok, examples, smoke=False):
    groups = batches(examples, TRAIN_TOKENS, True)
    if smoke:
        groups = sorted(groups, key=lambda g: -len(examples[g[-1]].ids))[:5]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, fused=True)
    accumulation = 2
    steps = (len(groups) + accumulation - 1) // accumulation
    schedule = get_cosine_schedule_with_warmup(optimizer, round(0.04 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    model.train()
    weights = letter_weights(model, tok) if mode == "select" else None
    start = time.monotonic()
    running = 0.0
    optimizer.zero_grad(set_to_none=True)
    for step, ix in enumerate(groups, 1):
        batch = [examples[i] for i in ix]
        if mode == "generate":
            loss = generation_loss(model, batch, tok.pad_token_id)
        else:
            labels = torch.tensor([e.label for e in batch], device="cuda")
            loss = cross_entropy(
                logits(model, batch, tok.pad_token_id, weights), labels
            )
        count = min(
            accumulation, len(groups) - ((step - 1) // accumulation) * accumulation
        )
        scaler.scale(loss / count).backward()
        if step % accumulation == 0 or step == len(groups):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
        running += loss.item()
        if step in (1, 5, 20) or step % 100 == 0 or step == len(groups):
            print(
                mode,
                step,
                len(groups),
                "loss",
                round(running / step, 4),
                "elapsed",
                round(time.monotonic() - start),
                "MiB",
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    return time.monotonic() - start


@torch.inference_mode()
def generate(model, tok, examples):
    model.eval()
    raw = [""] * len(examples)
    groups = batches(examples, INFER_TOKENS)
    for step, ix in enumerate(groups, 1):
        width = max(len(examples[i].ids) for i in ix)
        padded = [
            [tok.pad_token_id] * (width - len(examples[i].ids)) + examples[i].ids
            for i in ix
        ]
        ids = torch.tensor(padded, device="cuda")
        tokens = model.generate(
            input_ids=ids,
            attention_mask=ids.ne(tok.pad_token_id),
            use_cache=True,
            do_sample=False,
            max_new_tokens=24,
            pad_token_id=tok.pad_token_id,
        )
        decoded = tok.batch_decode(
            tokens[:, width:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        for i, text in zip(ix, decoded, strict=True):
            raw[i] = text.strip()
        if step % 50 == 0:
            print("greedy decoding", step, len(groups), flush=True)
    return raw


def check_text(row, value):
    if value and any(not m["side"] and value in m["text"] for m in row["messages"]):
        return value
    return "NONE"


@torch.inference_mode()
def select(model, tok, examples):
    model.eval()
    weights = letter_weights(model, tok)
    results = [("NONE", -1e9)] * len(examples)
    for ix in batches(examples, INFER_TOKENS):
        values = logits(
            model, [examples[i] for i in ix], tok.pad_token_id, weights
        ).cpu()
        for i, scores in zip(ix, values):
            choices = examples[i].choices
            if len(choices) > 1:
                null = choices.index("NONE")
                margin = scores - scores[null]
                margin[null] = -torch.inf
                best = int(margin.argmax())
                results[i] = (choices[best], float(margin[best]))
    return results


def write_csv(name, rows, answers):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((r["chat_id"], v) for r, v in zip(rows, answers, strict=True))


def evaluate(mode, model, tok, splits, metadata):
    timings = {}
    if mode == "generate":
        for name, (rows, examples) in zip(("val", "test"), splits[2:], strict=True):
            start = time.monotonic()
            raw = generate(model, tok, examples)
            timings[name] = time.monotonic() - start
            answers = [
                check_text(row, value) for row, value in zip(rows, raw, strict=True)
            ]
            write_csv(f"generate_{name}_raw", rows, raw)
            write_csv(f"generate_{name}", rows, answers)
            metadata[f"{name}_rejected"] = sum(a != b for a, b in zip(raw, answers))
            if name == "val":
                metadata["validation"] = metrics(rows, answers)
                metadata["raw_validation"] = metrics(rows, raw)
            print(name, metadata, flush=True)
        metadata["inference_seconds"] = timings
        (OUT / "generate.json").write_text(json.dumps(metadata, indent=2))
    else:
        scored = []
        for name, (rows, examples) in zip(
            ("cal", "val", "test"), splits[1:], strict=True
        ):
            start = time.monotonic()
            values = select(model, tok, examples)
            timings[name] = time.monotonic() - start
            scored.append(values)
            with (OUT / f"select_{name}_scores.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["chat_id", "best_candidate", "margin"])
                writer.writerows(
                    (row["chat_id"], answer, margin)
                    for row, (answer, margin) in zip(rows, values, strict=True)
                )
            if name != "cal":
                answers = decide(values, 0.0)
                write_csv(f"direct_{name}", rows, answers)
                if name == "val":
                    metadata["direct_validation"] = metrics(rows, answers)
            print("predicted", name, timings[name], flush=True)
        metadata["inference_seconds"] = timings
        finish(
            "select",
            [rows for rows, _ in splits[1:]],
            scored,
            metadata["seconds"],
            {k: v for k, v in metadata.items() if k != "seconds"},
            out=OUT,
        )


def run(mode, resume):
    random.seed(42)
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    splits = prepare(mode, tok, False)
    model = model_for(mode, trained=resume)
    adapter = WEIGHTS / mode
    if resume:
        meta = json.loads((adapter / "run.json").read_text())
    else:
        seconds = fit(mode, model, tok, splits[0][1])
        meta = {
            "backbone": MODEL,
            "revision": REVISION,
            "mode": mode,
            "seconds": seconds,
            "train_chats": len(splits[0][1]),
            "peak_train_mib": torch.cuda.max_memory_allocated() // 2**20,
            "clipped": [sum(e.clipped for e in examples) for _, examples in splits],
        }
        model.save_pretrained(adapter)
        (adapter / "run.json").write_text(json.dumps(meta, indent=2))
    evaluate(mode, model, tok, splits, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "select"))
    parser.add_argument("--resume-evaluation", action="store_true")
    args = parser.parse_args()
    run(args.mode, args.resume_evaluation)
