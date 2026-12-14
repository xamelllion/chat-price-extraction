"""Pack tokenized prompts for private GPU inference, map indices back locally."""

import argparse
import csv
import json
import tarfile
import tempfile
from pathlib import Path

from experiment import (
    OUT,
    WEIGHTS,
    AutoTokenizer,
    check_text,
    decide,
    finish,
    metrics,
    prompt,
    read_cached,
    write_csv,
)

SPLITS = ("cal", "val", "test")


def pack(work):
    tok = AutoTokenizer.from_pretrained(work / "tokenizer")
    data = read_cached()[1:]
    payload = {}
    local = {}
    for split, (rows, features) in zip(SPLITS, data, strict=True):
        examples = [
            prompt(row, tok, items)
            for row, (items, _) in zip(rows, features, strict=True)
        ]
        payload[split] = [
            [e.ids, len(e.choices), e.choices.index("NONE")] for e in examples
        ]
        local[split] = [
            [row["chat_id"], e.choices] for row, e in zip(rows, examples, strict=True)
        ]
        print(split, len(examples), sum(len(e.ids) for e in examples), flush=True)
    payload["check"] = [prompt(row, tok).ids for row in data[1][0][:100]]
    (work / "choices.json").write_text(json.dumps(local, ensure_ascii=False))
    dest = work / "kdata"
    dest.mkdir(exist_ok=True, parents=True)
    with (
        tempfile.TemporaryDirectory() as tmp,
        tarfile.open(dest / "eval.bin", "w:gz") as bundle,
    ):
        inputs = Path(tmp) / "inputs.json"
        inputs.write_text(json.dumps(payload, separators=(",", ":")))
        bundle.add(inputs, arcname=inputs.name)
        for file in (
            "round1/common.py",
            "round1/qa.py",
            "round1/rules.py",
            "round2/proposals.py",
            "round2/folds.py",
            "round3/selector.py",
            "round4/experiment.py",
            "round4/worker.py",
        ):
            bundle.add(file)
        for mode in ("select", "generate"):
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                bundle.add(WEIGHTS / mode / name)


def collect(work):
    local = json.loads((work / "choices.json").read_text())
    root = work / "kres"
    data = read_cached()[1:]
    meta = json.loads((WEIGHTS / "select/run.json").read_text())
    meta["inference_seconds"] = {}
    scored = []
    for split, (rows, _) in zip(SPLITS, data, strict=True):
        report = json.loads((root / f"{split}.json").read_text())
        meta["inference_seconds"][split] = report["seconds"]
        values = []
        for row, (chat_id, options), (index, margin) in zip(
            rows, local[split], report["values"], strict=True
        ):
            assert row["chat_id"] == chat_id
            price = "NONE" if index == "NONE" else options[int(index)]
            values.append((price, margin))
        scored.append(values)
        with (OUT / f"select_{split}_scores.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["chat_id", "best_candidate", "margin"])
            writer.writerows(
                (r["chat_id"], p, m) for r, (p, m) in zip(rows, values, strict=True)
            )
        if split != "cal":
            answers = decide(values, 0.0)
            write_csv(f"direct_{split}", rows, answers)
            if split == "val":
                meta["direct_validation"] = metrics(rows, answers)
    meta["inference_platform"] = "Kaggle"
    seconds = meta.pop("seconds")
    finish("select", [rows for rows, _ in data], scored, seconds, meta, out=OUT)
    if (root / "check.json").exists():
        check = json.loads((root / "check.json").read_text())
        with (OUT / "generate_val.csv").open(encoding="utf-8", newline="") as f:
            full = {r["chat_id"]: r["target_price"] for r in csv.DictReader(f)}
        print(
            "generator agreement",
            sum(
                check_text(r, v) == full[r["chat_id"]]
                for r, v in zip(data[1][0][:100], check, strict=True)
            ),
            len(check),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pack", "collect"))
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    (pack if args.action == "pack" else collect)(args.work)
