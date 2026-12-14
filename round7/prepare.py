"""Encode both arms locally. No raw text, chat IDs or evaluation labels in the GPU bundle."""

import argparse
import csv
import json
import sys
import tarfile
from pathlib import Path

from preprocess import clean, transform
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round1"))
from common import read_data
from qa import encode

SPLITS = ("train", "cal", "val", "test")


def make_windows(rows, tok, normalized, training):
    if normalized:
        edited, maps = zip(*(transform(row, training) for row in rows), strict=True)
    else:
        edited = rows
    windows = encode(edited, tok, training)
    result = []
    for doc, ids, _, loc, gold in windows:
        if normalized and not training:
            for j, (turn, a, b) in enumerate(loc):
                if turn >= 0:
                    old, offsets = maps[doc][turn]
                    loc[j] = (old, offsets[a][0], offsets[b - 1][1])
        if training:
            loc = loc[:, 0]
        result.append([doc, ids, loc.tolist(), gold])
    return result


def pack(work):
    tok = AutoTokenizer.from_pretrained(work / "tokenizer")
    train, cal, val, test = read_data()
    kept, excluded, reasons = clean(train, cal, val)
    report = {
        "original_train": len(train),
        "clean_train": len(kept),
        "excluded": reasons,
    }
    print(report, flush=True)
    with (work / "excluded.csv").open("w", newline="", encoding="utf-8") as s:
        writer = csv.writer(s)
        writer.writerow(["row", "chat_id", "reason"])
        for i, reason in sorted(excluded.items()):
            writer.writerow([i, train[i]["chat_id"], reason])
    (work / "input").mkdir(exist_ok=True)
    with tarfile.open(work / "input/windows.bin", "w:gz", compresslevel=2) as bundle:
        for mode in ("clean", "normalized"):
            report[mode] = {}
            for name, rows in zip(SPLITS, (kept, cal, val, test), strict=True):
                windows = make_windows(rows, tok, mode == "normalized", name == "train")
                report[mode][name] = {
                    "rows": len(rows),
                    "encoded": len({w[0] for w in windows}),
                    "windows": len(windows),
                }
                print(mode, name, report[mode][name], flush=True)
                path = work / f"{mode}_{name}.json"
                path.write_text(json.dumps([len(rows), windows], separators=(",", ":")))
                bundle.add(path, arcname=path.name)
                del windows
        for file in ("round1/common.py", "round1/qa.py"):
            bundle.add(file)
    (work / "preparation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    pack(parser.parse_args().work)
