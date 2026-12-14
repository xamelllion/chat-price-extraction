"""Combine two submission CSVs by chat_id without training or model dependencies."""

import argparse
import csv
from pathlib import Path

HEADER = ["chat_id", "target_price"]
SAVED = Path("results/predictions")


def choose(qa, rerank):
    """Keep the QA decision on whether a price exists."""
    return rerank if qa != "NONE" and rerank != "NONE" else qa


def read_predictions(path):
    results = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != HEADER:
            raise ValueError(f"{path}: expected columns {HEADER}")
        for row in rows:
            key, value = row["chat_id"], row["target_price"]
            if not key or not value or not value.strip() or None in row:
                raise ValueError(f"{path}: malformed row {rows.line_num}")
            if key in results:
                raise ValueError(f"{path}: duplicate chat_id {key}")
            results[key] = value
    return results


def combine(qa_file, rerank_file, output):
    qa = read_predictions(qa_file)
    rerank = read_predictions(rerank_file)
    if qa.keys() != rerank.keys():
        raise ValueError("The input files cover different chat IDs")
    merged = {key: choose(price, rerank[key]) for key, price in qa.items()}
    if Path(output).resolve() in (Path(qa_file).resolve(), Path(rerank_file).resolve()):
        raise ValueError("Use a separate output file")
    write_predictions(merged, output)
    print(
        output,
        len(qa),
        "rows,",
        sum(qa[k] != v for k, v in merged.items()),
        "prices replaced",
    )


def write_predictions(merged, output):
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(merged.items())


def saved():
    for split in ("val", "test"):
        combine(
            SAVED / f"qa_{split}.csv",
            SAVED / f"rerank_{split}.csv",
            Path("outputs") / f"{split}.csv",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="*",
        metavar="CSV",
        help="QA, reranker and output files. Omit for saved val/test.",
    )
    paths = parser.parse_args().files
    if not paths:
        saved()
    elif len(paths) == 3:
        combine(*paths)
    else:
        parser.error("Expected QA.csv RERANK.csv OUTPUT.csv")
