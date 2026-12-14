"""Profile duplicates and label issues without changing val or test."""

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from preprocess import transform

OUT = Path("round7/results")


def main():
    report = {}
    labeled = set()
    raw = set()
    with (OUT / "label_audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "split",
                "row",
                "chat_id",
                "conflict",
                "missing_in_buyer",
                "found_in_seller",
            ]
        )
        for split in ("train", "val", "test"):
            with Path(f"data/{split}.csv").open(encoding="utf-8", newline="") as data:
                rows = list(csv.DictReader(data))
            labels = defaultdict(set)
            for row in rows:
                if "target" in row:
                    labels[row["payload"]].add(row["target"])
            keys = Counter()
            counts = Counter()
            for i, r in enumerate(rows):
                messages = json.loads(r["payload"])
                r["messages"] = messages
                edited, _ = transform(r)
                turns = edited["messages"]
                key = tuple((m["side"], m["text"].casefold()) for m in turns)
                keys[key] += 1
                counts["no_buyer"] += int(not any(not m["side"] for m in messages))
                counts["changed_dialogues"] += int(messages != turns)
                counts["omitted_turns"] += len(messages) - len(turns)
                counts["escaped_unicode"] += int(
                    any(re.search(r"\\u[0-9a-fA-F]{4}", m["text"]) for m in messages)
                )
                counts["changed_spaces"] += int(
                    any(re.search(r"[^\S ]|  ", m["text"]) for m in messages)
                )
                counts["exact_overlap_with_prior_splits"] += int(r["payload"] in raw)
                counts["normalized_overlap_with_prior_splits"] += int(key in labeled)
                if split == "test":
                    continue
                target = r["target"]
                conflict = int(len(labels[r["payload"]]) > 1)
                missing = int(
                    target != "NONE"
                    and not any(not m["side"] and target in m["text"] for m in messages)
                )
                counts["missing_buyer_span"] += missing
                if conflict or missing:
                    seller = any(m["side"] and target in m["text"] for m in messages)
                    writer.writerow(
                        [split, i, r["chat_id"], conflict, missing, int(seller)]
                    )
            raw.update(r["payload"] for r in rows)
            labeled.update(keys)
            report[split] = {
                "rows": len(rows),
                "unique_ids": len({r["chat_id"] for r in rows}),
                "unique_payloads": len({r["payload"] for r in rows}),
                "unique_normalized": len(keys),
                **counts,
            }
            if split != "test":
                report[split]["conflicting_payloads"] = sum(
                    len(g) > 1 for g in labels.values()
                )
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
