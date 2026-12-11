"""Count exact candidate coverage at the input of the second-stage models."""

import json
from pathlib import Path

from proposals import read_cached
from common import VERTICALS

if __name__ == "__main__":
    rows, features = read_cached()[2]
    stats = {v: dict(T=0, qa_top1=0, qa_top5=0, union=0) for v in VERTICALS}
    for r, (items, _) in zip(rows, features, strict=True):
        target = r["target"]
        if target == "NONE":
            continue
        sub = stats[r["vertical"]]
        sub["T"] += 1
        all_text = [r["messages"][m]["text"][a:b] for (m, a, b), _, _, _ in items]
        qa = [s for s, (_, _, isqa, _) in zip(all_text, items) if isqa]
        sub["qa_top1"] += target in qa[:1]
        sub["qa_top5"] += target in qa
        sub["union"] += target in all_text
    Path("round2/results/coverage.json").write_text(json.dumps(stats, indent=2))
