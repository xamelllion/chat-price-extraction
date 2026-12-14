"""Measure warm inference from raw test chats, sharing one QA pass in both modes."""

import argparse
import csv
import json
import os
import random
import re
import resource
import sys
import time
import warnings
from pathlib import Path
from time import perf_counter as clock

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from combine import choose, read_predictions
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))
import proposals
from inference_cpu import CpuRanker
from rerank import Ranker, passes, prepare

QA = Path("round1/checkpoints/base_merge/reader.pt")
RANK = Path("round2/checkpoints/reranker.pt")


class Reader(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = AutoModel.from_config(config, attn_implementation="sdpa")
        self.head = nn.Linear(config.hidden_size, 2)

    def forward(self, ids, types, attention):
        return self.head(
            self.encoder(input_ids=ids, attention_mask=attention).last_hidden_state
        ).float()


def cpu_inputs(items, pad):
    ids = nn.utils.rnn.pad_sequence(
        [torch.as_tensor(w[1]) for w in items], batch_first=True, padding_value=pad
    )
    return ids, None, ids.ne(pad), None


def qa_price(r, items, cut):
    if not items or not items[0][2] or items[0][1] < cut:
        return "NONE"
    (m, a, b) = items[0][0]
    return r["messages"][m]["text"][a:b]


def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def emit(**stats):
    print(json.dumps(stats), flush=True)


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("small", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--single", type=int, default=256)
    p.add_argument("--batch", type=int, default=3349)
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    gpu = not args.cpu
    device = "cuda" if gpu else "cpu"
    torch.set_num_threads(2 if gpu else 3)
    if not gpu:
        proposals.tensors = cpu_inputs
        warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
    with open("data/test.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ref = read_predictions("round6/answer.csv")
    assert set(ref) == {r["chat_id"] for r in rows}
    idx = random.Random(42).sample(range(len(rows)), len(rows))
    tick = clock()
    t1, t2 = [AutoTokenizer.from_pretrained(d) for d in (args.base, args.small)]
    reader = Reader(AutoConfig.from_pretrained(args.base))
    if gpu:

        class GpuRanker(CpuRanker):
            forward = Ranker.forward

        rank = GpuRanker(AutoConfig.from_pretrained(args.small))
    else:
        rank = CpuRanker(AutoConfig.from_pretrained(args.small))
    for model, path in ((reader, QA), (rank, RANK)):
        model.load_state_dict(
            torch.load(path, weights_only=True, map_location="cpu", mmap=True),
            assign=True,
        )
        model.to(device).eval()
    cut1, cut2 = [
        json.loads(Path(path).read_text())["threshold"]
        for path in ("round1/results/base_merge.json", "round2/results/rerank.json")
    ]
    words = re.compile(
        Path("round1/checkpoints/catboost/words.txt").read_text(), re.IGNORECASE
    )

    def sync():
        if gpu:
            torch.cuda.synchronize()

    sync()
    emit(
        device=torch.cuda.get_device_name() if gpu else device,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        load_s=clock() - tick,
        params=[sum(p.numel() for p in m.parameters()) for m in (reader, rank)],
        weights_MiB=(QA.stat().st_size + RANK.stat().st_size) / 2**20,
        loaded_RSS_MiB=rss(),
        gpu_model_MiB=torch.cuda.memory_allocated() / 2**20 if gpu else 0,
    )

    def predict(chunk, skip):
        start = clock()
        chats = [
            {"vertical": r["vertical"], "messages": json.loads(r["payload"])}
            for r in chunk
        ]
        feats = proposals.extract(reader, t1, chats, words)
        ans = [qa_price(row, x[0], cut1) for row, x in zip(chats, feats, strict=True)]
        keep = [i for i, a in enumerate(ans) if not skip or a != "NONE"]
        mid = clock()
        docs = prepare([chats[i] for i in keep], [feats[i] for i in keep], t2, False)
        ready = clock()
        scored = passes(rank, docs, t2.pad_token_id) if docs else []
        for i, (text, score) in zip(keep, scored, strict=True):
            ans[i] = choose(ans[i], text if score >= cut2 else "NONE")
        sync()
        end = clock()
        return (
            ans,
            len(keep),
            sum(len(d[0]) for d in docs),
            np.array([mid - start, ready - mid, end - ready, end - start]),
        )

    predict([rows[i] for i in idx[:8]], False)
    for mode, n in [("single", args.single), ("batch", args.batch)]:
        if not n:
            continue
        samples = (
            rows if mode == "batch" and n >= len(rows) else [rows[i] for i in idx[:n]]
        )
        previous = None
        for skip in [False, True]:
            for rep in range(1, args.repeats + 1 if mode == "batch" else 2):
                if gpu:
                    torch.cuda.reset_peak_memory_stats()
                step = 1 if mode == "single" else len(samples)
                times = []
                preds = []
                total = options = 0
                cpu = time.process_time()
                for i in range(0, len(samples), step):
                    ans, k, m, seconds = predict(samples[i : i + step], skip)
                    times.append(seconds)
                    preds.extend(ans)
                    total += k
                    options += m
                cpu = time.process_time() - cpu
                t = np.stack(times)
                sec = t[:, -1].sum()
                emit(
                    mode=mode,
                    skip_none=skip,
                    rep=rep,
                    n=len(samples),
                    reranked=total,
                    candidates=options,
                    elapsed_s=sec,
                    cpu_s=cpu,
                    chats_per_s=len(samples) / sec,
                    ms_per_chat=sec * 1000 / len(samples),
                    stage_ms=(t[:, :3].sum(0) * 1000 / len(samples)).tolist(),
                    p50_p95_p99_ms=(
                        np.quantile(t[:, -1], [0.5, 0.95, 0.99]) * 1000
                    ).tolist()
                    if mode == "single"
                    else None,
                    peak_RSS_MiB=rss(),
                    gpu_peak_MiB=torch.cuda.max_memory_allocated() / 2**20
                    if gpu
                    else 0,
                    gpu_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20
                    if gpu
                    else 0,
                    mismatch_saved=sum(
                        a != ref[r["chat_id"]]
                        for a, r in zip(preds, samples, strict=True)
                    ),
                    mismatch_full=sum(
                        a != b for a, b in zip(preds, previous, strict=True)
                    )
                    if previous is not None
                    else None,
                )
                if not skip:
                    previous = preds


if __name__ == "__main__":
    run()
