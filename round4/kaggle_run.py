"""Kaggle script kernel. Attach only the private dataset created by transfer.py."""

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def main():
    cards = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    print(sys.version, cards, flush=True)
    assert cards
    os.environ.update(
        HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1", OMP_NUM_THREADS="1"
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==5.24.1",
            "tokenizers==0.23.3",
            "peft==0.22.0",
            "accelerate==1.16.0",
            "bitsandbytes==0.51.0",
            "catboost==1.2.10",
        ],
        check=True,
    )
    from huggingface_hub import snapshot_download

    snapshot_download(
        "Qwen/Qwen3-4B",
        revision="1cfa9a7208912126459214e8b04321603b3df60c",
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory() as work:
        source = next(Path("/kaggle/input").rglob("eval.bin"))
        with tarfile.open(source) as bundle:
            bundle.extractall(work, filter="data")
        tasks = (
            [["val", "check"], ["test", "cal"]]
            if len(cards) > 1
            else [["val", "test", "cal", "check"]]
        )
        jobs = [
            subprocess.Popen(
                [sys.executable, "-u", "round4/worker.py", *splits],
                cwd=work,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)},
            )
            for i, splits in enumerate(tasks)
        ]
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(f"GPU worker exit codes {codes}")


if __name__ == "__main__":
    main()
