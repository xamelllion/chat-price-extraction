"""Private Kaggle script. The dataset contains windows.bin and worker.py."""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def main():
    cards = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    print("devices", cards, flush=True)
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
        ],
        check=True,
    )
    from huggingface_hub import snapshot_download

    snapshot_download(
        "MTSAIR/RuModernBertBaseTripleMerge",
        revision="b34670b0e4d3db74bbb2e4f7607238b05669821e",
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"],
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory() as work:
        source = next(Path("/kaggle/input").rglob("windows.bin"))
        with tarfile.open(source) as bundle:
            bundle.extractall(work, filter="data")
        folder = Path(work) / "round7"
        folder.mkdir(exist_ok=True)
        shutil.copyfile(source.with_name("worker.py"), folder / "worker.py")
        jobs = []
        for i, mode in enumerate(("clean", "normalized")):
            job = subprocess.Popen(
                [sys.executable, "-u", "round7/worker.py", mode, "/kaggle/working"],
                cwd=work,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i % len(cards))},
            )
            jobs.append(job)
            if len(cards) == 1:
                job.wait()
        codes = [job.wait() for job in jobs]
        if any(codes):
            raise RuntimeError(f"Workers exited with {codes}")


if __name__ == "__main__":
    main()
