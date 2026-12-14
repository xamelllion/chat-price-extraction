"""Recover unthresholded ranking scores. No labels, optimization or training."""

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def main():
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==5.24.1",
            "tokenizers==0.23.3",
            "catboost==1.2.10",
        ],
        check=True,
    )
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(next(Path("/kaggle/input").rglob("frozen.bin"))) as archive:
            archive.extractall(tmp, filter="data")
        root = Path(tmp)
        sys.path.insert(0, str(root / "round2"))
        from rerank import MODELS, Ranker, passes, tokenizer_for

        tok = tokenizer_for(MODELS["small"])
        model = Ranker()
        model.load_state_dict(
            torch.load(
                root / "round2/checkpoints/reranker.pt",
                weights_only=True,
                map_location="cpu",
            )
        )
        model.cuda().eval()
        for name in ("cal", "val"):
            groups = json.loads((root / f"{name}.json").read_text())
            docs = [
                (
                    [
                        (torch.tensor(ids), feat, str(k), 0.0)
                        for k, (ids, feat) in enumerate(group)
                    ],
                    None,
                )
                for group in groups
            ]
            scores = passes(model, docs, tok.pad_token_id)
            Path(f"/kaggle/working/{name}.json").write_text(
                json.dumps(scores, allow_nan=False)
            )
            print(name, len(scores), flush=True)


if __name__ == "__main__":
    main()
