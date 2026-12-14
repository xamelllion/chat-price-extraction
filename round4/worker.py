"""Private Kaggle inference on one GPU per process. Ground truth stays local."""

import json
import sys
import time
from pathlib import Path

from experiment import (
    MODEL,
    REVISION,
    AutoTokenizer,
    Example,
    generate,
    model_for,
    select,
)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    payload = json.loads(Path("inputs.json").read_text())
    model = model_for("select", trained=True)
    for name in sys.argv[1:]:
        start = time.monotonic()
        if name == "check":
            del model
            generator = model_for("generate", trained=True)
            prompts = [Example(ids, [], None, False) for ids in payload[name]]
            result = generate(generator, tok, prompts)
        else:
            prompts = []
            for ids, size, null in payload[name]:
                options = [str(i) if i != null else "NONE" for i in range(size)]
                prompts.append(Example(ids, options, None, False))
            values = select(model, tok, prompts)
            result = {"values": values, "seconds": time.monotonic() - start}
        elapsed = round(time.monotonic() - start)
        print("predicted", name, len(prompts), elapsed, flush=True)
        Path(f"/kaggle/working/{name}.json").write_text(
            json.dumps(result, allow_nan=False)
        )


if __name__ == "__main__":
    main()
