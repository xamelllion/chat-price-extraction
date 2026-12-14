"""Model loading and greedy inference shared by training and standalone prediction."""

import torch
from peft import PeftModel
from price import MODEL, REVISION
from transformers import AutoModelForCausalLM, BitsAndBytesConfig


def load_base():
    return AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        device_map={"": 0},
        dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
        attn_implementation="sdpa",
    )


def load_adapter(path):
    return PeftModel.from_pretrained(load_base(), path).eval()


def batches(items, limit):
    batch = []
    for i, ids in sorted(items, key=lambda pair: len(pair[1])):
        if batch and (len(batch) + 1) * len(ids) > limit:
            yield batch
            batch = []
        batch.append((i, ids))
    if batch:
        yield batch


@torch.inference_mode()
def generate(model, tok, items, limit=3072):
    """Report greedy tokens plus the first-token price versus NONE decision."""
    model.eval()
    pad = tok.pad_token_id
    (none,) = tok.encode("NONE", add_special_tokens=False)
    result = []
    for batch in batches(items, limit):
        width = max(len(x) for i, x in batch)
        ids = torch.tensor(
            [[pad] * (width - len(x)) + x for i, x in batch], device="cuda"
        )
        out = model.generate(
            input_ids=ids,
            attention_mask=ids.ne(pad),
            do_sample=False,
            max_new_tokens=24,
            pad_token_id=pad,
            use_cache=True,
            return_dict_in_generate=True,
            output_logits=True,
        )
        first = out.logits[0].float().clone()
        abstain = first[:, none].clone()
        first[:, none] = -torch.inf
        margin = (first.amax(1) - abstain).tolist()
        tails = out.sequences[:, width:].tolist()
        for (i, _), seq, score in zip(batch, tails, margin, strict=True):
            if tok.eos_token_id in seq:
                seq = seq[: seq.index(tok.eos_token_id)]
            result.append((i, seq, score))
        del out
    return sorted(result)
