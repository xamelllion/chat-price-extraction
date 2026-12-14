"""Tokenize the whole dialogue. Every allowed token points to the original buyer text."""

import re

MODELS = {
    "deepvk": (
        "deepvk/RuModernBERT-base",
        "8aee6f818db9070b635a549580dc64dcfa03e39a",
        768,
    ),
    "base": (
        "MTSAIR/RuModernBertBaseTripleMerge",
        "b34670b0e4d3db74bbb2e4f7607238b05669821e",
        768,
    ),
    "bge": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 768),
    "rurob": (
        "ai-forever/ruRoberta-large",
        "5192d064ca6ac67c14c40e017ce41612e010f05f",
        512,
    ),
}
SPAN = 16
# Hints describe ordering only. They are never a source of answers.
AMOUNT = re.compile(
    r"(?<![\d.,])(\d{1,9}(?:[ \xa0]\d{3})*(?:[.,]\d+)?)(?:[ \xa0]?(млн|миллион\w*|лям\w*|тыс\w*|тыщ\w*|[тtкk])\b)?(?!\d)",
    re.IGNORECASE,
)
MASK = re.compile(r"<[A-Z_]+-#\d+>|(?:\\u[0-9a-fA-F]{4})+")


def hint(messages):
    amounts = {}
    for m in messages:
        if m["side"]:
            continue
        for match in AMOUNT.finditer(MASK.sub(" ", m["text"])):
            digits, unit = match.groups()
            unit = (unit or "").lower()
            digits = "".join(digits.split())
            if re.fullmatch(r"\d{1,3}\.\d{3}", digits):
                digits = digits.replace(".", "")
            n = float(digits.replace(",", "."))
            if unit:
                n *= 1e6 if unit.startswith(("м", "лям")) else 1e3
            if 0 < n < 1e10:
                amounts[match[0]] = n
    if 2 <= len(amounts) <= 10:
        return (
            "Числа покупателя по возрастанию: "
            + ", ".join(sorted(amounts, key=amounts.get))
            + "\n"
        )
    return ""


def encode(row, tok, max_length, *, training=False, use_hint=True):
    messages = row["messages"]
    text = row["vertical"] + "\n"
    if use_hint:
        text += hint(messages)
    bounds = []
    gold = []
    for i, m in enumerate(messages):
        text += "Продавец: " if m["side"] else "Покупатель: "
        begin = len(text)
        s = m["text"]
        text += s + "\n"
        if m["side"]:
            continue
        bounds.append((i, begin, begin + len(s)))
        if training and row["target"] != "NONE":
            target = row["target"]
            for hit in re.finditer(re.escape(target), s):
                a, b = hit.span()
                if (a and s[a - 1].isdigit() and target[0].isdigit()) or (
                    b < len(s) and s[b].isdigit() and target[-1].isdigit()
                ):
                    continue
                gold.append((begin + a, begin + b))
    tokens = tok(
        text,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=max_length,
        stride=128,
    )
    windows = []
    for ids, offsets in zip(tokens["input_ids"], tokens["offset_mapping"], strict=True):
        loc = [(-1, 0, 0)] * len(ids)
        starts, ends = {}, {}
        pos = 0
        for j, (a, b) in enumerate(offsets):
            if a == b:
                continue
            while a < b and text[a].isspace():
                a += 1
            while a < b and text[b - 1].isspace():
                b -= 1
            if a == b:
                continue
            while pos < len(bounds) and a >= bounds[pos][2]:
                pos += 1
            if pos < len(bounds):
                i, base, end = bounds[pos]
                if base <= a < b <= end:
                    loc[j] = (i, a - base, b - base)
                    starts.setdefault(a, j)
                    ends[b] = j
        pairs = [
            (starts[a], ends[b])
            for a, b in gold
            if a in starts and b in ends and 0 <= ends[b] - starts[a] < SPAN
        ]
        windows.append((ids, loc, pairs))
    if training and row["target"] != "NONE" and not any(g for _, _, g in windows):
        return []
    return windows


def decode(rows, coords, scores):
    """Select the strongest window for each chat and retain exact distinct quotes."""
    docs = [{} for _ in rows]
    for (doc, loc), opts in zip(coords, scores, strict=True):
        for a, b, margin in opts:
            i, left, _ = loc[a]
            j, _, right = loc[b]
            assert i == j and i >= 0
            msg = rows[doc]["messages"][i]
            assert not msg["side"]
            s = msg["text"][left:right]
            if s and s.strip() == s and s != "NONE":
                docs[doc][s] = max(margin, docs[doc].get(s, -1e9))
    return [sorted(d.items(), key=lambda x: -x[1]) for d in docs]
