"""Role-preserving text normalization with reversible character boundaries."""

import json
import re
import unicodedata
from collections import Counter, defaultdict

TOKEN = re.compile(
    r"<([A-Z_]+)(?:-#\d+)?>|\\u[Dd][89AaBb][0-9a-fA-F]{2}\\u[Dd][CcDdEeFf][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|.",
    re.DOTALL,
)
MARKERS = {
    "IMAGE": "фото",
    "VOICE": "аудио",
    "ITEM": "объявление",
    "VIDEO": "видео",
    "URL": "ссылка",
    "PERSON_NAME": "имя",
    "PHONE": "телефон",
}


def normalize(text):
    """For each output character retain the half-open interval of its source."""
    chars, offsets = [], []
    for m in TOKEN.finditer(text):
        value = m[0]
        if m[1]:
            value = " [" + MARKERS.get(m[1], "данные") + "] "
        elif value.startswith("\\u"):
            value = json.loads('"' + value + '"')
        for c in unicodedata.normalize("NFKC", value):
            if unicodedata.category(c) in {"Cf", "Cs"} or c in "\ufe0f\u034f":
                continue
            if (
                c.isspace()
                or 0x1F000 <= ord(c) <= 0x1FAFF
                or 0x2600 <= ord(c) <= 0x27BF
            ):
                c = " "
                if not chars:
                    continue
                if chars[-1] == " ":
                    offsets[-1] = (offsets[-1][0], m.end())
                    continue
            chars.append(c)
            offsets.append(m.span())
    if chars and chars[-1] == " ":
        chars.pop()
        offsets.pop()
    return "".join(chars), offsets


def transform(row, training=False):
    messages, maps = [], []
    for i, msg in enumerate(row["messages"]):
        text, offsets = normalize(msg["text"])
        if not text:
            continue
        if (
            messages
            and messages[-1]["side"] == msg["side"]
            and messages[-1]["text"] == text
            and row["messages"][maps[-1][0]]["text"] == msg["text"]
        ):
            continue
        messages.append({"text": text, "side": msg["side"]})
        maps.append((i, offsets))
    out = {"vertical": row["vertical"], "messages": messages}
    if training:
        out["target"] = normalize(row["target"])[0]
    return out, maps


def signature(row):
    return tuple(
        (m["side"], m["text"].casefold()) for m in transform(row)[0]["messages"]
    )


def clean(train, cal, val):
    """Only change the training split. No test or validation labels are read."""
    held = {signature(r) for r in cal + val}
    groups = defaultdict(list)
    for i, r in enumerate(train):
        groups[signature(r)].append(i)
    excluded = {}
    for key, indices in groups.items():
        targets = {train[i]["target"] for i in indices}
        if key in held:
            excluded.update(dict.fromkeys(indices, "matches_holdout"))
        elif len(targets) > 1:
            excluded.update(dict.fromkeys(indices, "conflicting_targets"))
        else:
            excluded.update(dict.fromkeys(indices[1:], "duplicate"))
    kept = []
    for i, row in enumerate(train):
        target = row["target"]
        if (
            i not in excluded
            and target != "NONE"
            and not any(target in m["text"] for m in row["messages"] if not m["side"])
        ):
            excluded[i] = "missing_buyer_span"
        if i not in excluded:
            kept.append(row)
    return kept, excluded, dict(Counter(excluded.values()))
