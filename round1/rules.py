"""Generate buyer price spans and rank them against an explicit NONE candidate."""

import math
import re
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool
from common import finish, read_data

NUMBER = re.compile(r"(?<!\d)\d+(?:(?:[.,]\d+)|(?:[ \xa0]\d{3}(?!\d)))*")
UNIT = re.compile(
    r"[ \xa0]*(?:тысяч[аиу]?|тыщ[аиу]?|тыс\.?|миллион(?:а|ов)?|млн\.?|мл|лям(?:а|ов)?|[тt][.]?\s*[рp]\.?|[кkтtм]|руб(?:лей|ля|ль)?\.?|[рp]\.?|₽|€|\$)",
    re.IGNORECASE,
)
MONEY = re.compile(r"[ \xa0]*(?:руб(?:лей|ля|ль)?\.?|[рp]\.?|₽|€|\$)", re.IGNORECASE)
CUES = [
    r"заб[еи]р|возьм|купл|готов|беру",
    r"отда|уступ|продад|соглас",
    r"бюджет|максим|предел|рассчитыва",
    r"скид|скин|дешев|сброс",
    r"достав|пересыл|такси",
    r"обмен|доплат",
    r"дорог|не\s+готов|не\s+подход",
    r"размер|пробег|год|метр|килогр|час|дней|соток",
    r"за\s*$|до\s*$|по\s*$",
    r"цена|стоим|торг|предлож",
    r"тыс|миллион|млн|₽|руб",
]
CUES = [re.compile(x, re.IGNORECASE) for x in CUES]


def candidates(text, words):
    spans = set()
    for match in NUMBER.finditer(text):
        a, b = match.span()
        spans.add((a, b))
        unit = UNIT.match(text, b)
        if unit:
            e = unit.end()
            if e == len(text) or not text[e].isalpha():
                spans.add((a, e))
                if text[e - 1] == ".":
                    spans.add((a, e - 1))
                currency = MONEY.match(text, e)
                if currency:
                    spans.add((a, currency.end()))
    spans.update(m.span() for m in words.finditer(text))
    return sorted(spans)


def amount(s):
    m = NUMBER.search(s)
    if not m:
        return 0.0
    num = m.group().replace(" ", "").replace("\xa0", "").replace(",", ".")
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num):
        num = num.replace(".", "")
    try:
        v = float(num)
    except ValueError:
        return 0.0
    suffix = s[m.end() :].lower().strip()
    if suffix.startswith(("м", "лям")):
        v *= 1e6
    elif suffix.startswith(("т", "к", "k", "t")):
        v *= 1e3
    return math.log1p(min(v, 1e15))


def dataset(rows, words, train=False):
    features, labels, groups, texts, sizes = [], [], [], [], []
    for idx, row in enumerate(rows):
        msgs = row["messages"]
        group = []
        for i, msg in enumerate(msgs):
            if msg["side"]:
                continue
            t = msg["text"]
            for a, b in candidates(t, words):
                s = t[a:b]
                before, after = t[:a], t[b:]
                prev = msgs[i - 1]["text"] if i else ""
                around = [before[-45:], after[:45], prev[-100:]]
                f = [
                    0,
                    i,
                    len(msgs) - i,
                    len(t),
                    a,
                    len(t) - b,
                    len(s),
                    amount(s),
                    int(s[-1].isdigit()),
                    int(s.endswith(".")),
                    int(bool(re.search(r"[а-яa-z₽]", s, re.IGNORECASE))),
                    int("?" in t),
                    int(s.isdigit()),
                    int(bool(re.search(r"[.,]", s))),
                ]
                for part in around:
                    f.extend(int(bool(c.search(part))) for c in CUES)
                group.append((s, f))
        max_amount = max((f[7] for _, f in group), default=0)
        base = [
            int(row["vertical"] == v)
            for v in ("Goods", "Realty", "Transport", "Services")
        ]
        size = len(group)
        group.append(("NONE", [1] + [0] * (13 + len(CUES) * 3)))
        if train and (size == 0 or all(s != row["target"] for s, _ in group)):
            continue
        sizes.append(len(group))
        for s, f in group:
            features.append(base + [size, max_amount, max_amount - f[7]] + f)
            labels.append(int(s == row.get("target")))
            texts.append(s)
            groups.append(idx)
    return (
        Pool(np.asarray(features, np.float32), label=labels, group_id=groups),
        texts,
        sizes,
    )


def predict(model, rows, words):
    pool, text, sizes = dataset(rows, words)
    values = model.predict(pool)
    out = []
    start = 0
    for n in sizes:
        if n == 1:
            out.append(("NONE", -1e9))
        else:
            best = start + np.argmax(values[start : start + n - 1])
            out.append((text[best], float(values[best] - values[start + n - 1])))
        start += n
    return out


def run():
    train, cal, val, test = read_data()
    vocabulary = {
        r["target"].lower()
        for r in train
        if r["target"] != "NONE" and not re.search(r"\d", r["target"])
    }
    words = re.compile(
        r"(?<!\w)(?:"
        + "|".join(map(re.escape, sorted(vocabulary, key=lambda x: (-len(x), x))))
        + r")(?!\w)",
        re.IGNORECASE,
    )
    pool, _, _ = dataset(train, words, True)
    model = CatBoostRanker(
        iterations=700,
        depth=7,
        learning_rate=0.07,
        loss_function="YetiRankPairwise",
        random_seed=42,
        thread_count=2,
        verbose=100,
        allow_writing_files=False,
    )
    start = time.monotonic()
    model.fit(pool)
    seconds = time.monotonic() - start
    path = Path("round1/checkpoints/catboost")
    path.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path / "model.cbm"))
    (path / "words.txt").write_text(words.pattern)
    splits = (cal, val, test)
    finish(
        "catboost",
        splits,
        [predict(model, r, words) for r in splits],
        seconds,
        {"train_chats": len(train), "calibration_chats": len(cal)},
    )


if __name__ == "__main__":
    run()
