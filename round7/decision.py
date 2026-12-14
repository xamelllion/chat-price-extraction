"""Fixed decision policy for low-confidence and multi-amount buyer turns."""

import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

NONE = "NONE"
BAND = 2.0
NUMBER = r"\d+(?:(?:[.,]\d+)|(?:[ \xa0\u202f]\d{3}(?!\d)))*"
SCALE = r"тысяч(?:и|а|у)?|тыщ[аиу]?|тыс\.?|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|[тt][.]?\s*[рp]\.?|[кkтt]"
CURRENCY = r"руб(?:лей|ля|ль)?\.?|[рp]\.?|₽|€|\$"
PRICE = rf"{NUMBER}(?:[ \xa0\u202f]*(?:{SCALE})(?![а-яa-z]))?(?:[ \xa0\u202f]*(?:{CURRENCY})(?![а-яa-z]))?"
RANGE = re.compile(
    rf"(?<![\d.,])(?P<lo>{PRICE})(?:\s*[-–—]\s*|\s+до\s+)(?P<hi>{PRICE})(?!\d)",
    re.IGNORECASE,
)
PRICE_ONLY = re.compile(rf"({NUMBER})(.*)", re.IGNORECASE)
OFFER = re.compile(
    r"\b(?:заберу|отдадите|отдашь|предлагаю|предложить|дам|возьму|куплю|готов|бюджет|максимум|рассчитываю|потолок)\b",
    re.IGNORECASE,
)
FEE_LEFT = re.compile(
    r"(?:\b(?:за\s+)?доставк[ауи]|\bпересылк[ауи]|\bдоплат(?:а|ой|у|ы)|\bскидк[аиу]|\bскин(?:ете|уть|ешь|ь))\s*(?:(?:за|на|в|будет|стоит|примерно|ещё|еще)\s+|[:=+\-]\s*)*$",
    re.IGNORECASE,
)
FEE_RIGHT = re.compile(
    r"^\s*(?:за\s+доставку|за\s+пересылку|доплачу|доплат[ыау]|скидк[аиу]|скинете|сбросите)\b",
    re.IGNORECASE,
)
META = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")
FLAGS = {
    "delivery": re.compile(r"доставк|пересыл", re.IGNORECASE),
    "discount": re.compile(r"скидк|скин(?:ете|уть|ешь|ь)|сбросите", re.IGNORECASE),
    "exchange": re.compile(r"обмен|доплат|доплачу", re.IGNORECASE),
}


@dataclass(frozen=True)
class Span:
    text: str
    turn: int
    start: int
    end: int
    score: float


def unpack(row, values):
    spans = []
    for turn, a, b, score in values:
        msg = row["messages"][turn]
        assert not msg["side"] and 0 <= a < b <= len(msg["text"])
        text = msg["text"][a:b]
        if text.strip() and text != NONE:
            spans.append(Span(text, turn, a, b, score))
    return sorted(spans, key=lambda s: -s.score)


def confidence(spans, threshold):
    """Scores compete between distinct strings, including NONE as a separate outcome."""
    if not spans:
        return NONE, None, None, False
    best = spans[0]
    distance = best.score - threshold
    gap = next((best.score - x.score for x in spans if x.text != best.text), None)
    uncertain = abs(distance) <= BAND or (
        distance > 0 and gap is not None and gap <= BAND
    )
    return best.text if distance >= 0 else NONE, distance, gap, uncertain


def features(row):
    lines = [META.sub(" ", m["text"]) for m in row["messages"] if not m["side"]]
    flags = [k for k, pattern in FLAGS.items() if any(pattern.search(s) for s in lines)]
    if any(RANGE.search(t) for t in lines):
        flags.append("range")
    if len({v for t in lines for v in re.findall(NUMBER, t)}) > 1:
        flags.append("multiple")
    return flags


def parse(text):
    if not re.fullmatch(PRICE, text, re.IGNORECASE):
        return None
    digits, tail = PRICE_ONLY.fullmatch(text).groups()
    digits = "".join(digits.split())
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", digits):
        digits = digits.replace(".", "")
    if digits.count(",") + digits.count(".") > 1:
        return None
    scale = tail.lower().strip()
    factor = (
        10**6
        if scale.startswith(("м", "лям"))
        else 1000
        if scale.startswith(("т", "t", "к", "k"))
        else 1
    )
    return Decimal(digits.replace(",", ".")) * factor, factor


def is_fee(text, a, b):
    return bool(
        FEE_LEFT.search(text[max(0, a - 48) : a]) or FEE_RIGHT.search(text[b : b + 36])
    )


def adjust(row, spans, answer, flags):
    if answer == NONE or not flags:
        return answer, ""
    source = next((x for x in spans if x.text == answer), None)
    if source is None:
        return answer, ""
    text = row["messages"][source.turn]["text"]
    if "range" in flags:
        for m in RANGE.finditer(text):
            if (source.start, source.end) not in (m.span(), m.span("lo")):
                continue
            lo, hi = parse(m["lo"]), parse(m["hi"])
            if not lo or not hi or is_fee(text, *m.span()):
                continue
            lower = lo[0] * (hi[1] if lo[1] == 1 and lo[0] < 1000 else 1)
            if 0 < lower <= hi[0] <= lower * 5 and (
                OFFER.search(text) or re.search(r"[^\d.,\s]", m["hi"])
            ):
                return m["hi"], "upper_bound"
    # A separate, non-fee mention of the same price is still valid.
    if is_fee(text, source.start, source.end) and not any(
        s.text == answer and not is_fee(row["messages"][s.turn]["text"], s.start, s.end)
        for s in spans
    ):
        return NONE, "fee"
    if "multiple" in flags and (v := parse(answer)) and v[0] > 0:
        best = source
        amount = v[0]
        for s in spans:
            if s.score < source.score - BAND or s.turn == source.turn:
                continue
            other = row["messages"][s.turn]["text"]
            price = parse(s.text)
            if not price or not amount < price[0] <= v[0] * 2:
                continue
            if any(c in other + text for c in "$€") or is_fee(other, s.start, s.end):
                continue
            if OFFER.search(other) and OFFER.search(text):
                best, amount = s, price[0]
        if best.text != answer:
            return best.text, "higher_offer"
    return answer, ""


def vote(primary, others):
    """Break ties by retaining the primary prediction."""
    top, count = Counter([primary, *others]).most_common(1)[0]
    return top if count >= 3 else primary


def decide_row(row, spans, threshold, opinions):
    normalized, distance, gap, uncertain = confidence(spans, threshold)
    flags = features(row)
    always = vote(normalized, opinions)
    gated = always if uncertain else normalized
    specialist, alone = adjust(row, spans, normalized, flags)
    full, rule = adjust(row, spans, gated, flags)
    return {
        "normalized": normalized,
        "rules": specialist,
        "vote": always,
        "gated": gated,
        "full": full,
    }, {
        "distance": distance,
        "top_gap": gap,
        "uncertain": int(uncertain),
        "flags": "|".join(flags),
        "rule_only": alone,
        "applied": rule,
    }
