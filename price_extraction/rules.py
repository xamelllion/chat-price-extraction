"""Money spans in buyer messages and the log-amount feature."""

import math
import re

NUMBER = re.compile(r"(?<!\d)\d+(?:(?:[.,]\d+)|(?:[ \xa0]\d{3}(?!\d)))*")
UNIT = re.compile(
    r"[ \xa0]*(?:тысяч[аиу]?|тыщ[аиу]?|тыс\.?|миллион(?:а|ов)?|млн\.?|мл|лям(?:а|ов)?|[тt][.]?\s*[рp]\.?|[кkтtм]|руб(?:лей|ля|ль)?\.?|[рp]\.?|₽|€|\$)",
    re.IGNORECASE,
)
MONEY = re.compile(r"[ \xa0]*(?:руб(?:лей|ля|ль)?\.?|[рp]\.?|₽|€|\$)", re.IGNORECASE)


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
