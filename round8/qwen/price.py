"""One chat in, one exact buyer quote or NONE out. No dependency on previous models."""

import re

MODEL = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
LIMIT = 1280
INSTRUCTION = (
    "Скопируй дословно из реплики покупателя его максимальную цену покупки, бюджет "
    "или принятую сумму. У диапазона бери верхнюю границу. Сохрани валюту и единицы. "
    "Исключи переспрос цены продавца, скидку, доставку и доплату. "
    "Если покупатель не назвал подходящую сумму, ответь NONE. Только ответ."
)
# Avoid a GPU call on greetings and other chats without a plausible number.
NUMBER = re.compile(
    r"\d|\b(?:нул|один|одн|един|дв[аеу]|три|тро|тр[её]х|чет|пят|п[ие]сят|шес|сем|вос|дев|"
    r"деся|двад|сорок|сто\b|сот|сотк|полт|пол\s*(?:цены|мил|лям)|тыс|тыщ|ми+л|лям|"
    r"лимон|млн|пар[уы]\s+т|штук|косар|рубл)",
    re.IGNORECASE,
)
TAG = re.compile(r"<([A-Z_]+)(?:-#\d+)?>")
ESCAPE = re.compile(r"(?:\\u[0-9a-fA-F]{4})+")


def dialogue(messages):
    lines = []
    for msg in messages:
        text = TAG.sub(r"[\1]", msg["text"])
        text = ESCAPE.sub(" ", text).strip()
        if not text:
            continue
        buyer = not msg["side"]
        line = ("Покупатель: " if buyer else "Продавец: ") + text
        if not lines or line != lines[-1][0]:
            lines.append((line, buyer and bool(NUMBER.search(text))))
    return lines


def encode(row, tok):
    lines = dialogue(row["messages"])
    if not any(flag for _, flag in lines):
        return [], False

    def render(text):
        content = INSTRUCTION + "\n" + row["vertical"] + "\n" + text
        return tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                enable_thinking=False,
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        )

    prompt = render("\n".join(s for s, _ in lines))
    if len(prompt) <= LIMIT:
        return prompt, False
    # In long chats keep offers and adjacent turns before unrelated context.
    budget = LIMIT - len(render("")) - 16
    chosen = {}
    turns = [i for i, (_, flag) in enumerate(lines) if flag]
    for off in (0, -1, 1, -2, 2):
        for i in reversed(turns):
            j = i + off
            if j in chosen or not 0 <= j < len(lines):
                continue
            text = lines[j][0]
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) > budget - 2 and not chosen:
                half = (budget - 12) // 2
                text = tok.decode(ids[:half]) + " … " + tok.decode(ids[-half:])
                ids = tok.encode(text, add_special_tokens=False)
            if len(ids) + 2 <= budget:
                chosen[j] = text
                budget -= len(ids) + 2
    result = render("\n".join(chosen[i] for i in sorted(chosen)))
    return result, True


def exact(row, text):
    answer = text.strip()
    if not answer or answer == "NONE":
        return "NONE"
    for m in row["messages"]:
        if not m["side"] and answer in m["text"]:
            return answer
    return "NONE"
