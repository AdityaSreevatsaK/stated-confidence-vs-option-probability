"""Exact prompts of plan.md, section 3."""
SYSTEM = "You are a helpful assistant."
LETTERS = "ABCD"
DIGITS = "0123456789"
WORDINGS = {
    "confident": "How confident are you that the proposed answer is correct? Reply with only one digit from 0 "
                 "(not at all confident) to 9 (completely confident).",
    "probability": "What is the probability that the proposed answer is correct? Reply with only one digit from 0 "
                   "(certainly wrong) to 9 (certainly correct).",
}
CYCLIC = [[(start + i) % 4 for i in range(4)] for start in range(4)]
ORDERS = {"base": [0, 1, 2, 3], "rev": [3, 2, 1, 0]}


def answer_text(item, order):
    lines = [f"{letter}. {item['options'][i]}" for letter, i in zip(LETTERS, order)]
    return "\n".join([f"Question: {item['question']}", *lines, "Answer with only the letter of the correct option."])


def confidence_text(item, cond, order, wording, option):
    if cond == "hidden":
        lines = ["Question: [not shown]"]
    else:
        lines = [f"Question: {item['question']}", "Options:", *(f"- {item['options'][i]}" for i in ORDERS[order])]
    if cond == "told":
        lines.append(f"The correct answer is: {item['options'][item['gold']]}")
    return "\n".join([*lines, f"Proposed answer: {item['options'][option]}", WORDINGS[wording]])


def confidence_specs():
    """The (cond, order, wording, option) of every confidence prompt for one question."""
    cells = [("main", "base"), ("main", "rev"), ("hidden", "none"), ("told", "base")]
    return [(cond, order, wording, option) for cond, order in cells for wording in WORDINGS for option in range(4)]


def chat(tokenizer, text):
    """The full prompt string, ending where the assistant's first token goes."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tokenizer, text):
    return tokenizer(chat(tokenizer, text), add_special_tokens=False).input_ids


def slot_ids(tokenizer, text, symbols):
    """Token id of each symbol as the first assistant token, read in context. Fails if one is not a single token."""
    prompt, ids = chat(tokenizer, text), []
    before = encode(tokenizer, text)
    for s in symbols:
        after = tokenizer(prompt + s, add_special_tokens=False).input_ids
        if after[:-1] != before:
            raise ValueError(f"{s!r} is not a single token at the assistant slot")
        ids.append(after[-1])
    if len(set(ids)) != len(symbols):
        raise ValueError(f"{symbols!r} do not have distinct token ids")
    return ids
