"""Multi-digit integer arithmetic tasks: generator, prompt builder, answer extraction, reward."""
import random
import re

# System prompts. "base" is neutral (arm A has no compiler); "nudge" is demo.NUDGE from the
# upstream chipformer/q35/demo.py, verbatim (arm B: the result is filled in after `=`).
SYSTEM_PROMPTS = {
    "base": "Solve the arithmetic problem. Finish with the final answer as a single integer.",
    # arm-A control: same 'be exact' spirit as the NUDGE, but without any tool/compiler
    "exact": ("Exact arithmetic: compute the result exactly, digit by digit, and double-check it. "
              "Finish with the final answer as a single integer."),
    "nudge": ("Exact arithmetic: whenever you write a calculation like `a \\times b =`, `a + b =` "
              "or `a - b =` with whole numbers, its exact result is filled in right after the `=`. "
              "So never do long multiplication or addition by hand: write the whole calculation and "
              "let the result appear."),
}
SYMS = {"add": "+", "sub": "-", "mul": "\\times"}
TRAIN_LENGTHS = (2, 3, 4, 5, 6)
HELDOUT_LENGTHS = (7, 8, 9, 10, 11, 12)


def make_problem(rng: random.Random, op: str, digits: int) -> dict:
    lo, hi = (10 ** (digits - 1) if digits > 1 else 0), 10 ** digits - 1
    a, b = rng.randint(lo, hi), rng.randint(lo, hi)
    if op == "sub" and a < b:
        a, b = b, a
    ans = {"add": a + b, "sub": a - b, "mul": a * b}[op]
    return {"op": op, "digits": digits, "a": a, "b": b, "answer": ans,
            "question": f"Compute {a} {SYMS[op]} {b}."}


class ProblemSampler:
    """Infinite seeded stream of training problems; digit length uniform over `lengths`."""

    def __init__(self, seed=0, lengths=TRAIN_LENGTHS, ops=("add", "sub", "mul")):
        self.rng, self.lengths, self.ops = random.Random(seed), tuple(lengths), tuple(ops)

    def sample(self, n=1):
        return [make_problem(self.rng, self.rng.choice(self.ops), self.rng.choice(self.lengths))
                for _ in range(n)]


def make_eval_set(lengths, n_per_length=20, seed=1234, ops=("add", "sub", "mul")):
    """Deterministic: n_per_length problems per digit length (ops cycled evenly)."""
    out = []
    for d in lengths:
        rng = random.Random(seed * 1000 + d)
        for i in range(n_per_length):
            out.append(make_problem(rng, ops[i % len(ops)], d))
    return out


def build_prompt_ids(tok, problem, system="base") -> list:
    """Chat-template token ids (enable_thinking=False), without any BIOS prefix."""
    sys_txt = SYSTEM_PROMPTS.get(system, system)
    msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": problem["question"]}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                  tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


_INT = re.compile(r"(?<!\d)-?\d[\d,]*")


def extract_answer(text: str):
    """Last integer in the output (commas stripped; the filled-in tool_response counts, since
    models restate it). Returns int or None."""
    nums = _INT.findall(text)
    # a trailing ',' belongs to prose, e.g. "1,234,"
    for s in reversed(nums):
        s = s.rstrip(",").replace(",", "")
        if s and s != "-":
            try:
                return int(s)
            except ValueError:
                continue
    return None


def reward(problem, text: str, finished: bool = True, format_bonus: float = 0.0):
    """1.0 for exact match (+ format_bonus if the generation terminated by itself)."""
    pred = extract_answer(text)
    correct = pred is not None and pred == problem["answer"]
    r = 1.0 if correct else 0.0
    if format_bonus and finished and pred is not None:
        r += format_bonus
    return r, correct
