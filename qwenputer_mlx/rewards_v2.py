"""Shaped reward for RL v2 (CPU only). Input is the RAW decoded generation (tool markup kept, chip tokens
removed: exactly what heldout.run_eval stores as `raw`), whether generation terminated by itself, and the problem.

Why a new reward: v1 used the last integer of arm.reward_text(), which for the observed post-tool run-on
    <tool_response>14</tool_response><think></think>gcd(3262, 7182) =        (generation then hits the cap)
returns 7182 (an operand) and gives no gradient between "tool right, never stopped" and "wrong tool".

Components (tool arm; defaults in RewardCfg):
    + w_correct   final answer == truth AND generation finished AND answer is grounded in a tool result
                  (or capped at no_tool_cap when it was not: right answer without computing)
    + w_tool      0.5 * fraction of planned tool calls actually made (op + operands, commutative-aware)
                  + 0.5 * (some tool response equals the truth)
    + w_finish    clean termination, only paid together with a correct grounded answer (cannot be farmed)
    - w_len       post-tool text length above tail_free_chars (only when correct, so brevity is never preferred
                  over being right)
    - p_stall     not finished / answer is an unfinished echo 'f(a, b) =' / call without response / repeated lines
    - p_no_tool   wrong answer and no tool call although the problem needs one (>= require_tool_min_digits digits
                  or >= 2 steps)
    - p_extra     tool calls beyond plan length + 1 (call spamming)
Final-answer extraction differs from tasks.extract_answer in one case: a tail that ends in '=' (an unfinished
echoed expression) has NO final answer instead of returning an operand.
"""
import re
from collections import Counter
from dataclasses import dataclass, asdict, fields

from . import heldout as H
from . import tasks as T

_THINK = re.compile(r"</?think>")
_PARAM = re.compile(r"<parameter=(\w+)>\s*(-?\d{1,30})\s*</parameter>")  # <= 30 digits: int() of a 5000-digit
_CALL = re.compile(r"<function=([A-Za-z_0-9]+)>(.*?)(?:</function>|$)", re.S)  # string would raise (py3.11+ limit)


def parse_calls(raw):
    """Same contract as heldout.parse_tool_calls but never raises on absurdly long digit runs."""
    return [(m.group(1), {k: int(v) for k, v in _PARAM.findall(m.group(2))}) for m in _CALL.finditer(raw)]

_INT_STR = re.compile(r"-?\d+")


@dataclass
class RewardCfg:
    has_tools: bool = True
    w_correct: float = 1.0
    w_tool: float = 0.2
    w_finish: float = 0.1
    w_len: float = 0.2
    p_stall: float = 0.3
    p_no_tool: float = 0.5
    p_extra: float = 0.1
    max_extra: float = 0.3
    no_tool_cap: float = 0.3
    require_tool_min_digits: int = 3
    tail_free_chars: int = 120
    tail_max_chars: int = 600
    repeat_line_min: int = 3
    min_chip_tokens_per_call: int = 1     # only used when n_chip_tokens is given (fake-response guard)
    # no-tool arm (plain model): length is measured in generated tokens
    len_free_tokens: int = 200
    len_max_tokens: int = 700

    def validate(self):
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name != "has_tools" and v < 0:
                raise ValueError(f"reward.{f.name} must be >= 0")
        if self.tail_max_chars <= self.tail_free_chars or self.len_max_tokens <= self.len_free_tokens:
            raise ValueError("max must exceed free for length penalty window")
        return self

    def to_dict(self):
        return asdict(self)


@dataclass
class RewardResult:
    total: float
    correct: bool          # strict v2 correctness: final == truth, finished AND grounded in a tool result (pays w_correct)
    answer_correct: bool   # final == truth and finished, whether or not it was earned by a tool
    final: object          # extracted final answer (int | None)
    parts: dict
    flags: tuple

    def to_dict(self):
        return dict(total=self.total, correct=self.correct, answer_correct=self.answer_correct, final=self.final, parts=self.parts, flags=list(self.flags))


# --------------------------------------------------------------------------- parsing
def split_tail(raw):
    """(tail, calls, responses). tail = text after the last </tool_response> (or after the last </tool_call>
    if nothing came back, or the whole text when no tools were used), with <think> tags removed."""
    calls = parse_calls(raw)
    resps = H.parse_tool_responses(raw)
    k = raw.rfind("</tool_response>")
    if k >= 0:
        tail = raw[k + len("</tool_response>"):]
    else:
        j = raw.rfind("</tool_call>")
        tail = raw[j + len("</tool_call>"):] if j >= 0 else raw
    return _THINK.sub("", tail).strip(), calls, resps


def extract_final(tail, finished, resps):
    """Last integer of the tail; None for an unfinished echo (tail ends with '='). If the tail has no integer
    and generation finished, fall back to the last integer tool response (the model stopped after the tool)."""
    t = tail.rstrip()
    if t.endswith("="):
        return None
    v = T.extract_answer(t)
    if v is None and finished and resps and _INT_STR.fullmatch(resps[-1].strip()):
        return int(resps[-1])
    return v


def _call_matches(call, step):
    (name, params), (op, x, y) = call, step
    if name != op:
        return False
    a, b = params.get("a"), params.get("b")
    return (a == x and b == y) or (op in ("add", "mul", "gcd") and a == y and b == x)


def plan_fraction(calls, plan):
    """Fraction of plan steps matched by distinct calls (multiset matching, any order)."""
    if not plan:
        return 1.0
    used = [False] * len(calls)
    hit = 0
    for step in plan:
        for i, c in enumerate(calls):
            if not used[i] and _call_matches(c, step):
                used[i] = True
                hit += 1
                break
    return hit / len(plan)


def detect_stall(raw, tail, calls, resps, finished, repeat_line_min=3):
    reasons = []
    if not finished:
        reasons.append("cap")
    if tail.rstrip().endswith("="):
        reasons.append("trailing_eq")
    if len(calls) > len(resps):
        reasons.append("call_no_response")
    lines = [l.strip() for l in tail.splitlines() if len(l.strip()) > 3]
    if lines and max(Counter(lines).values()) >= repeat_line_min:
        reasons.append("repeat_line")
    return reasons


def analyze(problem, raw, finished=True, n_gen_tokens=None, n_chip_tokens=None, cfg=None):
    cfg = cfg or RewardCfg()
    tail, calls, resps = split_tail(raw)
    plan = [tuple(s) for s in problem.get("plan") or [(problem.get("op"), problem.get("a"), problem.get("b"))]]
    final = extract_final(tail, finished, resps) if cfg.has_tools else T.extract_answer(raw)
    truth = problem["answer"]
    fake = bool(cfg.has_tools and resps and n_chip_tokens is not None
                and n_chip_tokens < cfg.min_chip_tokens_per_call * len(resps))
    value_ok = (not fake) and any(r.strip() == str(truth) for r in resps)
    needs_tool = cfg.has_tools and (len(plan) >= 2 or problem.get("digits", 0) >= cfg.require_tool_min_digits)
    return dict(tail=tail, calls=calls, resps=resps, plan=plan, final=final, truth=truth,
                correct_raw=final is not None and final == truth, frac_plan=plan_fraction(calls, plan),
                value_ok=value_ok, no_tool=not calls, needs_tool=needs_tool, fake=fake,
                stall=detect_stall(raw, tail, calls, resps, finished, cfg.repeat_line_min) if cfg.has_tools
                else ([] if finished else ["cap"]))


def reward(problem, raw, finished=True, n_gen_tokens=None, n_chip_tokens=None, cfg=None) -> RewardResult:
    cfg = cfg or RewardCfg()
    A = analyze(problem, raw, finished, n_gen_tokens, n_chip_tokens, cfg)
    parts, flags = {}, list(A["stall"])
    answer_ok = A["correct_raw"] and finished
    grounded = (not cfg.has_tools) or (not A["needs_tool"]) or A["value_ok"]
    correct = answer_ok and grounded
    if A["fake"]:
        flags.append("fake_response")
    if correct:
        parts["correct"] = cfg.w_correct
        parts["finish"] = cfg.w_finish
    elif answer_ok:  # right answer, not earned by a tool result: capped (reward-hacking guard)
        parts["correct_ungrounded"] = min(cfg.no_tool_cap, cfg.w_correct)
        flags.append("ungrounded_correct")
    if cfg.has_tools:
        parts["tool"] = cfg.w_tool * (0.5 * A["frac_plan"] + 0.5 * (1.0 if A["value_ok"] else 0.0)) * (0 if A["fake"] else 1)
        extra = max(0, len(A["calls"]) - len(A["plan"]) - 1)
        if extra:
            parts["extra_calls"] = -min(cfg.max_extra, cfg.p_extra * extra)
            flags.append("extra_calls")
        if A["no_tool"] and A["needs_tool"] and not answer_ok:
            parts["no_tool"] = -cfg.p_no_tool
            flags.append("no_tool")
        if correct:
            L = len(A["tail"])
            parts["len"] = -cfg.w_len * min(1.0, max(0.0, (L - cfg.tail_free_chars) / (cfg.tail_max_chars - cfg.tail_free_chars)))
    elif correct and n_gen_tokens is not None:
        parts["len"] = -cfg.w_len * min(1.0, max(0.0, (n_gen_tokens - cfg.len_free_tokens) /
                                                  (cfg.len_max_tokens - cfg.len_free_tokens)))
    if A["stall"]:
        parts["stall"] = -cfg.p_stall
    return RewardResult(total=float(sum(parts.values())), correct=correct, answer_correct=answer_ok, final=A["final"], parts=parts,
                        flags=tuple(flags))


def classify(problem, raw, finished=True, n_chip_tokens=None, cfg=None):
    """One category per trace (evaluation / diagnostics). Order matters: first match wins."""
    A = analyze(problem, raw, finished, None, n_chip_tokens, cfg)
    if A["fake"]:
        return "fake_response"
    if A["correct_raw"] and finished:
        if cfg is None or cfg.has_tools:
            if A["needs_tool"] and not A["value_ok"]:
                return "ungrounded_correct"
        return "correct"
    if (cfg is None or cfg.has_tools):
        if A["no_tool"]:
            return "no_tool_call"
        if A["frac_plan"] == 0:
            return "wrong_tool_or_args"
        if len(A["calls"]) > len(A["resps"]) and not A["tail"].strip():
            return "stall_no_response"        # call emitted, nothing came back (circuit/budget)
        if "trailing_eq" in A["stall"] or "repeat_line" in A["stall"] or (not finished and A["value_ok"]):
            return "post_tool_loop"           # observed gcd regression
        if A["frac_plan"] < 1:
            return "partial_plan"
        if A["value_ok"]:
            return "answer_lost"
        return "wrong_final"
    return "unfinished" if not finished else "wrong_final"


# --------------------------------------------------------------------------- GRPO helper
def group_advantages(rewards, std_floor=0.1, min_range=0.05):
    """Per-group normalised advantages.  Differences from v1 (r - mean) / (std + 1e-4):
    (a) a group whose reward range is below `min_range` is treated as no-signal (all zeros) so shaping noise
        (e.g. +-0.01 length jitter) is not amplified to unit-variance advantages;
    (b) the std is floored at `std_floor`, bounding the advantage of near-ties."""
    n = len(rewards)
    if n == 0:
        return []
    lo, hi = min(rewards), max(rewards)
    if hi - lo < min_range:
        return [0.0] * n
    m = sum(rewards) / n
    sd = (sum((r - m) ** 2 for r in rewards) / n) ** 0.5
    d = max(sd, std_floor)
    return [(r - m) / d for r in rewards]
