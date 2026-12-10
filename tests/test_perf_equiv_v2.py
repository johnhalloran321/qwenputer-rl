"""Equivalence of perf-optimised code with the old reference implementations (copied here)."""
import random

from qwenputer_mlx import rewards_v2 as RW


def _old_detect_stall(raw, tail, calls, resps, finished, repeat_line_min=3):
    reasons = []
    if not finished:
        reasons.append("cap")
    if tail.rstrip().endswith("="):
        reasons.append("trailing_eq")
    if len(calls) > len(resps):
        reasons.append("call_no_response")
    lines = [l.strip() for l in tail.splitlines() if len(l.strip()) > 3]
    if lines and max(lines.count(l) for l in set(lines)) >= repeat_line_min:
        reasons.append("repeat_line")
    return reasons


def _rand_text(rng):
    pool = ["abcd", "the answer is 14", "x = 5", "ab", "12345", "", "  pad  ", "=", "same line", "gcd(1, 2) ="]
    return "\n".join(rng.choice(pool) for _ in range(rng.randint(0, 25)))


def test_detect_stall_equiv():
    rng = random.Random(0)
    for _ in range(500):
        tail = _rand_text(rng)
        calls = [("a", {})] * rng.randint(0, 2)
        resps = ["1"] * rng.randint(0, 2)
        fin = rng.random() < 0.5
        m = rng.choice([1, 2, 3, 5])
        assert RW.detect_stall("", tail, calls, resps, fin, m) == _old_detect_stall("", tail, calls, resps, fin, m)


def test_detect_stall_long_is_fast():
    import time
    tail = "".join(f"{i}\n" for i in range(9000))
    t = time.perf_counter()
    RW.detect_stall("", tail, [], [], True)
    assert time.perf_counter() - t < 0.1
