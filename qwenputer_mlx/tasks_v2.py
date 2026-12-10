"""RL v2 task generators: single ops, 2-op chains, 3-op chains, parallel trees, word problems, derived ops.

Pure python / CPU only (no mlx). Every problem is a dict that is a superset of the v1 problem dict
(`op`, `digits`, `a`, `b`, `answer`, `question`), so eval.evaluate / tasks.reward keep working, plus:

    family   generator family ("replay", "chain2", "emerge_pairs", ...)
    key      what the family is indexed by ("add", "add>mul", "gcd>mod>add", ...)
    comp     composition id: style:shape:ops, e.g. "sym:L:add>mul", "single:gcd", "word:L:mul>sub"
    phrasing phrasing id inside the composition ("std", "t0", "h1", "sym", "verb", "story")
    unit     comp + "|" + phrasing. THE split unit: a unit that is sampled in training never appears in an
             eval-only family and vice versa (tests/test_tasks_v2.py enforces this on 10^4 samples).
    plan     [[op, x, y], ...] the tool calls a correct solution makes (concrete operands), used by rewards_v2
    n_steps  len(plan)

Split design (see plans/rl_v2.md):
  * train: replay (add/sub/mul, v1 exact), single_new (div/mod/gcd, train phrasings), gcd_guard ("Compute gcd(a, b)."),
    chain2 (symbolic left-nested "(a op1 b) op2 c", ONLY op pairs in TRAIN_PAIRS).
  * held out (never sampled in training): unseen op pairs, verbal / right-nested / word-problem renderings of
    train pairs, 3-op chains built from seen bigrams, parallel trees, derived ops (lcm, square-then-op), and
    alternative phrasings of every single op.
"""
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from . import heldout as H
from . import tasks as T

OPS = ("add", "sub", "mul", "div", "mod", "gcd")
COMMUTATIVE = frozenset({"add", "mul", "gcd"})
MAX_INTERMEDIATE = 10 ** 10
MAX_ANSWER = 10 ** 13
SYM = {"add": "+", "sub": "-", "mul": "\\times", "div": "/", "mod": "mod"}

# Ordered op pairs (first op, second op) of a 2-step chain. 12 of 36 are held out by (i+j) % 3 == 0 on the
# index in OPS. Every op appears as first op and as second op in >= 3 training pairs (tested), so held-out
# compositions use primitives and positions that were each seen in training; only the combination is new.
HELDOUT_PAIRS = tuple((x, y) for i, x in enumerate(OPS) for j, y in enumerate(OPS) if (i + j) % 3 == 0)
TRAIN_PAIRS = tuple((x, y) for x in OPS for y in OPS if (x, y) not in HELDOUT_PAIRS)

TRAIN_PHRASES = {
    "div": ["Compute {a} divided by {b}.", "Divide {a} by {b}."],
    "mod": ["What is {a} mod {b}?", "What is the remainder when {a} is divided by {b}?"],
    "gcd": ["Compute gcd({a}, {b}).", "What is the greatest common divisor of {a} and {b}?"],
}
HELD_PHRASES = {
    "add": ["What is {a} + {b}?", "Add {a} and {b}."],
    "sub": ["What is {a} - {b}?", "Subtract {b} from {a}."],
    "mul": ["What is {a} \\times {b}?", "Multiply {a} by {b}."],
    "div": ["What is {a} / {b}?", "How many times does {b} go into {a}?"],
    "mod": ["Compute {a} modulo {b}.", "Find {a} % {b}."],
    "gcd": ["Find the GCD of {a} and {b}.", "What is the highest common factor of {a} and {b}?"],
}
VERB1 = {"add": "add {a} and {b}", "sub": "subtract {b} from {a}", "mul": "multiply {a} by {b}",
         "div": "divide {a} by {b}", "mod": "take {a} modulo {b}",
         "gcd": "find the greatest common divisor of {a} and {b}"}
VERB2 = {"add": "add {c} to the result", "sub": "subtract {c} from the result",
         "mul": "multiply the result by {c}", "div": "divide the result by {c}",
         "mod": "take the result modulo {c}", "gcd": "find the greatest common divisor of the result and {c}"}
# (op1, op2) -> story. {a},{b} feed step 1, {c} step 2. Mixed: some pairs are train pairs, some held-out pairs.
WORD = {
    ("add", "sub"): "A store has {a} apples and receives {b} more. Then it sells {c} apples. How many apples are left?",
    ("mul", "add"): "{b} boxes each hold {a} pencils. Then {c} more pencils are added. How many pencils are there in total?",
    ("mul", "sub"): "{b} trucks each carry {a} crates. Then {c} crates are damaged and thrown away. How many crates remain?",
    ("add", "mul"): "A class has {a} boys and {b} girls. Each student gets {c} stickers. How many stickers are needed?",
    ("sub", "mul"): "A tank holds {a} liters and {b} liters are used. {c} identical tanks are in this state. "
                    "How many liters remain in all the tanks together?",
    ("mul", "div"): "{b} workers each assemble {a} parts, and the parts are packed into boxes of {c}. "
                    "How many boxes are filled?",
    ("div", "add"): "{a} candies are shared equally among {b} children, and each child then receives {c} more. "
                    "How many candies does each child have?",
    ("mul", "mod"): "{b} bags each hold {a} marbles. The marbles are put into jars of {c}. "
                    "How many marbles are left over after filling as many jars as possible?",
}


# --------------------------------------------------------------------------- arithmetic
def apply_op(op, x, y):
    if op == "add": return x + y
    if op == "sub": return x - y
    if op == "mul": return x * y
    if op == "div": return x // y
    if op == "mod": return x % y
    if op == "gcd": return math.gcd(x, y)
    raise ValueError(op)


def valid_op(op, x, y):
    if op in ("add", "mul"): return x >= 0 and y >= 0
    if op == "sub": return x >= y >= 0
    if op == "div": return y >= 2 and x % y == 0
    if op == "mod": return y >= 2 and x > y
    if op == "gcd": return x >= 1 and y >= 1
    raise ValueError(op)


@lru_cache(maxsize=4096)
def _divisors(n):
    f, p, m = {}, 2, n
    while p * p <= m:
        while m % p == 0:
            f[p] = f.get(p, 0) + 1
            m //= p
        p += 1 if p == 2 else 2
    if m > 1:
        f[m] = f.get(m, 0) + 1
    ds = [1]
    for pr, e in f.items():
        ds = [d * pr ** k for d in ds for k in range(e + 1)]
    return tuple(sorted(ds))


def _rd(rng, d):
    return rng.randint(10 ** (d - 1) if d > 1 else 0, 10 ** d - 1)


def _first(rng, op, d):
    if op in ("add", "sub", "mul"):
        p = T.make_problem(rng, op, d)
    else:
        p = H.make_heldout_problem(rng, op, d)
    return p["a"], p["b"]


def _partner(rng, op, r, side, d):
    """Second operand c such that op(r, c) (side 'left') or op(c, r) (side 'right') is valid, or None."""
    lo, hi = (10 ** (d - 1) if d > 1 else 0), 10 ** d - 1
    if op in ("add", "mul"):
        return rng.randint(lo, hi)
    if op == "sub":
        if side == "left":
            if r < 2:
                return None
            c_hi = min(hi, r - 1)
            return rng.randint(lo if c_hi >= lo else 1, c_hi)
        return r + rng.randint(1, hi)
    if op == "div":
        if side == "left":
            ds = [x for x in _divisors(r) if 2 <= x < r]
            return rng.choice(ds) if ds else None
        return r * rng.randint(2, max(2, hi)) if r >= 2 else None
    if op == "mod":
        if side == "left":
            return rng.randint(2, min(r - 1, max(2, hi))) if r >= 3 else None
        return rng.randint(max(lo, r + 1), max(lo, r + 1) + hi) if r >= 2 else None
    if op == "gcd":
        ds = [x for x in _divisors(r) if x >= 2]
        if not ds:
            return None
        g = rng.choice(ds)
        c = g * rng.randint(max(1, lo // g), max(1, hi // g))
        return c if c != r else None
    raise ValueError(op)


# --------------------------------------------------------------------------- rendering
def render_expr(node, top=True):
    """node = int | (op, left, right). Infix with parens for nested infix, function form for gcd."""
    if isinstance(node, int):
        return str(node)
    op, l, r = node
    if op == "gcd":
        return f"gcd({render_expr(l)}, {render_expr(r)})"

    def child(c):
        s = render_expr(c, top=False)
        return f"({s})" if (not isinstance(c, int) and c[0] != "gcd") else s
    return f"{child(l)} {SYM[op]} {child(r)}"


def _finish(p, family, key, comp, phrasing, plan, answer, question, digits):
    p.update(family=family, key=key, comp=comp, phrasing=phrasing, unit=f"{comp}|{phrasing}",
             plan=[list(s) for s in plan], n_steps=len(plan), answer=answer, question=question, digits=digits)
    return p


def _ok_answer(ans, leaves):
    return 1 <= ans <= MAX_ANSWER and ans not in leaves


# --------------------------------------------------------------------------- generators
def make_single(rng, op, d, held_phrasing=False, phrasing_idx=None, family="single"):
    """One op. Train: add/sub/mul exactly as v1 (tasks.make_problem), div/mod/gcd with TRAIN_PHRASES.
    held_phrasing=True uses HELD_PHRASES (eval only)."""
    if op in ("add", "sub", "mul"):
        p = T.make_problem(rng, op, d)
    else:
        p = H.make_heldout_problem(rng, op, d)
    if held_phrasing:
        tpls, tag = HELD_PHRASES[op], "h"
    elif op in TRAIN_PHRASES:
        tpls, tag = TRAIN_PHRASES[op], "t"
    else:
        tpls, tag = None, None
    if tpls is None:
        q, ph = p["question"], "std"
    else:
        i = rng.randrange(len(tpls)) if phrasing_idx is None else phrasing_idx
        q, ph = tpls[i].format(a=p["a"], b=p["b"]), f"{tag}{i}"
    out = dict(p)
    return _finish(out, family, op, f"single:{op}", ph, [(op, p["a"], p["b"])], p["answer"], q, d)


def make_chain2(rng, op1, op2, d, side="left", style="sym", family="chain2"):
    """op2(op1(a, b), c)  (side 'left')  or  op2(c, op1(a, b))  (side 'right'). style 'sym' | 'verb' | 'word'."""
    for _ in range(300):
        a, b = _first(rng, op1, d)
        r = apply_op(op1, a, b)
        if not (2 <= r <= MAX_INTERMEDIATE):
            continue
        c = _partner(rng, op2, r, side, d)
        if c is None:
            continue
        x, y = (r, c) if side == "left" else (c, r)
        if not valid_op(op2, x, y):
            continue
        ans = apply_op(op2, x, y)
        if not _ok_answer(ans, (a, b, c, r)):
            continue
        break
    else:
        raise RuntimeError(f"could not build chain {op1}>{op2} d={d} side={side}")
    inner = (op1, a, b)
    if style == "sym":
        node = (op2, inner, c) if side == "left" else (op2, c, inner)
        q = f"Compute {render_expr(node)}."
        ph = "sym"
    elif style == "verb":
        assert side == "left"
        q = (f"First {VERB1[op1].format(a=a, b=b)}, then {VERB2[op2].format(c=c)}. "
             f"What is the final result?")
        ph = "verb"
    elif style == "word":
        assert side == "left"
        q = WORD[(op1, op2)].format(a=a, b=b, c=c)
        ph = "story"
    else:
        raise ValueError(style)
    shape = "L" if side == "left" else "R"
    plan = [(op1, a, b), (op2, x, y)]
    p = {"op": f"{op1}>{op2}", "a": a, "b": b, "c": c}
    return _finish(p, family, f"{op1}>{op2}", f"{style}:{shape}:{op1}>{op2}", ph, plan, ans, q, d)


def make_chain3(rng, op1, op2, op3, d, family="emerge_chain3"):
    """op3(op2(op1(a, b), c), e), left nested."""
    for _ in range(400):
        a, b = _first(rng, op1, d)
        r1 = apply_op(op1, a, b)
        if not (2 <= r1 <= MAX_INTERMEDIATE):
            continue
        c = _partner(rng, op2, r1, "left", d)
        if c is None or not valid_op(op2, r1, c):
            continue
        r2 = apply_op(op2, r1, c)
        if not (2 <= r2 <= MAX_INTERMEDIATE):
            continue
        e = _partner(rng, op3, r2, "left", d)
        if e is None or not valid_op(op3, r2, e):
            continue
        ans = apply_op(op3, r2, e)
        if _ok_answer(ans, (a, b, c, e, r1, r2)):
            break
    else:
        raise RuntimeError(f"could not build chain3 {op1}>{op2}>{op3} d={d}")
    node = (op3, (op2, (op1, a, b), c), e)
    key = f"{op1}>{op2}>{op3}"
    p = {"op": key, "a": a, "b": b, "c": c, "e": e}
    return _finish(p, family, key, f"sym:L3:{key}", "sym",
                   [(op1, a, b), (op2, r1, c), (op3, r2, e)], ans, f"Compute {render_expr(node)}.", d)


def make_parallel(rng, op1, op2, op3, d, family="emerge_parallel"):
    """op3(op1(a, b), op2(c, e)); inner ops in add/sub/mul, outer in add/sub/mul/mod/gcd."""
    assert op1 in ("add", "sub", "mul") and op2 in ("add", "sub", "mul") and op3 in ("add", "sub", "mul", "mod", "gcd")
    for _ in range(400):
        a, b = _first(rng, op1, d)
        c, e = _first(rng, op2, d)
        x, y = apply_op(op1, a, b), apply_op(op2, c, e)
        left, right = (op1, a, b), (op2, c, e)
        if op3 in ("sub", "mod") and x < y:
            x, y, left, right = y, x, right, left
        if not valid_op(op3, x, y):
            continue
        ans = apply_op(op3, x, y)
        if _ok_answer(ans, (a, b, c, e, x, y)):
            break
    else:
        raise RuntimeError(f"could not build parallel {op1},{op2},{op3} d={d}")
    key = f"{op1}|{op2}>{op3}"
    p = {"op": key, "a": a, "b": b, "c": c, "e": e}
    return _finish(p, family, key, f"sym:P:{key}", "sym", [(op1, a, b), (op2, c, e), (op3, x, y)], ans,
                   f"Compute {render_expr((op3, left, right))}.", d)


def make_derived(rng, kind, d, family="emerge_derived"):
    """Ops that are not tools but are compositions of tools: lcm = a*b/gcd ; sq_add = a*a + b."""
    if kind == "lcm":
        p0 = H.make_heldout_problem(rng, "gcd", d)
        a, b = p0["a"], p0["b"]
        g = math.gcd(a, b)
        plan = [("gcd", a, b), ("mul", a, b), ("div", a * b, g)]
        return _finish({"op": "derived:lcm", "a": a, "b": b}, family, "lcm", "derived:lcm", "std", plan, a * b // g,
                       f"What is the least common multiple of {a} and {b}?", d)
    if kind == "sq_add":
        a, b = _rd(rng, d), _rd(rng, d)
        plan = [("mul", a, a), ("add", a * a, b)]
        return _finish({"op": "derived:sq_add", "a": a, "b": b}, family, "sq_add", "derived:sq_add", "std", plan,
                       a * a + b, f"Compute the square of {a}, then add {b}.", d)
    raise ValueError(kind)


# --------------------------------------------------------------------------- families / buckets
@dataclass(frozen=True)
class Family:
    name: str
    train: bool
    keys: tuple
    digits: tuple


def _pairkeys(pairs):
    return tuple(f"{x}>{y}" for x, y in pairs)


def _triples():
    ts = []
    for x, y in TRAIN_PAIRS:
        for y2, z in TRAIN_PAIRS:
            if y2 == y:
                ts.append((x, y, z))
    return tuple(ts)


def _feasible(keys, d=3):
    """Keep triples that can actually be generated (e.g. gcd>div>gcd cannot at 3 digits: every intermediate collapses)."""
    r, out = random.Random(0), []
    for k in keys:
        try:
            for _ in range(3):
                make_chain3(r, *k.split(">"), d)
            out.append(k)
        except RuntimeError:
            pass
    return tuple(out)


# all feasible 3-chains whose two bigrams were both trained (the triple itself is never trained)
TRAIN_TRIPLE_KEYS = _feasible(tuple("%s>%s>%s" % t for t in _triples()))
PARALLEL_KEYS = tuple(f"{i1}|{i2}>{o}" for i1 in ("add", "sub", "mul") for i2 in ("add", "sub", "mul")
                      for o in ("add", "sub", "mul", "mod", "gcd") if i1 <= i2)
WORD_TRAIN_PAIRS = tuple(f"{x}>{y}" for (x, y) in WORD)

FAMILIES = {f.name: f for f in [
    Family("replay", True, ("add", "sub", "mul"), (2, 3, 4, 5, 6)),
    Family("single_new", True, ("div", "gcd"), (2, 3, 4, 5, 6)),  # mod deliberately untrained: clean transfer test
    Family("gcd_guard", True, ("gcd",), (2, 3, 4, 5, 6)),
    Family("chain2", True, _pairkeys(TRAIN_PAIRS), (2, 3, 4)),
    # ---- eval-only
    Family("emerge_pairs", False, _pairkeys(HELDOUT_PAIRS), (2, 3, 4)),
    Family("emerge_verbal", False, _pairkeys(TRAIN_PAIRS), (2, 3, 4)),
    Family("emerge_right", False, _pairkeys(TRAIN_PAIRS), (2, 3, 4)),
    Family("emerge_chain3", False, TRAIN_TRIPLE_KEYS, (2, 3)),
    Family("emerge_parallel", False, PARALLEL_KEYS, (2, 3)),
    Family("emerge_word", False, WORD_TRAIN_PAIRS, (2, 3, 4)),
    Family("emerge_derived", False, ("lcm", "sq_add"), (2, 3, 4)),
    Family("phrasing_held", False, OPS, (2, 3, 4, 5)),
    Family("gcd_call_stall", False, ("gcd",), (7, 8)),
]}
TRAIN_FAMILIES = tuple(n for n, f in FAMILIES.items() if f.train)
EVAL_FAMILIES = tuple(n for n, f in FAMILIES.items() if not f.train)


def make_for(family, key, d, rng):
    """Generate one problem of `family` for `key` at operand length d."""
    if family == "replay":
        return make_single(rng, key, d, family=family)
    if family in ("single_new",):
        return make_single(rng, key, d, family=family)
    if family == "gcd_guard":
        return make_single(rng, "gcd", d, phrasing_idx=0, family=family)
    if family == "chain2":
        o1, o2 = key.split(">")
        return make_chain2(rng, o1, o2, d, "left", "sym", family)
    if family == "emerge_pairs":
        o1, o2 = key.split(">")
        return make_chain2(rng, o1, o2, d, "left", "sym", family)
    if family == "emerge_verbal":
        o1, o2 = key.split(">")
        return make_chain2(rng, o1, o2, d, "left", "verb", family)
    if family == "emerge_right":
        o1, o2 = key.split(">")
        return make_chain2(rng, o1, o2, d, "right", "sym", family)
    if family == "emerge_word":
        o1, o2 = key.split(">")
        p = make_chain2(rng, o1, o2, d, "left", "word", family)
        p["pair_in_train"] = (o1, o2) in TRAIN_PAIRS
        return p
    if family == "emerge_chain3":
        return make_chain3(rng, *key.split(">"), d, family)
    if family == "emerge_parallel":
        left, o3 = key.split(">")
        o1, o2 = left.split("|")
        return make_parallel(rng, o1, o2, o3, d, family)
    if family == "emerge_derived":
        return make_derived(rng, key, d, family)
    if family == "phrasing_held":
        return make_single(rng, key, d, held_phrasing=True, family=family)
    if family == "gcd_call_stall":
        return make_single(rng, "gcd", d, phrasing_idx=0, family=family)
    raise ValueError(family)


def bucket_id(family, key, d):
    return f"{family}|{key}|{d}"


def parse_bucket(b):
    f, k, d = b.split("|")[0], "|".join(b.split("|")[1:-1]), int(b.rsplit("|", 1)[1])
    return f, k, d


@dataclass
class MixtureSpec:
    """Which train families, base weights, optional linear ramps, digit ranges. All keys validated."""
    weights: dict = field(default_factory=lambda: {"replay": 0.25, "single_new": 0.20, "gcd_guard": 0.10,
                                                   "chain2": 0.45})
    ramps: dict = field(default_factory=dict)   # family -> [start_step, end_step, w_start, w_end]
    digits: dict = field(default_factory=dict)  # family -> list of operand lengths (default FAMILIES[f].digits)

    def validate(self):
        for f, w in self.weights.items():
            if f not in TRAIN_FAMILIES:
                raise ValueError(f"family {f!r} is not a train family (eval-only families can never be trained on): "
                                 f"{TRAIN_FAMILIES}")
            if w < 0:
                raise ValueError(f"negative weight for {f}")
        if sum(self.weights.values()) <= 0:
            raise ValueError("mixture weights sum to 0")
        for f, r in self.ramps.items():
            if f not in self.weights or len(r) != 4 or r[1] <= r[0] or min(r[2], r[3]) < 0:
                raise ValueError(f"bad ramp for {f}: {r}")
        for f, ds in self.digits.items():
            if f not in self.weights or not ds or min(ds) < 1:
                raise ValueError(f"bad digits for {f}: {ds}")
        return self


PRESETS = {
    "curriculum": MixtureSpec(weights={"replay": 0.25, "single_new": 0.20, "gcd_guard": 0.10, "chain2": 0.45},
                              ramps={"chain2": [0, 60, 0.15, 0.45]}),
    "singles_only": MixtureSpec(weights={"replay": 0.40, "single_new": 0.40, "gcd_guard": 0.20}),
}


class TaskMixture:
    """Enumerates buckets (family|key|digits) and generates problems. Never emits eval-only units or any
    question in `exclude_questions` (frozen eval suites)."""

    def __init__(self, spec: MixtureSpec, exclude_questions=frozenset()):
        self.spec = spec.validate()
        self.exclude = frozenset(exclude_questions)
        self._buckets = {}
        for f in spec.weights:
            ds = tuple(spec.digits.get(f, FAMILIES[f].digits))
            self._buckets[f] = [bucket_id(f, k, d) for k in FAMILIES[f].keys for d in ds]

    def families(self):
        return list(self.spec.weights)

    def buckets(self, family=None):
        return list(self._buckets[family]) if family else [b for v in self._buckets.values() for b in v]

    def weights_at(self, step=0):
        w = dict(self.spec.weights)
        for f, (s0, s1, w0, w1) in self.spec.ramps.items():
            t = min(1.0, max(0.0, (step - s0) / (s1 - s0)))
            w[f] = w0 + t * (w1 - w0)
        z = sum(w.values())
        return {f: v / z for f, v in w.items()}

    def make(self, bucket, rng):
        f, k, d = parse_bucket(bucket)
        for _ in range(50):
            p = make_for(f, k, d, rng)
            if p["question"] not in self.exclude:
                p["bucket"] = bucket
                return p
        raise RuntimeError(f"bucket {bucket} exhausted by exclusions")

    def train_units(self):
        """All units this mixture can emit (enumerated by sampling every bucket)."""
        rng = random.Random(0)
        out = set()
        for b in self.buckets():
            for _ in range(8):
                out.add(make_for(*parse_bucket(b), rng)["unit"])
        return out


class StaticSampler:
    """Non-adaptive baseline: seeded, weighted over families, uniform over buckets in the family.
    Same .sample(n) interface as sampler_v2.AdaptiveSampler."""

    def __init__(self, mixture: TaskMixture, seed=0):
        self.m, self.rng, self.step = mixture, random.Random(seed), 0

    def sample(self, n=1):
        w = self.m.weights_at(self.step)
        fams = list(w)
        out = []
        for _ in range(n):
            f = self.rng.choices(fams, [w[x] for x in fams])[0]
            out.append(self.m.make(self.rng.choice(self.m.buckets(f)), self.rng))
        self.step += 1
        return out

    def update(self, *a, **k):
        pass


# --------------------------------------------------------------------------- frozen eval suites
@dataclass(frozen=True)
class SuiteSpec:
    family: str
    n: int
    keys: tuple = ()      # () -> all keys of the family
    digits: tuple = ()    # () -> family default


SUITE_SEED = 20261208
SUITES = {
    # regression guards (frozen; run before RL and at every guard step)
    "guard_gcd_call": SuiteSpec("gcd_guard", 36),
    "guard_phrasing": SuiteSpec("phrasing_held", 60),
    "val_single": SuiteSpec("single_new", 60, keys=("div", "mod", "gcd")),
    "val_chain2": SuiteSpec("chain2", 48),
    # watch-only: known circuit-side stall at 7-8 digits (also stalls before RL)
    "watch_gcd_78": SuiteSpec("gcd_call_stall", 20),
    # emergence suites (never trained on, never used for checkpoint selection)
    "emerge_pairs": SuiteSpec("emerge_pairs", 60),
    "emerge_verbal": SuiteSpec("emerge_verbal", 48),
    "emerge_right": SuiteSpec("emerge_right", 48),
    "emerge_chain3": SuiteSpec("emerge_chain3", 48),
    "emerge_parallel": SuiteSpec("emerge_parallel", 36),
    "emerge_word": SuiteSpec("emerge_word", 48),
    "emerge_derived": SuiteSpec("emerge_derived", 24),
}
EMERGE_SUITES = tuple(s for s in SUITES if s.startswith("emerge_"))
GUARD_SUITES = ("guard_arith_v1", "guard_heldout_v1", "guard_gcd_call", "guard_phrasing")
VAL_SUITES = ("val_single", "val_chain2")


def _suite_rng(name):
    return random.Random(f"{SUITE_SEED}:{name}")


def make_suite(name):
    """Deterministic frozen suite `name`. Round-robin over keys, then digits; questions unique within a suite."""
    if name == "guard_arith_v1":   # first 15 problems per length of the v1 eval set (same seed: comparable to v1 tables)
        return [dict(p, family="guard_arith_v1", key=p["op"], suite=name) for p in T.make_eval_set([2, 4, 6, 8], 15)]
    if name == "guard_heldout_v1":  # the v1 held-out set (div/mod/gcd, 2-8 digits): 'held-out' no longer, now a guard
        return [dict(p, family="guard_heldout_v1", key=p["op"], suite=name) for p in H.make_heldout_set()]
    spec = SUITES[name]
    fam = FAMILIES[spec.family]
    keys = spec.keys or fam.keys
    digits = spec.digits or fam.digits
    rng = _suite_rng(name)
    if spec.family == "emerge_chain3":  # a seeded distinct subset of triples, not just the first n
        keys = tuple(rng.sample(list(keys), min(len(keys), spec.n)))
    out, seen = [], set()
    i = 0
    while len(out) < spec.n:
        k = keys[i % len(keys)]
        d = digits[(i // len(keys)) % len(digits)]
        i += 1
        try:
            for _ in range(30):
                p = make_for(spec.family, k, d, rng)
                if p["question"] not in seen:
                    break
            else:
                continue
        except RuntimeError:  # infeasible (key, digits) combination, e.g. mod>sub>div at 2 digits
            if i > 50 * spec.n:
                raise
            continue
        seen.add(p["question"])
        p["suite"] = name
        out.append(p)
        if i > 50 * spec.n:
            raise RuntimeError(f"suite {name} cannot reach n={spec.n}")
    return out


def all_suites():
    return {n: make_suite(n) for n in ("guard_arith_v1", "guard_heldout_v1", *SUITES)}


def subsample(problems, k):
    """Deterministic every-k-th subset (guard-lite)."""
    return list(problems[::k]) if k > 1 else list(problems)


def suite_hash(problems):
    blob = json.dumps([[p["question"], p["answer"]] for p in problems], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def manifest(suites=None):
    suites = suites or all_suites()
    return {n: {"n": len(ps), "sha256": suite_hash(ps), "families": dict(Counter(p["family"] for p in ps)),
                "comps": len({p["comp"] for p in ps if "comp" in p})} for n, ps in suites.items()}


def eval_questions(suites=None):
    suites = suites or all_suites()
    return frozenset(p["question"] for ps in suites.values() for p in ps)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="print / write the pre-registration manifest of the frozen v2 suites")
    ap.add_argument("--write-manifest", default=None)
    a = ap.parse_args()
    m = manifest()
    if a.write_manifest:
        json.dump(m, open(a.write_manifest, "w"), indent=1, sort_keys=True)
    print(json.dumps(m, indent=1, sort_keys=True))
