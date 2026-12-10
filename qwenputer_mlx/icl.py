"""In-context learning of NEW composite functions (CPU only, no mlx): seeded generators + scoring.

The model has the compiled circuit (exact add/sub/mul/div/mod/gcd tool calls). Here the PROMPT defines a fresh,
nonsense-named function in terms of add/sub/mul (F1), optionally with worked text examples (F2), or only shows
input->output pairs (F3), or shows a definition plus examples that follow a DIFFERENT function (F4). The model must
emit the right tool calls. A plain arithmetic reference ("Compute (a + b) * b - a" with the same numbers) separates
ICL difficulty from composition difficulty.

Cells (all deterministic functions of the seed constants below):
    F1_k0   definition only                         \
    F2_k2   definition + 2 worked examples           }  the SAME 40 (function, numbers) problems, paired
    F2_k4   definition + 4 worked examples           }
    plain   'Compute <expression with the numbers>' /
    F3_k4   no definition, 4 input->output pairs of a hidden 2-op function (separate problems)
    F4_k4   definition + 4 examples of a DIFFERENT function (separate problems); truth = follow the definition

Design rules (enforced by tests/test_icl*.py):
  * templates (and function names) are split into DEV / TEST pools by a hash; the experiment uses TEST only, smoke
    tests and any prompt development use DEV, so no template or name is shared;
  * answers are exact integers, every intermediate value is in [10, 1e10], no negatives, args pairwise distinct;
  * demos are of the same function with other numbers; demo k=2 is a prefix of demo k=4; no number of the test question
    (arguments, answer) appears anywhere in a demo.
"""
import hashlib
import itertools
import json
import random
import re
from collections import OrderedDict
from functools import lru_cache

from . import rewards_v2 as RW

OPS3 = ("add", "sub", "mul")
SYM = {"add": "+", "sub": "-", "mul": "*"}
PREC = {"add": 1, "sub": 1, "mul": 2}
MAXV = 10 ** 10
MINV = 10
VERSION = "icl-1"
CELLS = ("F1_k0", "F2_k2", "F2_k4", "F2s_k4", "F3_k4", "F4_k4", "plain")
CELL_INFO = {"F1_k0": ("F1", 0), "F2_k2": ("F2", 2), "F2_k4": ("F2", 4), "F2s_k4": ("F2s", 4), "F3_k4": ("F3", 4),
             "F4_k4": ("F4", 4), "plain": ("plain", 0)}
WORD = {"add": "plus", "sub": "minus", "mul": "times"}
DEFAULT_N = dict(f12=40, f3=30, f4=30, plain=40)
RESERVED_NAMES = frozenset({"add", "sub", "mul", "div", "mod", "gcd", "f", "g", "h"})

# first syllables are disjoint between the two name pools, so no function name is shared dev/test
FIRST = {"dev": ["zor", "blik", "quen", "fro", "mav", "tlu"],
         "test": ["gno", "dax", "vul", "prin", "jod", "hesk", "nib", "yar", "ske", "wep", "clum", "ort", "bax", "zil"]}
SECOND = ["p", "x", "ra", "dle", "zz", "lo", "nt", "m", "ky"]


# --------------------------------------------------------------------------- expression trees
# leaf = variable name (str); node = (op, left, right) with op in OPS3
def n_ops(t):
    return 0 if isinstance(t, str) else 1 + n_ops(t[1]) + n_ops(t[2])


def leaves(t):
    return [t] if isinstance(t, str) else leaves(t[1]) + leaves(t[2])


def render(t, env=None):
    """Standard precedence, left-associative; a right child of equal or lower precedence is parenthesised.
    env maps variable -> string to substitute (None = keep variable names)."""
    if isinstance(t, str):
        return str(env[t]) if env else t
    op, l, r = t
    ls, rs = render(l, env), render(r, env)
    if not isinstance(l, str) and PREC[l[0]] < PREC[op]:
        ls = f"({ls})"
    if not isinstance(r, str) and PREC[r[0]] <= PREC[op]:
        rs = f"({rs})"
    return f"{ls} {SYM[op]} {rs}"


def evaluate(t, env, steps=None):
    """Value of the tree; appends (op, x, y, result) per operation in post-order (left subtree first)."""
    if isinstance(t, str):
        return env[t]
    op, l, r = t
    x, y = evaluate(l, env, steps), evaluate(r, env, steps)
    v = x + y if op == "add" else x - y if op == "sub" else x * y
    if steps is not None:
        steps.append((op, x, y, v))
    return v


def to_json_tree(t):
    return t if isinstance(t, str) else [t[0], to_json_tree(t[1]), to_json_tree(t[2])]


def from_json_tree(t):
    return t if isinstance(t, str) else (t[0], from_json_tree(t[1]), from_json_tree(t[2]))


def _trees(n):
    if n == 0:
        return ["L"]
    out = []
    for i in range(n):
        for op in OPS3:
            for l in _trees(i):
                for r in _trees(n - 1 - i):
                    out.append((op, l, r))
    return out


def _fill(t, it):
    return next(it) if isinstance(t, str) else (t[0], _fill(t[1], it), _fill(t[2], it))


def _canon(t):
    if isinstance(t, str):
        return t
    a, b = _canon(t[1]), _canon(t[2])
    if t[0] in ("add", "mul") and b < a:
        a, b = b, a
    return f"{t[0]}({a},{b})"


def _subexprs(t):
    return [] if isinstance(t, str) else [_canon(t)] + _subexprs(t[1]) + _subexprs(t[2])


def _identical_children(t):
    """True when some operation has two identical operands, or two operations compute the same sub-expression (up to
    commutativity of + and *): either would make the plan degenerate (a - a, one call serving two steps)."""
    if isinstance(t, str):
        return False
    subs = _subexprs(t)
    return len(set(subs)) != len(subs) or _has_same_children(t)


def _has_same_children(t):
    if isinstance(t, str):
        return False
    return _canon(t[1]) == _canon(t[2]) or _has_same_children(t[1]) or _has_same_children(t[2])


_PROBE = [dict(a=7, b=11, c=13), dict(a=1009, b=37, c=211), dict(a=523, b=881, c=17), dict(a=61, b=4001, c=307),
          dict(a=29, b=3, c=1999)]


def _sig(t):
    return tuple(evaluate(t, p) for p in _PROBE)


@lru_cache(maxsize=None)
def _sigs_upto(m):
    out = set()
    for j in range(m + 1):
        for shape in _trees(j):
            for assign in itertools.product("abc", repeat=j + 1):
                out.add(_sig(_fill(shape, iter(assign))))
    return frozenset(out)


def _is_trivial(t, vs):
    """The function equals (on the probe points) a variable, a constant, or some expression with FEWER operations,
    e.g. (a + b) - a or c + (b + a) - a: its operations would not all be needed, so it is not a real n-op composite."""
    sig = _sig(t)
    return len(set(sig)) == 1 or sig in _sigs_upto(n_ops(t) - 1)


@lru_cache(maxsize=None)
def all_templates(nops, arity):
    """Every distinct expression tree with `nops` operations over variables a,b,c[:arity], each variable used at
    least once, no operation applied to two identical sub-expressions. Sorted by rendered string."""
    vs = "abc"[:arity]
    seen = {}
    for shape in _trees(nops):
        for assign in itertools.product(vs, repeat=nops + 1):
            if len(set(assign)) != arity:
                continue
            t = _fill(shape, iter(assign))
            if _identical_children(t) or _is_trivial(t, vs):
                continue
            seen.setdefault(render(t), t)
    return tuple(seen[k] for k in sorted(seen))


@lru_cache(maxsize=None)
def _fsig_cached(rendered, arity_vars):
    t = _TEMPLATE_BY_RENDER[rendered]
    vs = list(arity_vars)
    best = None
    for perm in itertools.permutations(vs):
        m = dict(zip(vs, perm))
        sig = tuple(evaluate(t, {v: p[m[v]] for v in vs}) for p in _PROBE)
        best = sig if best is None or sig < best else best
    return best


_TEMPLATE_BY_RENDER = {}


def fsig(t):
    """Function identity of a template: its values on probe points, minimised over renamings of the variables, so
    (a + b) * b, (b + a) * b and (b + a) * a (a<->b renamed) are ONE function."""
    r = render(t)
    _TEMPLATE_BY_RENDER.setdefault(r, t)
    return _fsig_cached(r, "".join(sorted(set(leaves(t)))))


def _bucket(sig):
    return int(hashlib.sha256(("icl-fn|" + repr(sig)).encode()).hexdigest(), 16) % 4


def split_of_template(t):
    """25% of FUNCTIONS (not strings) are DEV (smoke tests / prompt development), 75% TEST (the experiment)."""
    return "dev" if _bucket(fsig(t)) == 0 else "test"


def template_pool(nops, arity, split):
    return tuple(t for t in all_templates(nops, arity) if split_of_template(t) == split)


def fn_names(split):
    names = sorted(a + b for a in FIRST[split] for b in SECOND)
    random.Random("icl-names|" + split).shuffle(names)
    assert not set(names) & RESERVED_NAMES
    return names


# --------------------------------------------------------------------------- sampling
def _rng(tag, i):
    return random.Random(int(hashlib.sha256(f"{VERSION}|{tag}|{i}".encode()).hexdigest()[:16], 16))


def _plan_key(op, x, y):
    return (op, min(x, y), max(x, y)) if op in ("add", "mul") else (op, x, y)


def sample_values(rng, tree, vs, d_choices=(3, 3, 4, 4, 5), tries=4000, forbid_numbers=(), extra_ok=None):
    """Random argument values making every step valid: operands pairwise distinct, every intermediate and the answer in
    [MINV, MAXV] (so sub never goes negative or to 0/1), no repeated step, no number in `forbid_numbers`.
    Returns (vals, steps, answer) or raises ValueError."""
    vs = list(vs)
    forbid = set(forbid_numbers)
    for _ in range(tries):
        vals = {}
        for v in vs:
            d = rng.choice(d_choices)
            vals[v] = rng.randint(10 ** (d - 1), 10 ** d - 1)
        if len(set(vals.values())) != len(vs):
            continue
        steps = []
        ans = evaluate(tree, vals, steps)
        if any(not (MINV <= r <= MAXV) for *_, r in steps):
            continue
        if len({_plan_key(o, x, y) for o, x, y, _ in steps}) != len(steps):
            continue
        nums = set(vals.values()) | {r for *_, r in steps}
        if nums & forbid:
            continue
        if extra_ok is not None and not extra_ok(vals, steps, ans):
            continue
        return vals, steps, ans
    raise ValueError("could not sample valid values for " + render(tree))


def call_str(name, vs, vals):
    return f"{name}({', '.join(str(vals[v]) for v in vs)})"


def steps_text(steps, style="words"):
    """style 'words': '3 plus 4 = 7' (primary); 'sym': '3 + 4 = 7'. Pilot finding (DEV split, pre-RL model): with infix
    symbols between numbers in the user message ('9760 * 41175 = 401868000') the circuit model emits a stream of chip
    tokens from the first position and never calls a tool; the worded form does not trigger this."""
    w = WORD if style == "words" else SYM
    return ", ".join(f"{x} {w[op]} {y} = {r}" for op, x, y, r in steps)


def demo_line(name, vs, vals, steps, ans, style="words"):
    return f"{call_str(name, vs, vals)}: {steps_text(steps, style)}. Answer: {ans}"


def _demo_numbers(vals, steps):
    return set(vals.values()) | {r for *_, r in steps}


def _make_demos(rng, name, tree, vs, test_numbers, k=4, **kw):
    """k worked examples of the same function; all numbers disjoint from the test question's args/answer."""
    out, seen = [], set()
    for _ in range(k):
        for _try in range(200):
            vals, steps, ans = sample_values(rng, tree, vs, forbid_numbers=test_numbers, **kw)
            key = tuple(vals[v] for v in vs)
            if key not in seen:
                seen.add(key)
                break
        else:
            raise ValueError("no distinct demo")
        out.append(dict(vals=vals, args=[vals[v] for v in vs], answer=ans, steps=[list(s) for s in steps],
                        text=demo_line(name, vs, vals, steps, ans), text_sym=demo_line(name, vs, vals, steps, ans, "sym")))
    return out


def _plan(steps):
    return [[o, x, y] for o, x, y, _ in steps]


def _digits(vals):
    return max(len(str(v)) for v in vals.values())


# --------------------------------------------------------------------------- cores (one per function instance)
def make_cores(n, split="test", tag="F12", name_offset=0):
    """F1/F2/plain instances: alternate 2 and 3 operations and arity 2/3 (i=0: 2 ops arity 2, i=1: 3 ops arity 2,
    i=2: 2 ops arity 3, ...). Distinct template per instance within each (nops, arity) pool."""
    names = fn_names(split)
    used, cores = set(), []
    for i in range(n):
        rng = _rng(f"{tag}|{split}", i)
        nops, arity = (2 if i % 2 == 0 else 3), (2 if (i // 2) % 2 == 0 else 3)
        vs = "abc"[:arity]
        pool = [t for t in template_pool(nops, arity, split) if _sig(t) not in used]
        for _attempt in range(50):
            if not pool:
                raise ValueError(f"only {len(used)} distinct {split} functions available; n={n} is too large")
            tree = rng.choice(pool)
            name = names[(name_offset + i) % len(names)]
            try:
                vals, steps, ans = sample_values(rng, tree, vs)
                demos = _make_demos(rng, name, tree, vs, _demo_numbers(vals, steps))
                break
            except ValueError:
                pool = [t for t in pool if t != tree]
        else:
            raise ValueError("no template works")
        used.add(_sig(tree))
        cores.append(dict(id=f"{tag}-{i:03d}", split=split, name=name, vars=list(vs), template=render(tree),
                          tree=to_json_tree(tree), nops=nops, arity=arity, vals=vals, args=[vals[v] for v in vs],
                          answer=ans, steps=[list(s) for s in steps], plan=_plan(steps), digits=_digits(vals),
                          demos=demos))
    return cores


def make_distractors(n, split="test", tag="F4", name_offset=70):
    """Definition of T1, worked examples of T2 != T1 (same name, same nops, same arity). Truth = T1(query)."""
    names = fn_names(split)
    cores = []
    for i in range(n):
        rng = _rng(f"{tag}|{split}", i)
        nops, arity = (2 if i % 2 == 0 else 3), (2 if (i // 2) % 2 == 0 else 3)
        vs = "abc"[:arity]
        pool = list(template_pool(nops, arity, split))
        for _attempt in range(100):
            t1, t2 = rng.sample(pool, 2)
            try:
                vals, steps, ans = sample_values(
                    rng, t1, vs, extra_ok=lambda v, s, a, t2=t2: _valid_for(t2, v) and evaluate(t2, v) != a)
                steps2 = []
                pans = evaluate(t2, vals, steps2)
                name = names[(name_offset + i) % len(names)]
                nums = _demo_numbers(vals, steps) | _demo_numbers(vals, steps2)
                demos = _make_demos(rng, name, t2, vs, nums)
                break
            except ValueError:
                continue
        else:
            raise ValueError("no distractor pair")
        cores.append(dict(id=f"{tag}-{i:03d}", split=split, name=name, vars=list(vs), template=render(t1),
                          tree=to_json_tree(t1), pattern_template=render(t2), pattern_tree=to_json_tree(t2),
                          nops=nops, arity=arity, vals=vals, args=[vals[v] for v in vs], answer=ans,
                          pattern_answer=pans, steps=[list(s) for s in steps], plan=_plan(steps),
                          pattern_plan=_plan(steps2), digits=_digits(vals), demos=demos))
    return cores


def _valid_for(tree, vals):
    steps = []
    evaluate(tree, vals, steps)
    return all(MINV <= r <= MAXV for *_, r in steps)


def _induction_ok(pairs, query, answer):
    """All 2-op, 2-arg templates (dev+test pools) consistent with every pair agree on the query answer."""
    for t in all_templates(2, 2):
        if all(evaluate(t, dict(a=x, b=y)) == out for (x, y), out in pairs):
            if evaluate(t, dict(a=query[0], b=query[1])) != answer:
                return False
    return True


def make_induction(n, split="test", tag="F3", name_offset=40, k=4):
    """Hidden 2-op, 2-arg function, k input->output pairs (2-3 digit inputs: pure induction is hopeless with 5-digit
    numbers) and a new query. The query answer is the same for every consistent 2-op template (well-defined truth)."""
    names = fn_names(split)
    cores = []
    for i in range(n):
        rng = _rng(f"{tag}|{split}", i)
        pool = template_pool(2, 2, split)
        for _attempt in range(400):
            tree = rng.choice(pool)
            try:
                vals, steps, ans = sample_values(rng, tree, "ab", d_choices=(2, 3))
                demos = _make_demos(rng, "f", tree, "ab", _demo_numbers(vals, steps), k=k, d_choices=(2, 3))
            except ValueError:
                continue
            pairs = [((d["args"][0], d["args"][1]), d["answer"]) for d in demos]
            if ans in {o for _, o in pairs}:
                continue
            if _induction_ok(pairs, (vals["a"], vals["b"]), ans):
                break
        else:
            raise ValueError("no identifiable induction problem")
        name = names[(name_offset + i) % len(names)]
        for d in demos:
            d["text"] = f"{name}({d['args'][0]}, {d['args'][1]}) = {d['answer']}"
        cores.append(dict(id=f"{tag}-{i:03d}", split=split, name=name, vars=["a", "b"], template=render(tree),
                          tree=to_json_tree(tree), nops=2, arity=2, vals=vals, args=[vals["a"], vals["b"]],
                          answer=ans, steps=[list(s) for s in steps], plan=_plan(steps), digits=_digits(vals),
                          demos=demos))
    return cores


# --------------------------------------------------------------------------- prompts
def define_line(core):
    return f"Define {core['name']}({', '.join(core['vars'])}) = {core['template']}."


def ask_line(core):
    return f"Compute {call_str(core['name'], core['vars'], core['vals'])}."


def prompt_defined(core, k=0, style="words"):
    """F1 (k=0) / F2 (k=2, 4). Demos are a prefix of core['demos'] (nested across k)."""
    if k == 0:
        return f"{define_line(core)}\n{ask_line(core)}"
    shots = "\n".join(d["text" if style == "words" else "text_sym"] for d in core["demos"][:k])
    return f"{define_line(core)}\n\nWorked examples:\n{shots}\n\n{ask_line(core)}"


def prompt_induced(core, k=4):
    shots = "\n".join(d["text"] for d in core["demos"][:k])
    return (f"The function {core['name']} is not defined here, but it was evaluated on these inputs:\n{shots}\n\n"
            f"What is {call_str(core['name'], core['vars'], core['vals'])}?")


def prompt_plain(core):
    return f"Compute {render(from_json_tree(core['tree']), core['vals'])}."


def _problem(core, cell, question, **extra):
    fam, k = CELL_INFO[cell]
    return dict(id=core["id"], cell=cell, family=fam, k=k, question=question, answer=core["answer"],
                plan=core["plan"], digits=core["digits"], op="icl", nops=core["nops"], arity=core["arity"],
                template=core["template"], name=core["name"], key=f"{fam}|k{k}|{core['nops']}op", **extra)


def build_cells(split="test", n_f12=DEFAULT_N["f12"], n_f3=DEFAULT_N["f3"], n_f4=DEFAULT_N["f4"],
                n_plain=None, cells=CELLS):
    """OrderedDict cell -> list of problem dicts. F1/F2/plain are the same function instances (same ids)."""
    n_plain = n_f12 if n_plain is None else n_plain
    out = OrderedDict()
    cores12 = make_cores(max(n_f12, n_plain), split) if any(c in cells for c in ("F1_k0", "F2_k2", "F2_k4", "F2s_k4", "plain")) else []
    for cell in cells:
        if cell == "F1_k0":
            out[cell] = [_problem(c, cell, prompt_defined(c, 0)) for c in cores12[:n_f12]]
        elif cell in ("F2_k2", "F2_k4", "F2s_k4"):
            k = CELL_INFO[cell][1]
            st = "sym" if cell == "F2s_k4" else "words"
            out[cell] = [_problem(c, cell, prompt_defined(c, k, st)) for c in cores12[:n_f12]]
        elif cell == "plain":
            out[cell] = [_problem(c, cell, prompt_plain(c)) for c in cores12[:n_plain]]
        elif cell == "F3_k4":
            out[cell] = [_problem(c, cell, prompt_induced(c)) for c in make_induction(n_f3, split)]
        elif cell == "F4_k4":
            out[cell] = [_problem(c, cell, prompt_defined(c, 4), pattern_answer=c["pattern_answer"],
                                  pattern_plan=c["pattern_plan"], pattern_template=c["pattern_template"])
                         for c in make_distractors(n_f4, split)]
        else:
            raise ValueError(cell)
    return out


def problems_sha(problems):
    return hashlib.sha1(json.dumps([(p["id"], p["question"], p["answer"]) for p in problems]).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- scoring
def score(problem, raw, finished=True, gen_tokens=None, n_chip=None):
    """Per-generation record using rewards_v2 (strict `correct` = right final answer, finished, grounded in a tool
    response). `raw` = decoded generation with chip tokens removed (what train_v2._raw returns)."""
    A = RW.analyze(problem, raw, finished, gen_tokens, n_chip)
    cat = RW.classify(problem, raw, finished, n_chip)
    calls, resps, final = A["calls"], A["resps"], A["final"]
    nreq = len(problem["plan"])
    answer_ok = bool(A["correct_raw"] and finished)
    grounded_hit = final is not None and any(r.strip() == str(final) for r in resps)
    if answer_ok and cat == "correct":
        out_class = "correct_grounded"
    elif answer_ok and cat == "fake_response":
        out_class = "correct_fake_response"      # tool responses typed by the model (no chip tokens behind them)
    elif answer_ok:
        out_class = "correct_ungrounded"
    elif final is not None and final == problem["answer"] and not finished:
        out_class = "right_unfinished"           # right integer but generation never terminated
    elif final is None:
        out_class = "no_answer"
    elif grounded_hit:
        out_class = "wrong_copied_tool_result"
    else:
        out_class = "wrong_ungrounded"
    stall = A["stall"]
    row = dict(id=problem["id"], cell=problem["cell"], k=problem["k"], family=problem["family"], nops=nreq,
               correct=(cat == "correct"), answer_correct=answer_ok, final=final, truth=problem["answer"],
               category=cat, out_class=out_class, n_calls=len(calls), n_required=nreq,
               calls_ok=len(calls) == nreq, frac_plan=A["frac_plan"], plan_complete=A["frac_plan"] >= 1.0,
               exact_plan=A["frac_plan"] >= 1.0 and len(calls) == nreq,
               under_called=len(calls) < nreq, over_called=len(calls) > nreq, no_tool=not calls,
               finished=bool(finished), stall=bool(stall) or not finished, stall_reasons=list(stall),
               gen_tokens=gen_tokens, n_chip=n_chip,
               chip_only=bool(n_chip) and gen_tokens is not None and n_chip >= gen_tokens)
    if "pattern_answer" in problem:
        pa = problem["pattern_answer"]
        row["rule"] = "definition" if final == problem["answer"] else "pattern" if final == pa else "other"
        row["pattern_frac_plan"] = RW.plan_fraction(calls, [tuple(s) for s in problem["pattern_plan"]])
        row["pattern_plan_complete"] = row["pattern_frac_plan"] >= 1.0
        row["pattern_answer_in_tool_resp"] = any(r.strip() == str(pa) for r in resps)
    return row


# --------------------------------------------------------------------------- statistics (exact, no scipy)
def sign_test(better, worse):
    """Exact two-sided binomial sign test on discordant pairs (p=0.5). Returns p (1.0 when no discordant pairs)."""
    n = better + worse
    if n == 0:
        return 1.0
    from math import comb
    k = min(better, worse)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def paired_flips(a_rows, b_rows, key="correct"):
    """a -> b by problem id. Returns dict(n, a, b, better, worse, p): better = wrong in a and right in b."""
    A = {r["id"]: bool(r[key]) for r in a_rows}
    B = {r["id"]: bool(r[key]) for r in b_rows}
    ids = sorted(set(A) & set(B))
    better = sum((not A[i]) and B[i] for i in ids)
    worse = sum(A[i] and not B[i] for i in ids)
    return dict(n=len(ids), a=sum(A[i] for i in ids), b=sum(B[i] for i in ids), better=better, worse=worse,
                p=sign_test(better, worse))


_NUM = re.compile(r"\d+")


def numbers_in(text):
    return {int(x) for x in _NUM.findall(text)}
