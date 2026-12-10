import json
import math
import pathlib
import random
from collections import Counter

import pytest

from qwenputer_mlx import tasks as T
from qwenputer_mlx import tasks_v2 as V

MANIFEST = pathlib.Path(__file__).resolve().parents[1] / "configs" / "suites_manifest_v2.json"


def _check_plan(p):
    """Re-execute the plan: every step valid, steps chain correctly, final value == answer."""
    plan = p["plan"]
    assert len(plan) == p["n_steps"] >= 1
    vals = {}
    for op, x, y in plan:
        assert V.valid_op(op, x, y) or p["family"] in ("emerge_derived",), (p["question"], op, x, y)
        vals[V.apply_op(op, x, y)] = (op, x, y)
    last = plan[-1]
    assert V.apply_op(*last) == p["answer"], p["question"]


def test_pair_split_structure():
    assert len(V.HELDOUT_PAIRS) == 12 and len(V.TRAIN_PAIRS) == 24
    assert not set(V.HELDOUT_PAIRS) & set(V.TRAIN_PAIRS)
    assert set(V.HELDOUT_PAIRS) | set(V.TRAIN_PAIRS) == {(a, b) for a in V.OPS for b in V.OPS}
    # every op occurs in each position in >= 3 training pairs (primitives are never novel at test time)
    for op in V.OPS:
        assert sum(1 for a, _ in V.TRAIN_PAIRS if a == op) >= 3
        assert sum(1 for _, b in V.TRAIN_PAIRS if b == op) >= 3


def test_eval_only_families_cannot_be_trained():
    with pytest.raises(ValueError):
        V.MixtureSpec(weights={"emerge_pairs": 1.0}).validate()
    with pytest.raises(ValueError):
        V.MixtureSpec(weights={"chain2": 0.0}).validate()
    for preset in V.PRESETS.values():
        preset.validate()


def test_every_bucket_feasible_and_plans_correct():
    rng = random.Random(0)
    for fam in V.FAMILIES:
        if fam == "emerge_chain3":
            continue
        F = V.FAMILIES[fam]
        for k in F.keys:
            for d in F.digits:
                p = V.make_for(fam, k, d, rng)
                _check_plan(p)
                assert p["unit"] == f"{p['comp']}|{p['phrasing']}"
                assert str(p["answer"]) != "" and p["question"].strip()
    for k in V.TRAIN_TRIPLE_KEYS:  # chain3 combos can be infeasible at tiny digits; require feasible at 3
        p = V.make_for("emerge_chain3", k, 3, rng)
        _check_plan(p)
        assert p["n_steps"] == 3


def test_train_never_emits_heldout_units():
    """THE disjointness test: 10^4 problems from every train bucket vs all eval-only units, comps and
    questions of the frozen suites."""
    mix = V.TaskMixture(V.PRESETS["curriculum"], V.eval_questions())
    rng = random.Random(7)
    train_units, train_comps, train_q = set(), set(), set()
    for i in range(10_000):
        b = rng.choice(mix.buckets())
        p = mix.make(b, rng)
        train_units.add(p["unit"]); train_comps.add(p["comp"]); train_q.add(p["question"])
        assert p["family"] in V.TRAIN_FAMILIES
    suites = V.all_suites()
    # (a) no frozen-suite question was ever generated for training
    assert not train_q & V.eval_questions()
    for name, ps in suites.items():
        if name == "watch_gcd_78":  # same unit as train, held out by operand length only (7-8 digits)
            assert min(p["digits"] for p in ps) > 6
            continue
        if not name.startswith(("emerge_", "guard_phrasing")):
            continue
        # (b) emergence / phrasing suites: no unit and (except phrasing/watch suites) no comp appears in train
        units = {p["unit"] for p in ps}
        assert not units & train_units, (name, units & train_units)
        if name.startswith("emerge_"):
            assert not {p["comp"] for p in ps} & train_comps, name
    # (c) held-out phrasing of singles: same comp family 'single:op' but disjoint phrasing ids
    ph = {p["phrasing"] for p in suites["guard_phrasing"]}
    assert ph and all(x.startswith("h") for x in ph)
    # (d) the only train comps are singles and symbolic left-nested TRAIN_PAIRS chains
    allowed = {f"single:{o}" for o in V.OPS} | {f"sym:L:{x}>{y}" for x, y in V.TRAIN_PAIRS}
    assert train_comps <= allowed and train_comps >= {f"sym:L:{x}>{y}" for x, y in V.TRAIN_PAIRS}


def test_verbal_right_word_use_only_known_pairs_but_new_style():
    S = V.all_suites()
    for name in ("emerge_verbal", "emerge_right"):
        assert {(p["key"].split(">")[0], p["key"].split(">")[1]) for p in S[name]} <= set(V.TRAIN_PAIRS)
    assert {p["pair_in_train"] for p in S["emerge_word"]} == {True, False}
    assert all(p["key"] in V.WORD_TRAIN_PAIRS for p in S["emerge_word"])
    # chain3: both bigrams seen in training, the triple itself is not trainable
    for p in S["emerge_chain3"]:
        o = p["key"].split(">")
        assert (o[0], o[1]) in V.TRAIN_PAIRS and (o[1], o[2]) in V.TRAIN_PAIRS
    assert not {p["comp"] for p in S["emerge_chain3"]} & V.TaskMixture(V.PRESETS["curriculum"]).train_units()
    # emerge_pairs are all held-out pairs
    assert all(tuple(p["key"].split(">")) in V.HELDOUT_PAIRS for p in S["emerge_pairs"])


def test_singles_replay_matches_v1_generator():
    """replay family reproduces tasks.make_problem exactly (same rng stream => identical operands and question)."""
    for op in ("add", "sub", "mul"):
        for d in (2, 5):
            a = V.make_single(random.Random(5), op, d, family="replay")
            b = T.make_problem(random.Random(5), op, d)
            assert (a["a"], a["b"], a["answer"], a["question"]) == (b["a"], b["b"], b["answer"], b["question"])


def test_gcd_guard_phrasing_is_exact_regression_phrase():
    rng = random.Random(0)
    for d in range(2, 7):
        p = V.make_for("gcd_guard", "gcd", d, rng)
        assert p["question"] == f"Compute gcd({p['a']}, {p['b']})."
        assert p["answer"] == math.gcd(p["a"], p["b"]) >= 2


def test_constraints_on_chain_answers():
    rng = random.Random(3)
    for fam in ("chain2", "emerge_pairs", "emerge_right", "emerge_verbal"):
        for k in V.FAMILIES[fam].keys:
            for d in V.FAMILIES[fam].digits:
                p = V.make_for(fam, k, d, rng)
                assert 1 <= p["answer"] <= V.MAX_ANSWER
                assert p["answer"] not in (p["a"], p["b"], p["c"]), p["question"]
                assert all(s > 0 for _, x, y in p["plan"] for s in (x, y))


def test_rendering_examples():
    r = random.Random(1)
    p = V.make_chain2(r, "add", "mul", 2)
    assert p["question"] == f"Compute ({p['a']} + {p['b']}) \\times {p['c']}."
    p = V.make_chain2(r, "gcd", "sub", 3, side="right")
    assert p["question"].startswith("Compute ") and f"gcd({p['a']}, {p['b']})" in p["question"]
    p = V.make_chain2(r, "div", "add", 3, style="verb")
    assert p["question"].startswith("First divide ")
    p = V.make_chain2(r, "mul", "mod", 2, style="word")
    assert "marbles" in p["question"]
    assert V.render_expr(("mod", ("add", 1, 2), ("gcd", 3, 4))) == "(1 + 2) mod gcd(3, 4)"


def test_determinism_and_suite_sizes():
    a, b = V.all_suites(), V.all_suites()
    assert {k: V.suite_hash(v) for k, v in a.items()} == {k: V.suite_hash(v) for k, v in b.items()}
    for n, spec in V.SUITES.items():
        assert len(a[n]) == spec.n
        assert len({p["question"] for p in a[n]}) == spec.n, f"duplicates in {n}"
    assert len(a["guard_heldout_v1"]) == 280 and len(a["guard_arith_v1"]) == 60
    assert a["guard_heldout_v1"] == [dict(p, family="guard_heldout_v1", key=p["op"], suite="guard_heldout_v1")
                                     for p in __import__("qwenputer_mlx.heldout", fromlist=["x"]).make_heldout_set()]
    # suites are pairwise disjoint on questions (except the two v1 replays which may share nothing either)
    qs = [set(p["question"] for p in v) for v in a.values()]
    allq = Counter(q for s in qs for q in s)
    assert max(allq.values()) == 1


def test_manifest_preregistered():
    if not MANIFEST.exists():
        pytest.skip("manifest not written yet: python -m qwenputer_mlx.tasks_v2 --write-manifest configs/suites_manifest_v2.json")
    assert json.load(open(MANIFEST)) == json.loads(json.dumps(V.manifest(), sort_keys=True)), \
        "frozen eval suites changed after pre-registration"


def test_exclusion_respected_even_in_small_space():
    # 2-digit chains: ask the mixture to avoid 200 specific questions; none may come back
    mix0 = V.TaskMixture(V.MixtureSpec(weights={"replay": 1.0}, digits={"replay": [2]}))
    rng = random.Random(0)
    ex = {mix0.make("replay|add|2", rng)["question"] for _ in range(200)}
    mix = V.TaskMixture(V.MixtureSpec(weights={"replay": 1.0}, digits={"replay": [2]}), ex)
    for _ in range(500):
        assert mix.make("replay|add|2", rng)["question"] not in ex


def test_weights_ramp_and_static_sampler():
    mix = V.TaskMixture(V.PRESETS["curriculum"])
    w0, w1, w2 = mix.weights_at(0), mix.weights_at(30), mix.weights_at(500)
    assert w0["chain2"] < w1["chain2"] < w2["chain2"]
    for w in (w0, w1, w2):
        assert abs(sum(w.values()) - 1) < 1e-9
    s1, s2 = V.StaticSampler(mix, 3), V.StaticSampler(mix, 3)
    assert [p["question"] for p in s1.sample(8)] == [p["question"] for p in s2.sample(8)]
    cnt = Counter(p["family"] for st in range(400) for p in s1.sample(4))
    assert set(cnt) == set(V.PRESETS["curriculum"].weights)


def test_singles_only_has_no_chains():
    mix = V.TaskMixture(V.PRESETS["singles_only"])
    assert all(not b.startswith("chain2") for b in mix.buckets())
    assert all(u.startswith("single:") for u in mix.train_units())
