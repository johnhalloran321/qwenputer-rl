import copy
import json
import pathlib

import pytest

from qwenputer_mlx import config_v2 as C
from qwenputer_mlx import guard_v2 as GD
from qwenputer_mlx import rewards_v2 as R
from qwenputer_mlx import tasks_v2 as V
from qwenputer_mlx import train_v2 as TR  # imports no mlx at module level

CFGDIR = pathlib.Path(__file__).resolve().parents[1] / "configs"


def rows(flags, prefix="q"):
    return [{"question": f"{prefix}{i}", "correct": bool(f)} for i, f in enumerate(flags)]


# ------------------------------------------------------------------ guard
def test_sign_test():
    assert GD.sign_test_p(0, 0) == 1.0
    assert GD.sign_test_p(13, 0) == pytest.approx(2 ** -13)
    assert GD.sign_test_p(5, 5) > 0.5
    assert GD.sign_test_p(10, 0) < GD.sign_test_p(9, 0)


def test_v1_gcd_regression_would_be_caught():
    before = rows([1] * 27 + [0] * 2)                        # 27/29
    after = rows([1] * 14 + [0] * 13 + [0] * 2)              # 14/29: the 13 flips are among the formerly-correct
    after = rows([0] * 13 + [1] * 14 + [0] * 2)
    c = GD.check_guard(before, after)
    assert c["worse"] == 13 and c["better"] == 0 and c["status"] == "hard"


def test_noise_is_not_a_regression():
    before = rows([1] * 20 + [0] * 10)
    after = rows([1] * 19 + [0] * 1 + [1] * 1 + [0] * 9)     # one flip each way
    assert GD.check_guard(before, after)["status"] == "ok"
    mild = rows([0] * 2 + [1] * 18 + [0] * 10)               # 2 flips: below min_flips
    assert GD.check_guard(before, mild)["status"] == "ok"


def test_mismatched_items_raise():
    with pytest.raises(ValueError):
        GD.paired(rows([1, 0]), rows([1, 0], prefix="z"))


def _hist(vals, guard_drop_at=None):
    """vals: val accuracy per step; guard suite drops catastrophically at index guard_drop_at."""
    h = []
    for i, v in enumerate(vals):
        n = 20
        val = rows([1] * round(v * n) + [0] * (n - round(v * n)), "v")
        g = rows([1] * 20, "g") if guard_drop_at is None or i < guard_drop_at else rows([0] * 12 + [1] * 8, "g")
        h.append(dict(step=i * 10, suites={"val_chain2": val, "guard_gcd_call": g}))
    return h


def test_select_checkpoint_rule():
    h = _hist([0.3, 0.5, 0.7, 0.9, 0.85])
    step, rep = GD.select_checkpoint(h, ["guard_gcd_call"], ["val_chain2"])
    assert step == 30
    # best val checkpoint violates the guard -> next best eligible one is chosen
    h = _hist([0.3, 0.5, 0.7, 0.95, 0.85], guard_drop_at=3)
    step, rep = GD.select_checkpoint(h[:3] + [h[3]], ["guard_gcd_call"], ["val_chain2"])
    assert step == 20 and rep["candidates"][-1]["violated"] == ["guard_gcd_call"]
    # RL did not help: reference wins
    assert GD.select_checkpoint(_hist([0.5, 0.5, 0.51, 0.5]), ["guard_gcd_call"], ["val_chain2"])[0] == 0
    # tie -> earlier
    assert GD.select_checkpoint(_hist([0.3, 0.8, 0.8, 0.8]), ["guard_gcd_call"], ["val_chain2"])[0] == 10


def test_should_stop():
    g, v = ["guard_gcd_call"], ["val_chain2"]
    assert GD.should_stop(_hist([0.3, 0.5]), g, v) == (False, "")
    stop, why = GD.should_stop(_hist([0.3, 0.5, 0.7, 0.9], guard_drop_at=3), g, v)
    assert stop and "hard" in why
    stop, why = GD.should_stop(_hist([0.3, 0.9, 0.8, 0.8, 0.8]), g, v, patience=3)
    assert stop and "no val improvement" in why
    assert GD.should_stop(_hist([0.3, 0.9, 0.8, 0.8]), g, v, patience=3)[0] is False


def test_emergence_verdict():
    n = 40
    def suite(k, prefix="e"):
        return rows([1] * k + [0] * (n - k), prefix)
    before = {"emerge_pairs": suite(6)}
    control = {"emerge_pairs": suite(8)}
    good = {"emerge_pairs": suite(30)}
    meh = {"emerge_pairs": suite(8)}
    v = GD.emergence_verdict(before, [good, good], control, ["emerge_pairs"])
    assert v["emerge_pairs"]["emerged"]
    assert not GD.emergence_verdict(before, [good, meh], control, ["emerge_pairs"])["emerge_pairs"]["emerged"]   # must replicate
    # prompt-only control already explains the gain
    ctl_hi = {"emerge_pairs": suite(29)}
    assert not GD.emergence_verdict(before, [good], ctl_hi, ["emerge_pairs"])["emerge_pairs"]["emerged"]


# ------------------------------------------------------------------ config
def test_shipped_configs_load():
    files = sorted(CFGDIR.glob("rl_v2_*.json"))
    assert len(files) >= 4
    for f in files:
        cfg = C.load_config(f)
        assert len(cfg.seeds) >= 1
        assert cfg.mixture.spec().weights
    full = C.load_config(CFGDIR / "rl_v2_chip8_curriculum.json")
    assert len(full.seeds) >= 2 and full.guard.val_suites and not set(full.guard.val_suites) & set(V.EMERGE_SUITES)


def test_roundtrip_json_and_yaml():
    cfg = C.load_config(CFGDIR / "rl_v2_pilot.json")
    assert C.from_dict(json.loads(json.dumps(cfg.to_dict()))).to_dict() == cfg.to_dict()
    yaml = pytest.importorskip("yaml")
    p = CFGDIR.parent / ".pytest_cache" / "cfg_rt.yaml"
    p.parent.mkdir(exist_ok=True)
    p.write_text(yaml.safe_dump(cfg.to_dict()))
    assert C.load_config(p).to_dict() == cfg.to_dict()


@pytest.mark.parametrize("mut,err", [
    (lambda d: d["grpo"].__setitem__("group_size", 1), "group_size"),
    (lambda d: d.__setitem__("bogus", 1), "unknown keys"),
    (lambda d: d["grpo"].__setitem__("lerning_rate", 1), "unknown keys"),
    (lambda d: d["mixture"].update(preset="custom", weights={"emerge_pairs": 1.0}), "not a train family"),
    (lambda d: d["mixture"].__setitem__("preset", "nope"), "unknown mixture preset"),
    (lambda d: d["guard"]["val_suites"].append("emerge_pairs"), "must not include emergence"),
    (lambda d: d["guard"]["guard_suites"].append("no_such_suite"), "unknown suite"),
    (lambda d: d.__setitem__("arm", "base"), "has_tools"),
    (lambda d: d.__setitem__("seeds", [0, 0]), "seeds"),
    (lambda d: d["sampler"].__setitem__("min_share", {"replay": 0.7, "chain2": 0.4}), "min_share"),
    (lambda d: d["sampler"].__setitem__("min_share", {"emerge_pairs": 0.1}), "unknown family"),
    (lambda d: d["grpo"].__setitem__("lr", 0.5), "lr"),
])
def test_invalid_configs(mut, err):
    d = copy.deepcopy(C.load_config(CFGDIR / "rl_v2_chip8_curriculum.json").to_dict())
    mut(d)
    with pytest.raises(ValueError, match=err):
        C.from_dict(d)


# ------------------------------------------------------------------ train_v2.process_samples (CPU seam)
def _call(op, a, b, resp):
    return (f"<tool_call>\n<function={op}>\n<parameter=a>\n{a}\n</parameter>\n<parameter=b>\n{b}\n</parameter>\n"
            f"</function>\n</tool_call>\n<tool_response>\n{resp}\n</tool_response>\n<think>\n\n</think>\n\n")


def test_process_samples():
    mix = V.TaskMixture(V.PRESETS["curriculum"])
    import random
    p = mix.make("gcd_guard|gcd|4", random.Random(0))
    a, b, ans = p["a"], p["b"], p["answer"]
    good = _call("gcd", a, b, ans) + f"gcd({a}, {b}) = {ans}."
    loop = _call("gcd", a, b, ans) + f"gcd({a}, {b}) ="
    p2 = mix.make("replay|add|3", random.Random(1))
    allgood = f"{p2['a']} + {p2['b']} = {p2['answer']}"
    samples = [dict(prompt=[1], comp=[150] * 10, finished=True, pi=0, raw=good),
               dict(prompt=[1], comp=[150] * 10, finished=True, pi=0, raw=good),
               dict(prompt=[1], comp=[150] * 10, finished=False, pi=0, raw=loop),
               dict(prompt=[1], comp=[150] * 10, finished=False, pi=0, raw=loop)] + \
              [dict(prompt=[1], comp=[150] * 10, finished=True, pi=1, raw=allgood) for _ in range(4)]
    res, log = TR.process_samples([p, p2], samples, R.RewardCfg(), off=100)
    assert [s["correct"] for s in samples[:4]] == [True, True, False, False]
    assert samples[0]["adv"] > 0 > samples[2]["adv"]
    # plain 2-digit-ish add answered directly (3 digits => needs a tool => capped, but all 4 identical => no signal)
    assert all(s["adv"] == 0 for s in samples[4:])
    assert log["frac_groups_adv"] == 0.5 and "trailing_eq" in log["flags"]
    assert sorted(res) == sorted([(p["bucket"], 2, 4), (p2["bucket"], 0, 4)])  # allgood replay: ungrounded -> not strict-correct
