import json
import random
from collections import Counter

import pytest

from qwenputer_mlx import sampler_v2 as S
from qwenputer_mlx import tasks_v2 as V


def mk(**kw):
    mix = V.TaskMixture(V.PRESETS["curriculum"], V.eval_questions())
    cfg = S.SamplerCfg(min_share={"replay": 0.1, "gcd_guard": 0.08}, **kw)
    return S.AdaptiveSampler(mix, 8, cfg, seed=0), mix


def test_p_signal():
    assert S.p_signal(0, 8) == 0 and S.p_signal(1, 8) == 0
    assert S.p_signal(0.5, 8) > S.p_signal(0.9, 8) > S.p_signal(0.99, 8)
    assert abs(S.p_signal(0.5, 2) - 0.5) < 1e-12
    assert S.p_signal(0.9, 12) > S.p_signal(0.9, 8)        # more samples per prompt => more groups with signal


def test_family_mass_floor_sum_and_saturation():
    s, mix = mk()
    m0 = s.family_mass()
    assert abs(sum(m0.values()) - 1) < 1e-9
    # saturate replay (always right): its mass drops to (near) its floor, chain2 (p=.5) gains
    for _ in range(40):
        s.update([(b, 8, 8) for b in mix.buckets("replay")] + [(b, 4, 8) for b in mix.buckets("chain2")])
    m1 = s.family_mass()
    assert m1["replay"] < m0["replay"] and m1["replay"] >= 0.1 - 1e-9
    assert m1["chain2"] > m0["chain2"]
    assert m1["gcd_guard"] >= 0.08 - 1e-9
    assert abs(sum(m1.values()) - 1) < 1e-9


def test_bucket_preference_and_floor():
    s, mix = mk()
    bs = mix.buckets("chain2")
    easy, hard, mid = bs[0], bs[1], bs[2]
    for _ in range(30):
        s.update([(easy, 8, 8), (hard, 0, 8), (mid, 4, 8)])
    w = s.bucket_weights("chain2")
    assert w[mid] > w[easy] and w[mid] > w[hard]
    assert w[easy] > 0 and w[hard] > 0                    # exploration floor
    assert abs(sum(w.values()) - 1) < 1e-9


def test_non_adaptive_is_fixed_mass_and_uniform():
    mix = V.TaskMixture(V.PRESETS["curriculum"])
    s = S.AdaptiveSampler(mix, 8, S.SamplerCfg(adaptive=False), 0)
    s.update([(b, 8, 8) for b in mix.buckets("replay")])
    assert s.family_mass() == mix.weights_at(0)
    w = s.bucket_weights("chain2")
    assert max(w.values()) == pytest.approx(min(w.values()))


def test_signal_gain_in_simulation():
    """Simulated policy: replay/single saturated (p=.97), chains hard-ish (p~0.5). The adaptive sampler must
    yield clearly more groups with signal than the static mixture (the zero-variance problem of v1)."""
    random.seed(1)
    G = 8
    p_true = lambda b: {"replay": 0.97, "single_new": 0.95, "gcd_guard": 0.9}.get(V.parse_bucket(b)[0], 0.5)

    def run(adaptive):
        mix = V.TaskMixture(V.PRESETS["curriculum"], V.eval_questions())
        s = S.AdaptiveSampler(mix, G, S.SamplerCfg(adaptive=adaptive, min_share={"replay": 0.1, "gcd_guard": 0.08}), 0)
        s.step = 100  # past the ramp
        sig = tot = 0
        for _ in range(300):
            ps = s.sample(8)
            res = []
            for p in ps:
                c = sum(random.random() < p_true(p["bucket"]) for _ in range(G))
                res.append((p["bucket"], c, G))
                sig += 0 < c < G
                tot += 1
            s.update(res)
        return sig / tot
    a, b = run(True), run(False)
    assert a > b + 0.1, (a, b)


def test_sample_properties():
    s, mix = mk()
    for _ in range(50):
        ps = s.sample(8)
        assert len(ps) == 8 and all("bucket" in p for p in ps)
        assert all(p["family"] in V.TRAIN_FAMILIES for p in ps)
    qs = [p["question"] for _ in range(50) for p in s.sample(8)]
    assert not set(qs) & V.eval_questions()


def test_quota_spans_families():
    s, _ = mk()
    fams = Counter(p["family"] for _ in range(100) for p in s.sample(8))
    assert fams["replay"] >= 60 and fams["gcd_guard"] >= 50    # floors 0.1*800 / 0.08*800 (approx.)


def test_seeded_and_resume_state_roundtrip():
    a, mix = mk()
    b, _ = mk()
    assert [p["question"] for p in a.sample(8)] == [p["question"] for p in b.sample(8)]
    a.update([(a.m.buckets("chain2")[0], 3, 8)])
    st = json.loads(json.dumps(a.state_dict()))
    c, _ = mk()
    c.load_state_dict(st)
    assert [p["question"] for p in a.sample(8)] == [p["question"] for p in c.sample(8)]


def test_results_from_samples():
    probs = [{"bucket": "x|a|2"}, {"bucket": "y|b|3"}]
    samples = [{"pi": 0, "correct": True}, {"pi": 0, "correct": False}, {"pi": 1, "correct": False}]
    assert sorted(S.results_from_samples(probs, samples)) == [("x|a|2", 1, 2), ("y|b|3", 0, 1)]


def test_cfg_validation():
    with pytest.raises(ValueError):
        S.SamplerCfg(min_share={"a": 0.6, "b": 0.5}).validate()
    with pytest.raises(ValueError):
        S.SamplerCfg(min_share={"nope": 0.1}).validate(("replay",))
    with pytest.raises(ValueError):
        S.SamplerCfg(decay=0).validate()
