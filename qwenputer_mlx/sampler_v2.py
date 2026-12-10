"""Difficulty-adaptive, family-balanced problem sampler for RL v2 (CPU only).

Problem it fixes: in v1 the chip8 arm reached sampled accuracy 1.0, so most late groups had zero reward variance
(no advantage, no gradient, ~47 s of rollout wasted). A GRPO group of G samples with success probability p carries
signal with probability  s(p) = 1 - p^G - (1-p)^G  (max at p = 0.5, 0 at p in {0,1}). The sampler:

  1. keeps a decayed Beta-like (successes, trials) count per bucket (family|key|digits), shrunk toward the
     family mean so sparse buckets are not over-trusted (`prior_strength`);
  2. draws family quotas from  mass_f = floor_f + (1 - sum floor) * norm(base_f * (signal_f + eps)^alpha)
     so saturated families give up mass but never below `min_share` (replay / guard families cannot starve);
  3. draws buckets inside a family with probability proportional to  s(p_hat) + signal_floor  (exploration);
  4. allocates the n prompts of a step by largest-remainder quotas (a step always spans the families).

Only buckets of the TaskMixture are sampled, so held-out units can never be drawn (see tasks_v2.TaskMixture).
update() takes the per-prompt (bucket, n_correct, n_samples) of the finished rollout.
"""
import math
import random
from dataclasses import dataclass, asdict

from . import tasks_v2 as V


@dataclass
class SamplerCfg:
    adaptive: bool = True
    decay: float = 0.98            # per update, applied to all counts (the policy is non-stationary)
    prior_strength: float = 4.0    # pseudo-trials pulling a bucket toward its family mean
    prior_p: float = 0.5           # family mean before any data
    signal_floor: float = 0.05     # keeps saturated / hopeless buckets sampled (they can come back / unstick)
    family_alpha: float = 1.0      # 0 = fixed family mass, 1 = fully proportional to signal
    family_eps: float = 0.05
    min_share: dict = None         # family -> floor on its share of prompts, e.g. {"replay": 0.1, "gcd_guard": 0.08}

    def validate(self, families=()):
        if not 0 < self.decay <= 1 or self.prior_strength < 0 or self.signal_floor < 0 or self.family_alpha < 0:
            raise ValueError("bad sampler config")
        ms = self.min_share or {}
        if sum(ms.values()) >= 1:
            raise ValueError("min_share sums to >= 1")
        for f in ms:
            if families and f not in families:
                raise ValueError(f"min_share for unknown family {f}")
        return self

    def to_dict(self):
        return asdict(self)


def p_signal(p, G):
    """Probability that a group of G iid samples with success prob p is not all-equal."""
    p = min(1.0, max(0.0, p))
    return 1.0 - p ** G - (1.0 - p) ** G


class AdaptiveSampler:
    def __init__(self, mixture: V.TaskMixture, group_size=8, cfg: SamplerCfg = None, seed=0):
        self.m, self.G = mixture, group_size
        self.cfg = (cfg or SamplerCfg()).validate(mixture.families())
        self.rng = random.Random(seed)
        self.stat = {b: [0.0, 0.0] for b in mixture.buckets()}   # bucket -> [successes, trials]
        self.step = 0

    # -- statistics
    def family_mean(self, f):
        s = sum(self.stat[b][0] for b in self.m.buckets(f))
        n = sum(self.stat[b][1] for b in self.m.buckets(f))
        k = self.cfg.prior_strength
        return (s + k * self.cfg.prior_p) / (n + k) if (n + k) > 0 else self.cfg.prior_p

    def p_hat(self, b):
        f = V.parse_bucket(b)[0]
        s, n = self.stat[b]
        k = self.cfg.prior_strength
        return (s + k * self.family_mean(f)) / (n + k) if (n + k) > 0 else self.cfg.prior_p

    def bucket_weights(self, family):
        bs = self.m.buckets(family)
        if not self.cfg.adaptive:
            return {b: 1.0 / len(bs) for b in bs}
        w = {b: p_signal(self.p_hat(b), self.G) + self.cfg.signal_floor for b in bs}
        z = sum(w.values())
        return {b: v / z for b, v in w.items()}

    def family_signal(self, f):
        w = self.bucket_weights(f)
        return sum(w[b] * p_signal(self.p_hat(b), self.G) for b in w) if self.cfg.adaptive else p_signal(self.family_mean(f), self.G)

    def family_mass(self):
        base = self.m.weights_at(self.step)
        fams = list(base)
        ms = self.cfg.min_share or {}
        floors = {f: ms.get(f, 0.0) for f in fams}
        free = 1.0 - sum(floors.values())
        if self.cfg.adaptive and self.cfg.family_alpha > 0:
            raw = {f: base[f] * (self.family_signal(f) + self.cfg.family_eps) ** self.cfg.family_alpha for f in fams}
        else:
            raw = dict(base)
        z = sum(raw.values())
        return {f: floors[f] + free * raw[f] / z for f in fams}

    def expected_signal_fraction(self):
        """Model-based expected fraction of groups with gradient under the current sampling distribution."""
        mass = self.family_mass()
        return sum(mass[f] * self.family_signal(f) for f in mass)

    # -- sampling
    def _quota(self, mass, n):
        raw = {f: mass[f] * n for f in mass}
        q = {f: int(math.floor(v)) for f, v in raw.items()}
        rest = n - sum(q.values())
        order = sorted(mass, key=lambda f: (-(raw[f] - q[f]), self.rng.random()))
        for f in order[:rest]:
            q[f] += 1
        return q

    def sample(self, n=1):
        mass = self.family_mass()
        quota = self._quota(mass, n)
        out = []
        for f, k in quota.items():
            if not k:
                continue
            w = self.bucket_weights(f)
            bs = list(w)
            for b in self.rng.choices(bs, [w[x] for x in bs], k=k):
                out.append(self.m.make(b, self.rng))
        self.rng.shuffle(out)
        self.step += 1
        return out

    def update(self, results):
        """results: iterable of (bucket, n_correct, n_samples)."""
        d = self.cfg.decay
        if d < 1:
            for v in self.stat.values():
                v[0] *= d
                v[1] *= d
        for b, c, n in results:
            self.stat[b][0] += c
            self.stat[b][1] += n

    # -- logging / resume
    def summary(self):
        mass = self.family_mass()
        return {"mass": mass, "family_p": {f: self.family_mean(f) for f in mass},
                "expected_signal": self.expected_signal_fraction()}

    def state_dict(self):
        return {"stat": self.stat, "step": self.step, "rng": _rng_to_json(self.rng.getstate())}

    def load_state_dict(self, d):
        self.stat = {k: list(v) for k, v in d["stat"].items()}
        self.step = d["step"]
        self.rng.setstate(_rng_from_json(d["rng"]))


def _rng_to_json(s):
    return [s[0], list(s[1]), s[2]]


def _rng_from_json(s):
    return (s[0], tuple(s[1]), s[2])


def results_from_samples(problems, samples):
    """samples: dicts with 'pi' (index into problems) and 'correct'. -> [(bucket, n_correct, n)]."""
    agg = {}
    for s in samples:
        b = problems[s["pi"]]["bucket"]
        c, n = agg.get(s["pi"], (0, 0))
        agg[s["pi"]] = (c + int(bool(s["correct"])), n + 1)
    return [(problems[pi]["bucket"], c, n) for pi, (c, n) in agg.items()]
