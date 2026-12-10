"""Config schema for an RL v2 run (JSON, or YAML if PyYAML is installed). Strict: unknown keys are errors.

    cfg = load_config("configs/rl_v2_pilot.json")      # -> RunConfig (validated)
    cfg.to_dict()                                       # round-trips through json

Sections: run-level fields, grpo, mixture, sampler, reward, guard, eval. See plans/rl_v2.md for what each means.
"""
import json
from dataclasses import dataclass, field, fields, asdict, is_dataclass

from . import tasks_v2 as V
from .rewards_v2 import RewardCfg
from .sampler_v2 import SamplerCfg


DEFAULT_CONTROL_HINT = ("For expressions with several operations, call one tool per operation in the right order, "
                        "using only whole numbers as arguments.")


@dataclass
class GrpoCfg:
    steps: int = 300
    group_size: int = 12
    prompts_per_step: int = 6
    lr: float = 1e-5
    rank: int = 16
    lora_scale: float = 4.0
    temp: float = 1.0
    kl_coef: float = 0.02
    grad_clip: float = 1.0
    max_new_tokens: int = 1800
    micro_batch: int = 2
    rollout_chunk: int = 36
    save_every: int = 20                  # EXTRA checkpoints on this cadence (0 = none); every guard-eval step is always saved
    std_floor: float = 0.1
    min_adv_range: float = 0.05

    def validate(self):
        if self.group_size < 2 or self.prompts_per_step < 1 or self.steps < 1:
            raise ValueError("group_size >= 2, prompts_per_step >= 1, steps >= 1")
        if self.lr <= 0 or self.lr > 1e-3:
            raise ValueError("lr out of range (0, 1e-3]")
        if self.max_new_tokens < 64 or self.micro_batch < 1 or self.temp <= 0 or self.kl_coef < 0:
            raise ValueError("bad grpo fields")
        if self.rollout_chunk < 0 or self.save_every < 0:
            raise ValueError("rollout_chunk >= 0 and save_every >= 0")
        return self


@dataclass
class MixtureCfg:
    preset: str = "curriculum"        # key of tasks_v2.PRESETS, or "custom" to use weights/ramps/digits
    weights: dict = field(default_factory=dict)
    ramps: dict = field(default_factory=dict)
    digits: dict = field(default_factory=dict)

    def spec(self):
        if self.preset == "custom":
            return V.MixtureSpec(dict(self.weights), dict(self.ramps), dict(self.digits)).validate()
        if self.preset not in V.PRESETS:
            raise ValueError(f"unknown mixture preset {self.preset!r}; have {sorted(V.PRESETS)} or 'custom'")
        p = V.PRESETS[self.preset]
        return V.MixtureSpec(dict(self.weights or p.weights), dict(self.ramps or p.ramps),
                             dict(self.digits or p.digits)).validate()


@dataclass
class GuardCfg:
    eval_every: int = 40
    lite_stride: int = 3                       # in-loop guard uses every k-th item of each frozen suite
    guard_suites: list = field(default_factory=lambda: list(V.GUARD_SUITES))
    val_suites: list = field(default_factory=lambda: list(V.VAL_SUITES))
    external_suites: dict = field(default_factory=dict)   # name -> path of JSON problem list (e.g. results/probes/...)
    max_tokens: int = 1800
    abs_tol: float = 0.05
    hard_abs: float = 0.15
    alpha: float = 0.05
    min_flips: int = 3
    patience: int = 3
    min_gain: float = 0.02
    eval_at_end: bool = True                   # also run the guard at the last step if it is not an eval step

    def validate(self):
        if not self.val_suites:
            raise ValueError("guard.val_suites must not be empty: checkpoint selection needs validation suites")
        known = set(V.SUITES) | {"guard_arith_v1", "guard_heldout_v1"} | set(self.external_suites)
        for s in list(self.guard_suites) + list(self.val_suites):
            if s not in known:
                raise ValueError(f"unknown suite {s!r}")
        if set(self.val_suites) & set(V.EMERGE_SUITES):
            raise ValueError("validation (selection) suites must not include emergence suites")
        if self.eval_every < 1 or self.lite_stride < 1 or not 0 < self.alpha < 1:
            raise ValueError("bad guard fields")
        return self


@dataclass
class EvalCfg:
    suites: list = field(default_factory=lambda: ["guard_arith_v1", "guard_heldout_v1", *V.SUITES])
    max_tokens: int = 3000
    batch_size: int = 20
    prompt_control: bool = True               # run the no-RL prompt-only control (pre-RL model, hinted system prompt)
    control_hint: str = DEFAULT_CONTROL_HINT  # exact wording appended (after one space) to the system prompt in the control
    after_training: bool = True               # after training: run `suites` on the selected checkpoint (+ control if prompt_control)
    min_gain: float = 0.15                    # pre-registered effect size for an 'emerged' verdict
    alpha: float = 0.01

    def validate(self):
        known = set(V.SUITES) | {"guard_arith_v1", "guard_heldout_v1"}
        bad = [s for s in self.suites if s not in known]
        if bad:
            raise ValueError(f"unknown eval suites {bad}")
        if len(set(self.suites)) != len(self.suites):
            raise ValueError("duplicate eval suites")
        if not self.control_hint.strip() or "\n" in self.control_hint:
            raise ValueError("eval.control_hint must be a non-empty single line")
        return self


@dataclass
class RunConfig:
    name: str = "rl_v2"
    arm: str = "chip8"                        # chip8 | base
    seeds: list = field(default_factory=lambda: [0, 1])
    out_dir: str = "runs/rl_v2"
    init_adapter: str = None                  # None = fresh LoRA on the pre-RL model; or a v1 adapter dir
    system_variant: str = "standard"          # standard | composition_hint (prompt-only control, never trained)
    grpo: GrpoCfg = field(default_factory=GrpoCfg)
    mixture: MixtureCfg = field(default_factory=MixtureCfg)
    sampler: SamplerCfg = field(default_factory=SamplerCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    guard: GuardCfg = field(default_factory=GuardCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def validate(self):
        if self.arm not in ("chip8", "base"):
            raise ValueError("arm must be chip8|base")
        if self.system_variant not in ("standard", "composition_hint"):
            raise ValueError("system_variant")
        if len(set(self.seeds)) != len(self.seeds) or not self.seeds:
            raise ValueError("seeds must be a non-empty list of distinct ints")
        if self.arm == "base" and self.reward.has_tools:
            raise ValueError("arm=base has no tools: set reward.has_tools=false")
        if self.arm == "chip8" and not self.reward.has_tools:
            raise ValueError("arm=chip8 needs reward.has_tools=true")
        self.grpo.validate(); self.guard.validate(); self.eval.validate(); self.reward.validate()
        if self.guard.eval_every > self.grpo.steps:
            raise ValueError(f"guard.eval_every={self.guard.eval_every} > grpo.steps={self.grpo.steps}: "
                             "the guard would never run and no checkpoint could be selected")
        if self.arm == "base" and self.eval.prompt_control and self.eval.control_hint == DEFAULT_CONTROL_HINT:
            raise ValueError("the default control_hint talks about tools; arm=base needs its own eval.control_hint "
                             "or eval.prompt_control=false")
        if self.system_variant != "standard" and self.eval.after_training:
            raise ValueError("system_variant is a prompt-only control and must not be combined with training")
        spec = self.mixture.spec()
        self.sampler.validate(spec.weights.keys())
        return self

    def eval_steps(self):
        """Steps at which the guard runs (and therefore the only selectable steps besides 0). Each is saved."""
        n, e = self.grpo.steps, self.guard.eval_every
        s = list(range(e, n + 1, e))
        if self.guard.eval_at_end and (not s or s[-1] != n):
            s.append(n)
        return s

    def to_dict(self):
        return asdict(self)


_SECTIONS = {"grpo": GrpoCfg, "mixture": MixtureCfg, "sampler": SamplerCfg, "reward": RewardCfg,
             "guard": GuardCfg, "eval": EvalCfg}


def _build(cls, d, path):
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected an object")
    names = {f.name for f in fields(cls)}
    extra = set(d) - names
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    kw = {}
    for k, v in d.items():
        sub = _SECTIONS.get(k) if cls is RunConfig else None
        kw[k] = _build(sub, v, f"{path}.{k}") if sub else v
    return cls(**kw)


def from_dict(d):
    return _build(RunConfig, d, "config").validate()


def load_config(path):
    path = str(path)
    txt = open(path).read()
    if path.endswith((".yaml", ".yml")):
        import yaml  # optional dependency
        return from_dict(yaml.safe_load(txt))
    return from_dict(json.loads(txt))
