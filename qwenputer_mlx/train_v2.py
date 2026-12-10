"""RL v2 driver: GRPOTrainer subclass (no edits to grpo.py) + guard-eval loop + CLI.   *** GPU CODE ***

The pure logic lives in tasks_v2 / rewards_v2 / sampler_v2 / guard_v2 / config_v2 (CPU-tested). This file only
wires them to the existing trainer and has NOT been run on a model yet: it is exercised by the smoke test in
plans/rl_v2.md section 11 (`--smoke`). `process_samples` is the CPU-tested seam.

    python -m qwenputer_mlx.train_v2 --config configs/rl_v2_pilot.json --seed 0 [--smoke]
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from . import guard_v2 as GD
from . import rewards_v2 as RW
from . import sampler_v2 as SM
from . import tasks_v2 as V
from .config_v2 import RunConfig, load_config


def process_samples(problems, samples, rcfg, off=1 << 60, group_kw=None):
    """CPU-testable core. `samples`: dicts with prompt/comp/finished/pi and `raw` (decoded text, chip tokens
    removed). Fills reward/correct/adv/flags in place, returns (sampler_results, log_dict)."""
    group_kw = group_kw or {}
    for s in samples:
        n_chip = sum(1 for t in s["comp"] if t >= off)
        rr = RW.reward(problems[s["pi"]], s["raw"], s["finished"], len(s["comp"]), n_chip, rcfg)
        s.update(reward=rr.total, correct=rr.correct, flags=rr.flags, parts=rr.parts, final=rr.final)
    groups = defaultdict(list)
    for s in samples:
        groups[s["pi"]].append(s)
    for g in groups.values():
        for s, a in zip(g, RW.group_advantages([x["reward"] for x in g], **group_kw)):
            s["adv"] = a
    fam = defaultdict(list)
    for s in samples:
        fam[problems[s["pi"]]["family"]].append(s["correct"])
    flags = Counter(f for s in samples for f in s["flags"])
    n = max(1, len(samples))
    log = dict(strict_acc=sum(s["correct"] for s in samples) / n,
               frac_groups_adv=sum(any(s["adv"] != 0 for s in g) for g in groups.values()) / max(1, len(problems)),
               flags={k: v / n for k, v in flags.items()},
               family_acc={f: sum(v) / len(v) for f, v in fam.items()},
               family_n={f: len(v) for f, v in fam.items()})
    return SM.results_from_samples(problems, samples), log


def _raw(arm, tok, toks):
    off = getattr(arm, "off", 1 << 60)
    stop = set(arm.stop_ids(tok))
    return tok.decode([t for t in toks if t < off and t not in stop])


def should_save(step, save_every, eval_every):
    """Checkpoint at every guard-eval step (a step the guard can select MUST exist on disk) and, additionally, on the
    save_every cadence (0 = no extra saves)."""
    return step % eval_every == 0 or (save_every > 0 and step % save_every == 0)


# ------------------------------------------------------------------ adapter checkpoints (pure python, no MLX)
def adapter_header(path):
    """Tensor names/offsets of <path>/adapters.safetensors read from the safetensors header (no MLX, no compute).
    Raises ValueError when the file is missing, truncated or malformed."""
    import struct
    f = Path(path) / "adapters.safetensors"
    if not f.is_file():
        raise ValueError(f"{f} is missing")
    size = f.stat().st_size
    with open(f, "rb") as fh:
        head = fh.read(8)
        if len(head) < 8:
            raise ValueError(f"{f} is truncated (no header)")
        n = struct.unpack("<Q", head)[0]
        if n <= 0 or n > size - 8:
            raise ValueError(f"{f}: bad header length {n}")
        try:
            meta = json.loads(fh.read(n))
        except ValueError as e:
            raise ValueError(f"{f}: unreadable header: {e}")
    if not isinstance(meta, dict):
        raise ValueError(f"{f}: header is not an object")
    meta.pop("__metadata__", None)
    if not meta:
        raise ValueError(f"{f}: no tensors")
    try:
        end = max(v["data_offsets"][1] for v in meta.values())
    except (KeyError, TypeError, IndexError, AttributeError):
        raise ValueError(f"{f}: malformed tensor entries")
    if 8 + n + end > size:
        raise ValueError(f"{f} is truncated: needs {8 + n + end} bytes, has {size}")
    return meta


def check_adapter_dir(path):
    """True-or-raise: <path> holds a complete adapter (weights + adapter_config.json with lora_parameters)."""
    meta = adapter_header(path)
    cfgf = Path(path) / "adapter_config.json"
    try:
        cfg = json.loads(cfgf.read_text())
        cfg["lora_parameters"]["rank"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{cfgf}: missing or invalid adapter config ({e!r})")
    if not any("lora" in k for k in meta):
        raise ValueError(f"{path}: no lora tensors in adapters.safetensors")
    return cfg


def check_adapter_matches_model(path, model_keys):
    """grpo.load_adapter_weights loads with strict=False, i.e. silently ignores keys the model does not have.
    Verify every tensor in the file names a trainable parameter so a wrong/old adapter fails loudly."""
    names = set(adapter_header(path))
    missing = sorted(names - set(model_keys))
    if missing:
        raise ValueError(f"adapter {path} has {len(missing)} tensors the model does not (first: {missing[:3]}): "
                         "wrong rank/arm for this config?")
    return len(names)


def _trainable_keys(model):
    from mlx.utils import tree_flatten
    return dict(tree_flatten(model.trainable_parameters()))


def load_adapter_checked(model, path):
    from . import grpo as G
    acfg = check_adapter_dir(path)
    check_adapter_matches_model(path, _trainable_keys(model))
    scales = {float(m.scale) for _, m in model.named_modules() if hasattr(m, "lora_a") and hasattr(m, "scale")}
    want = float(acfg["lora_parameters"].get("scale", float("nan")))
    if scales and scales != {want}:
        raise ValueError(f"adapter {path} was trained with LoRA scale {want} but the model is built with {sorted(scales)} "
                         "(config grpo.lora_scale): results would be silently wrong")
    G.load_adapter_weights(model, path)


def file_sha1(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def adapter_id(path):
    """Content id of an adapter dir (None = the pre-RL model)."""
    return "pre_rl" if path is None else "sha1:" + file_sha1(Path(path) / "adapters.safetensors")


def resolve_adapter(path, seed=None):
    """--adapter may be an adapter dir (adapters.safetensors), a run dir holding selected/, or a multi-seed parent
    holding seed<N>/selected. Returns the adapter dir, or None when the run selected the pre-RL model (legacy
    selected/PRE_RL.txt marker). Never falls back to adapters/ (the final step is not the selected one)."""
    p = Path(path)
    if (p / "adapters.safetensors").is_file():
        return p
    cands = [p / "selected"] + ([p / f"seed{seed}" / "selected"] if seed is not None else [])
    for c in cands:
        if (c / "adapters.safetensors").is_file():
            return c
    for c in cands:
        if (c / "PRE_RL.txt").is_file():
            return None
    raise FileNotFoundError(
        f"--adapter {path}: neither an adapter dir (adapters.safetensors) nor a run dir with selected/ "
        f"(looked in {[str(c) for c in cands]}). Run training to completion or pass a step_N dir.")


def publish_selected(out, step, info=None):
    """Copy step_<step> to <out>/selected (atomically replacing a previous one) and write selected/SELECTED.json.
    Step 0 is the zero-delta step_0 adapter saved before training (identical to the pre-RL model unless an
    init_adapter was used); selected/ therefore ALWAYS loads with grpo.load_adapter_weights.
    Raises FileNotFoundError/ValueError when the checkpoint is missing or incomplete: selection must be realisable."""
    import shutil
    out = Path(out)
    src = out / f"step_{step}"
    if not src.is_dir():
        raise FileNotFoundError(f"selected step {step} has no checkpoint at {src}")
    check_adapter_dir(src)
    tmp, dst, old = out / ".selected.tmp", out / "selected", out / ".selected.old"
    for d in (tmp, old):
        if d.exists():
            shutil.rmtree(d)
    shutil.copytree(src, tmp)
    meta = dict(info or {}, step=step)
    (tmp / "SELECTED.json").write_text(json.dumps(meta, indent=1))
    if step == 0 and not (info or {}).get("init_adapter"):
        (tmp / "PRE_RL.txt").write_text("selected step 0: zero LoRA delta = the pre-RL model.\n")
    if dst.exists():
        dst.rename(old)
    tmp.rename(dst)
    if old.exists():
        shutil.rmtree(old)
    return dst


def realisable_steps(out, steps):
    """Subset of `steps` whose step_<n> checkpoint exists and is complete."""
    ok = set()
    for s in steps:
        try:
            check_adapter_dir(Path(out) / f"step_{s}")
            ok.add(s)
        except ValueError:
            pass
    return ok


def existing_run_artifacts(out):
    out = Path(out)
    pats = ["step_*", "guard_step*.json", "selection.json", "v2_log.jsonl", "train_log.jsonl", "selected", "adapters",
            "eval_*.json"]
    return sorted(str(p.name) for pat in pats for p in out.glob(pat))


# ------------------------------------------------------------------ incremental per-suite evaluation
def eval_path(out, suite, control=False):
    return Path(out) / (f"eval_control_{suite}.json" if control else f"eval_{suite}.json")


def _atomic_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_suite_file(path):
    """Read eval_<suite>.json: {"meta", "n", "correct", "rows"} (also accepts a bare list of rows)."""
    d = json.load(open(path))
    return d if isinstance(d, dict) else dict(meta={}, rows=d, n=len(d), correct=sum(bool(r["correct"]) for r in d))


def _cached(path, meta, problems):
    """Rows of a finished suite file iff it matches this run (same adapter id, max_tokens, hint, frozen suite hash)."""
    try:
        d = load_suite_file(path)
        m = d["meta"]
        if any(m.get(k) != meta.get(k) for k in ("kind", "adapter", "max_tokens", "system_hint", "suite_sha", "n", "reward_sha", "batch_size", "model")):
            return None
        rows = d["rows"]
        if len(rows) != len(problems) or {r["question"] for r in rows} != {p["question"] for p in problems}:
            return None
        return rows
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_eval_suites(out, suites, evalfn, meta_base, control=False, resume=True, log=print):
    """Evaluate {name: problems} one suite at a time, writing eval_<suite>.json (eval_control_<suite>.json) after
    EACH suite (atomic), so a crash loses at most the suite in flight. With resume=True a suite whose file matches
    (adapter id, max_tokens, hint, suite hash, same items) is skipped. evalfn(name, problems) -> rows.
    Returns {name: rows}."""
    res = {}
    for name, probs in suites.items():
        p = eval_path(out, name, control)
        meta = dict(meta_base, suite=name, kind="control" if control else "eval", n=len(probs),
                    suite_sha=V.suite_hash(probs))
        rows = _cached(p, meta, probs) if resume else None
        if rows is not None:
            log(f"[v2] {p.name}: done already, skipping")
        else:
            t0 = time.time()
            rows = evalfn(name, probs)
            _atomic_json(p, dict(meta=meta, n=len(rows), correct=sum(bool(r["correct"]) for r in rows), rows=rows))
            log(f"[v2] {p.name}: {sum(bool(r['correct']) for r in rows)}/{len(rows)} in {time.time() - t0:.0f}s")
        res[name] = rows
    return res


def run_suite(arm, model, tok, problems, max_tokens, batch_size, params, base_cache, rcfg):
    """eval.evaluate + raw capture (same pattern as heldout.run_eval). Returns rows with strict v2 fields."""
    from . import eval as E
    raws, orig = [], arm.reward_text

    def rt(tok_, comp):
        raws.append(_raw(arm, tok_, comp))
        return orig(tok_, comp)
    arm.reward_text = rt
    try:
        ordered = [p for d in sorted({p["digits"] for p in problems}) for p in problems if p["digits"] == d]
        res = E.evaluate(arm, model, tok, ordered, max_tokens, batch_size, params, base_cache=base_cache)
    finally:
        del arm.reward_text
    assert len(raws) == len(res["rows"]) == len(ordered)
    rows = []
    for r, p, raw in zip(res["rows"], ordered, raws):
        rr = RW.reward(p, raw, r["finished"], r["gen_tokens"], r.get("n_chip_tokens"), rcfg)
        rows.append(dict(question=p["question"], family=p.get("family"), key=p.get("key"), digits=p["digits"],
                         correct=rr.correct, v1_correct=r["correct"], finished=r["finished"],
                         gen_tokens=r["gen_tokens"], reward=rr.total, final=rr.final,
                         category=RW.classify(p, raw, r["finished"], r.get("n_chip_tokens"), rcfg),
                         frac_plan=RW.analyze(p, raw, r["finished"], cfg=rcfg)["frac_plan"], raw_tail=raw[-400:]))
    return rows


def load_external(path):
    probs = json.load(open(path))
    probs = probs["problems"] if isinstance(probs, dict) else probs
    for p in probs:
        for k in ("question", "answer", "digits", "op"):
            if k not in p:
                raise ValueError(f"{path}: problem missing {k!r}")
    return probs


def get_suites(cfg: RunConfig, names, stride=1):
    out = {}
    for n in names:
        probs = load_external(cfg.guard.external_suites[n]) if n in cfg.guard.external_suites else V.make_suite(n)
        out[n] = V.subsample(probs, stride)
    return out


def make_arms(cfg):
    """(standard_arm, train_arm). train_arm is a hinted copy only for the prompt-only variant (never trained)."""
    from .arms import get_arm
    std = get_arm(cfg.arm)
    return std, (std.hinted(cfg.eval.control_hint) if cfg.system_variant == "composition_hint" else std)


def main():
    from . import paths as P
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="2 steps, 2 prompts x 4 samples, 8-problem guard")
    ap.add_argument("--eval-only", action="store_true", help="skip training: evaluate cfg.eval.suites (use with --adapter)")
    ap.add_argument("--adapter", default=None,
                    help="adapter dir (step_N), or a run dir containing selected/ (or a parent containing seed<N>/selected)")
    ap.add_argument("--out-dir", default=None, help="eval-only: write eval_*.json here instead of <cfg.out_dir>/seed<N>")
    ap.add_argument("--final-eval", action="store_true",
                    help="after training: run cfg.eval.suites on the selected checkpoint (overrides cfg.eval.after_training)")
    ap.add_argument("--control", action="store_true",
                    help="eval-only: also run the prompt-only no-RL control (pre-RL model + cfg.eval.control_hint) "
                         "even if cfg.eval.prompt_control is false (when it is true the control runs anyway)")
    ap.add_argument("--control-only", action="store_true", help="eval-only: run ONLY the prompt-only control")
    ap.add_argument("--no-control", action="store_true", help="skip the control even if cfg.eval.prompt_control")
    ap.add_argument("--no-resume", action="store_true", help="re-run suites even if eval_<suite>.json already exists")
    ap.add_argument("--overwrite", action="store_true", help="train into a directory that already holds run artifacts")
    P.add_path_args(ap)
    a = ap.parse_args()
    P.apply_path_args(a)
    cfg = load_config(a.config)
    if a.seed not in cfg.seeds:
        raise SystemExit(f"seed {a.seed} not in config seeds {cfg.seeds}")
    if a.smoke:
        cfg.grpo.steps, cfg.grpo.group_size, cfg.grpo.prompts_per_step = 2, 4, 2
        cfg.grpo.rollout_chunk, cfg.grpo.save_every = 8, 1
        cfg.guard.eval_every, cfg.guard.lite_stride = 1, 40
        cfg.guard.guard_suites = ["guard_gcd_call"]; cfg.guard.val_suites = ["val_chain2"]
        cfg.eval.suites = ["guard_gcd_call", "val_chain2"]; cfg.eval.prompt_control = False
        cfg.eval.after_training = True
    if a.final_eval:
        cfg.eval.after_training = True
    if a.no_control:
        cfg.eval.prompt_control = False
    cfg.validate()
    if (a.control or a.control_only) and not a.eval_only:
        raise SystemExit("--control/--control-only are eval-only flags (after training, cfg.eval.prompt_control decides)")
    if a.control_only and a.no_control:
        raise SystemExit("--control-only and --no-control contradict each other")
    if a.adapter and not a.eval_only:
        raise SystemExit("--adapter is eval-only (training warm-starts only from cfg.init_adapter)")
    if cfg.system_variant != "standard" and not a.eval_only:
        raise SystemExit("system_variant != standard is a prompt-only control: use --eval-only, never train with it")
    adapter = resolve_adapter(a.adapter, a.seed) if a.adapter else None
    if a.adapter and adapter is not None:
        acfg = check_adapter_dir(adapter)    # fail before the model loads
        lp = acfg["lora_parameters"]
        if lp["rank"] != cfg.grpo.rank or float(lp.get("scale", -1)) != float(cfg.grpo.lora_scale):
            raise SystemExit(f"adapter rank/scale {lp['rank']}/{lp.get('scale')} != config grpo.rank/lora_scale "
                             f"{cfg.grpo.rank}/{cfg.grpo.lora_scale}")
    out = Path(a.out_dir) if (a.out_dir and a.eval_only) else Path(cfg.out_dir) / f"seed{a.seed}"
    if not a.eval_only and not a.overwrite and out.exists() and existing_run_artifacts(out):
        raise SystemExit(f"{out} already holds {existing_run_artifacts(out)[:4]}...: there is no training resume; "
                         "use a fresh out_dir or --overwrite")
    if (a.eval_only and not a.out_dir and not a.control_only and (out / "selection.json").exists()
            and (adapter is None or Path(adapter).resolve() != (out / "selected").resolve())):
        raise SystemExit(f"{out} is a training run dir: eval-only there is allowed only for its own selected/ adapter "
                         "(otherwise stale eval_*.json from another adapter would mix); pass --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(cfg.to_dict(), open(out / ("config_eval.json" if a.eval_only else "config.json"), "w"), indent=1)

    import mlx.core as mx
    mx.set_cache_limit(2 * 1024 ** 3)
    std, arm = make_arms(cfg)
    exclude = V.eval_questions()
    tr = _Trainer(arm, std, out, cfg, a.seed, exclude)
    if a.eval_only:
        tr.eval_only(adapter, control=a.control or a.control_only or cfg.eval.prompt_control, main=not a.control_only,
                     resume=not a.no_resume)
    else:
        tr.run(resume=not a.no_resume)


class _Trainer:
    def __init__(self, arm, std_arm, out, cfg, seed, exclude):
        from . import grpo as G
        g = cfg.grpo
        self.cfg, self.out, self.seed, self.std_arm = cfg, out, seed, std_arm

        class T2(G.GRPOTrainer):
            def rollout(s, problems):
                samples, gen_t, pc = super().rollout(problems)
                for x in samples:
                    x["raw"] = _raw(arm, s.tok, x["comp"])
                s._problems = problems
                return samples, gen_t, pc

            def advantages(s, samples, n_prob):
                res, log = process_samples(s._problems, samples, cfg.reward, getattr(arm, "off", 1 << 60),
                                           dict(std_floor=g.std_floor, min_range=g.min_adv_range))
                s.sampler.update(res)
                log.update(step=s.step_i + 1, sampler=s.sampler.summary())
                with open(Path(out) / "v2_log.jsonl", "a") as f:
                    f.write(json.dumps(log) + "\n")
                for x in samples:
                    x["text"] = x.pop("raw")[-200:]
        self.tr = T2(arm, out, lr=g.lr, rank=g.rank, lora_scale=g.lora_scale, group_size=g.group_size,
                     prompts_per_step=g.prompts_per_step, temp=g.temp, max_new_tokens=g.max_new_tokens,
                     micro_batch=g.micro_batch, kl_coef=g.kl_coef, grad_clip=g.grad_clip, seed=seed,
                     adapter_path=cfg.init_adapter, rollout_chunk=g.rollout_chunk)
        mix = V.TaskMixture(cfg.mixture.spec(), exclude)
        self.tr.sampler = (SM.AdaptiveSampler(mix, g.group_size, cfg.sampler, seed) if cfg.sampler.adaptive
                           else V.StaticSampler(mix, seed))
        if not cfg.sampler.adaptive:
            self.tr.sampler.cfg = cfg.sampler

    # ---------------------------------------------------------------- evaluation helpers
    def _eval(self, suites, max_tokens=None, arm=None):
        tr = self.tr
        return {n: run_suite(arm or tr.arm, tr.model, tr.tok, ps, max_tokens or self.cfg.guard.max_tokens,
                             self.cfg.eval.batch_size, tr.params_base, tr.base_cache, self.cfg.reward)
                for n, ps in suites.items()}

    def _meta(self, adapter_dir, step=None):
        cfg = self.cfg
        return dict(adapter=adapter_id(adapter_dir), adapter_step=step, adapter_dir=None if adapter_dir is None else str(adapter_dir),
                    max_tokens=cfg.eval.max_tokens, arm=cfg.arm, **self._cond(),
                    system_hint=cfg.eval.control_hint if cfg.system_variant == "composition_hint" else None)

    def _cond(self):
        """Everything besides adapter/prompt that changes the stored rows: reward config (defines `correct`), batch size, model."""
        import hashlib
        return dict(reward_sha=hashlib.sha1(json.dumps(asdict(self.cfg.reward), sort_keys=True).encode()).hexdigest()[:16],
                    batch_size=self.cfg.eval.batch_size, model=str(getattr(getattr(self, "std_arm", None), "path", None)))

    def eval_suites(self, adapter_dir, step=None, resume=True):
        """Full cfg.eval.suites with the weights currently in the model (the caller loaded `adapter_dir`)."""
        cfg = self.cfg
        suites = get_suites(cfg, cfg.eval.suites)
        res = run_eval_suites(self.out, suites, lambda n, ps: self._eval({n: ps}, cfg.eval.max_tokens)[n],
                              self._meta(adapter_dir, step), control=False, resume=resume)
        _atomic_json(Path(self.out) / "eval_final.json", res)   # same {suite: rows} format as before
        return res

    def eval_control(self, resume=True):
        """Prompt-only no-RL control: the same suites on the pre-RL model (LoRA scale 0, whatever is loaded) with the
        composition hint appended to the system prompt. Files: eval_control_<suite>.json."""
        from . import grpo as G
        cfg = self.cfg
        carm = self.std_arm.hinted(cfg.eval.control_hint)
        suites = get_suites(cfg, cfg.eval.suites)
        meta = dict(adapter="pre_rl", adapter_step=0, adapter_dir=None, max_tokens=cfg.eval.max_tokens, arm=cfg.arm,
                    system_hint=cfg.eval.control_hint, **self._cond())

        def fn(n, ps):
            with G.lora_disabled(self.tr.model):
                return self._eval({n: ps}, cfg.eval.max_tokens, arm=carm)[n]
        return run_eval_suites(self.out, suites, fn, meta, control=True, resume=resume)

    def eval_only(self, adapter_dir, control=False, main=True, resume=True):
        self.tr.model.eval()
        if main:
            if adapter_dir is not None:
                load_adapter_checked(self.tr.model, adapter_dir)
            step = None
            if adapter_dir is not None and (Path(adapter_dir) / "SELECTED.json").is_file():
                step = json.load(open(Path(adapter_dir) / "SELECTED.json")).get("step")
            self.eval_suites(adapter_dir if adapter_dir is not None else self.cfg.init_adapter, step, resume)
        if control:
            self.eval_control(resume)

    # ---------------------------------------------------------------- training
    def run(self, resume=True):
        cfg, tr, out = self.cfg, self.tr, self.out
        gc = cfg.guard
        names = list(dict.fromkeys(gc.guard_suites + gc.val_suites))
        history = []
        t0 = time.time()
        tr.model.eval()
        # step 0 = reference. A fresh LoRA has zero delta (identical to the pre-RL model); it is saved as step_0 so
        # that "selected step 0" is a loadable adapter dir like every other selection.
        tr.save("step_0")
        check_adapter_dir(out / "step_0")         # a broken save format must fail now, not at publish time hours later
        check_adapter_matches_model(out / "step_0", _trainable_keys(tr.model))
        history.append(dict(step=0, suites=self._eval(get_suites(cfg, names, gc.lite_stride))))
        json.dump(history[-1], open(out / "guard_step0.json", "w"))

        def guard_eval():
            h = dict(step=tr.step_i, suites=self._eval(get_suites(cfg, names, gc.lite_stride)))
            history.append(h)
            json.dump(h, open(out / f"guard_step{tr.step_i}.json", "w"))
            return GD.should_stop(history, gc.guard_suites, gc.val_suites, gc.patience, abs_tol=gc.abs_tol,
                                  alpha=gc.alpha, min_flips=gc.min_flips, hard_abs=gc.hard_abs)

        while tr.step_i < cfg.grpo.steps:
            r = tr.step()
            print("[v2] step {step} reward {reward:.3f} acc {acc:.3f} tok {mean_gen_tokens:.0f} gen {t_gen:.0f}s "
                  "train {t_train:.0f}s".format(**r), flush=True)
            if should_save(tr.step_i, cfg.grpo.save_every, gc.eval_every):
                tr.save(f"step_{tr.step_i}")
            if tr.step_i % gc.eval_every == 0:
                stop, why = guard_eval()
                if stop:
                    print("[v2] early stop:", why, flush=True)
                    break
        if history[-1]["step"] != tr.step_i and gc.eval_at_end:   # last step is not an eval step: make it selectable
            tr.save(f"step_{tr.step_i}")
            guard_eval()
        tr.save()   # adapters/ = the final weights (NOT necessarily the selected ones)
        avail = realisable_steps(out, [h["step"] for h in history])
        step, rep = GD.select_checkpoint(history, gc.guard_suites, gc.val_suites, gc.min_gain, available=avail,
                                         abs_tol=gc.abs_tol, alpha=gc.alpha, min_flips=gc.min_flips, hard_abs=gc.hard_abs)
        json.dump(dict(selected_step=step, report=rep, wall_s=time.time() - t0), open(out / "selection.json", "w"), indent=1)
        sel = publish_selected(out, step, dict(selected_val=rep["selected_val"], baseline_val=rep["baseline_val"],
                                               init_adapter=cfg.init_adapter, seed=self.seed))
        print("[v2] selected step", step, rep["selected_val"], "->", sel, flush=True)
        if cfg.eval.after_training:
            load_adapter_checked(tr.model, sel)
            self.eval_suites(sel, step, resume)
            if cfg.eval.prompt_control:
                self.eval_control(resume)
            print("[v2] final eval done", flush=True)


if __name__ == "__main__":
    main()
