# RL v2: fix the gcd regression, then test for emergent composition

Status: design + CPU-tested code. Nothing has been trained and no model was loaded. Everything below that says
"estimate" is extrapolated from the v1 logs (`results/chip8_train_log.jsonl`, `RESULTS.md`), not measured on v2.

## 0. What v1 told us, and what v2 must do about it

| v1 observation | consequence for v2 |
|---|---|
| All pre-RL chip8 errors on div/mod/gcd were wrong-tool (mod 52 -> 91/91 after RL) | tool *selection* is cheap to fix; do not count it as emergence. Report plan-level (which tools, which operands) separately from answer accuracy. |
| RL taught no new op | the circuit does the arithmetic. The only thing RL can add is *when/how to call and chain* tools. So the emergence question is about composition of calls. |
| `Compute gcd(a, b)` 27/29 -> 14/29: tool returns right value, model then writes `gcd(a, b) =` and runs to the 3000-token cap | v1 reward (last integer of text) cannot see this: it extracts the operand `7182`. v2 reward treats a trailing `=` as "no final answer", adds a stall penalty and a termination bonus, and the phrasing becomes a training task and a frozen guard. |
| 10 gcd problems of 7-8 digits stall in both runs (call emitted, no response) | circuit-side; not trained (train digits <= 6), tracked as `watch_gcd_78`, never used as a pass/fail guard. |
| Late steps all-correct => no gradient, ~47 s rollout wasted per step | adaptive sampler (section 4), G = 16, advantage floor, shaped reward so all-correct groups still differ in termination/length. |
| 100 steps, one seed | >= 2 seeds, 300 steps cap with early stop, paired statistics on frozen items. |

## 1. Files (all new; no existing file modified)

| file | role | tested on CPU |
|---|---|---|
| `qwenputer_mlx/tasks_v2.py` | generators, composition split, mixtures, frozen suites + manifest hash | yes (`tests/test_tasks_v2.py`) |
| `qwenputer_mlx/rewards_v2.py` | shaped reward, stall detection, trace classifier, group advantages | yes (`tests/test_rewards_v2.py`) |
| `qwenputer_mlx/sampler_v2.py` | difficulty-adaptive, family-floored sampler | yes (`tests/test_sampler_v2.py`) |
| `qwenputer_mlx/guard_v2.py` | paired sign test, regression check, checkpoint selection, early stop, emergence verdict | yes (`tests/test_guard_config_v2.py`) |
| `qwenputer_mlx/config_v2.py` + `configs/rl_v2_*.json` | strict config schema (JSON, YAML optional) and 4 shipped configs | yes |
| `configs/suites_manifest_v2.json` | pre-registration: sha256 of every frozen eval suite | test fails if a suite changes |
| `qwenputer_mlx/train_v2.py` | GRPOTrainer subclass + guard loop + CLI | **only py_compile + the `process_samples` seam**; needs the smoke test (section 11) |

`train_v2.py` needs **no change to `grpo.py` / `run_arm.py`**: it subclasses `GRPOTrainer`, overrides `rollout`
(post-processes `super().rollout()` samples: raw text -> v2 reward) and `advantages` (v2 reward + group advantages +
sampler update), and replaces `trainer.sampler` (v1 calls `self.sampler.sample(self.P)`). Dependencies on v1 internals
that would break the subclass if changed: `rollout()` returns `(samples, gen_t, pc)` with `comp/finished/pi` keys,
`advantages(samples, n_prob)`, `step()` reads `s["reward"]`, `s["correct"]`, `s["adv"]`, `train_step` skips `adv == 0`.

Optional upstream diffs (not required): none are needed for correctness. Two nice-to-haves if you later edit `grpo.py`:
(a) replace `a = (r - r.mean()) / (r.std() + 1e-4)` by `rewards_v2.group_advantages` (the override does this already);
(b) have `step()` call `self.sampler.update(...)` itself so the override of `advantages` is not abused for it.

## 2. Task mixture

Operand lengths are the digit count of the leaf operands.

### Train families (the only ones a `TaskMixture` will accept)

| family | content | digits | base weight (curriculum) |
|---|---|---|---|
| `replay` | add/sub/mul exactly as v1 (`tasks.make_problem`, same prompts) | 2-6 | 0.25 |
| `single_new` | div/mod/gcd, two *train* phrasings each (e.g. "Compute gcd(a, b).", "What is the remainder when a is divided by b?") | 2-6 | 0.20 |
| `gcd_guard` | **only** "Compute gcd({a}, {b})." (the v1 regression phrase) | 2-6 | 0.10 |
| `chain2` | symbolic left-nested `(a op1 b) op2 c`, only op pairs in `TRAIN_PAIRS` (24 of 36), e.g. `Compute (84 + 16) \times 3.` | 2-4 | ramps 0.15 -> 0.45 over steps 0-60 |

Chain generation is exact: every intermediate is valid (sub non-negative, div exact, mod b >= 2 and a > b, gcd >= 1),
answers are never equal to an operand or intermediate (hack guard), 1 <= answer <= 1e13, intermediates <= 1e10.
`plan` = the concrete tool calls a correct solution makes; the reward matches against it.

### Held-out (eval-only; `MixtureSpec.validate` raises if one is requested for training)

The split is on a *unit* = `style:shape:ops | phrasing`. The invariant tested on 10^4 train samples
(`test_train_never_emits_heldout_units`): no emergence-suite unit or composition appears in training, no frozen-suite
question is ever generated for training.

| suite (frozen, n) | what is new vs training | what it isolates |
|---|---|---|
| `emerge_pairs` (60) | 12 op pairs never seen (`(i+j) % 3 == 0` on op index: e.g. sub>mul, mul>sub, div>add, mul>mod, gcd>sub); same symbolic template and shape | combination novelty only (each op was seen in each position in >= 3 train pairs, tested) |
| `emerge_verbal` (48) | *train* pairs, but "First add a and b, then multiply the result by c. What is the final result?" | phrasing/format novelty, same compositions |
| `emerge_right` (48) | *train* pairs, right-nested `c op (a op b)` | structure novelty |
| `emerge_chain3` (48) | 3-op chains `((a op1 b) op2 c) op3 d` whose two bigrams are both train pairs; triple never trained | length/depth generalisation |
| `emerge_parallel` (36) | `(a op b) op (c op d)` | tree shape |
| `emerge_word` (48) | 8 two-step stories; 4 of 8 pairs are train pairs, 4 held out (`pair_in_train` flag per row) | natural-language mapping to a plan |
| `emerge_derived` (24) | lcm(a, b) (= mul, gcd, div) and "square of a, then add b" | operations that are not tools but need several |

Guards / validation (frozen): `guard_arith_v1` (first 15 of the v1 eval problems at 2/4/6/8 digits, same seed 1234),
`guard_heldout_v1` (the whole v1 div/mod/gcd set, 280; no longer "held out", now the regression guard), `guard_gcd_call` (36
x "Compute gcd(a, b)." 2-6 digits), `guard_phrasing` (60: alternative phrasings of all six ops, never trained),
`val_single`, `val_chain2` (in-distribution, fresh seeds; used for checkpoint selection), `watch_gcd_78` (20, informational).
Total about 880 problems (about 310 emergence). Pre-registration: `configs/suites_manifest_v2.json` holds sha256 + n per
suite; `test_manifest_preregistered` fails if generation code changes a suite. Commit this file before the first run.

Presets: `curriculum` (main) and `singles_only` (replay/single_new/gcd_guard only; **the clean emergence test**, because the
model never sees a composition and all `emerge_*` and `val_chain2` are then zero-shot).

Known infeasible combos are dropped silently by the suite builder (e.g. gcd>div>gcd at 3 digits collapses); chain
operands above 5 digits overflow the 1e10 intermediate cap for mul>x (not used).

## 3. Reward (rewards_v2.py)

Input: raw decoded text with tool markup and without chip tokens (what `heldout.run_eval` already captures), `finished`,
token counts, `n_chip_tokens`. Defaults (`RewardCfg`):

```
total = 1.0  * [final == truth AND finished AND grounded]
      + 0.1  * [that, i.e. clean termination, only paid with a grounded correct answer]
      + 0.2  * (0.5 * frac_of_planned_calls_made + 0.5 * [a tool response == truth])
      - 0.2  * length_over(tail after last </tool_response>, free 120 chars .. 600 chars)  (only when correct)
      - 0.3  * [stall: hit cap | tail ends in '=' | call without response | a line repeated >= 3 times]
      - 0.5  * [wrong answer AND no tool call although the problem needs one]
      - 0.1/extra call beyond plan+1, capped at 0.3
grounded: no tool needed (single op with < 3 digits) or some tool response == truth.
ungrounded correct answer (right number, no tool result behind it): reward capped at 0.3.
```

Why these choices
* **Loop fix.** `final` is `None` when the tail ends in `=`. On the observed string
  `<tool_response>14</tool_response><think></think>gcd(3262, 7182) =` v1 extracted 7182; v2 gives final None, stall flag,
  total = 0.2 - 0.3 = -0.1, versus 1.3 for the clean answer, so a group containing both has a large advantage gap. All 13
  v1 loops and 10 no-response stalls in `results/heldout/chip8_after.json` are replayed in
  `test_real_rows_from_heldout_json` (13 `post_tool_loop`, 10 `stall_no_response`, 68 correct, none misclassified).
* **Reward hacking.** (1) answering without computing: capped at 0.3 for >= 3 digits and for every chain; (2) a dummy tool
  call then the right number from memory: not grounded unless a tool response equals the truth; (3) typing the
  `<tool_response>` oneself: `n_chip_tokens < #responses` => `fake_response`, tool credit 0 and correct capped (needs the
  smoke test to confirm that response contents really come from chip tokens, see 11); (4) farming `w_finish`: paid only with
  a correct grounded answer; (5) call spam: extra-call penalty; (6) answer equals an operand: excluded at generation;
  (7) enormous digit strings in tool arguments: parser limited to 30 digits (a 6000-digit run would crash `int()`).
* **Monotonicity** is tested as a strict chain: best > verbose-correct > correct-no-tool > tool-right-but-misreported >
  wrong-tool-finished > loop-with-right-tool > wrong-no-tool > unfinished-no-tool, and for chains full > half-plan > loop >
  no-tool. Length penalty is non-increasing in length and zero for wrong answers (brevity is never worth more than being right).
* **Plain arm** (`has_tools=false`): correct 1.0 + finish 0.1 - length over 200..700 generated tokens (up to 0.2) - 0.3 if not finished.
* `group_advantages`: groups whose reward range is < 0.05 get zero advantage and the std is floored at 0.1 (v1 used
  `std + 1e-4`, which would blow up a +-0.01 length jitter into unit-variance advantages now that rewards are shaped).

## 4. Zero-variance groups: difficulty-adaptive sampling (sampler_v2.py)

A group of G samples with success rate p carries signal with probability `s(p) = 1 - p^G - (1-p)^G`: for p = 0.9, G = 8:
0.57, G = 16: 0.81. Sampler:
1. decayed per-bucket (successes, trials) statistics, bucket = family|key|digits, shrunk toward the family mean (prior strength 4);
2. family mass = floor + (1 - sum floors) * normalised `base_weight * (family_signal + 0.05)`; floors `replay 0.10`, `gcd_guard 0.08`
   so a saturated guard family can shrink but never disappears (replay prevents forgetting; the guard keeps the regressed phrase alive);
3. inside a family, bucket weight proportional to `s(p_hat) + 0.05` (exploration floor so saturated or hopeless buckets come back);
4. per-step quotas by largest remainder, so each step spans the families.
Simulated check (`test_signal_gain_in_simulation`): with replay/single at p = 0.95 and chains at 0.5 the adaptive sampler yields
more than 0.1 absolute more groups with gradient than the static mixture. Sampler state is serialisable (`state_dict`) for resume.
Additional levers: G = 16 (fewer all-equal groups than 8), shaped reward (all-correct groups can still differ in tail length/termination).
Not implemented (costs rollouts): DAPO-style dynamic filtering and refilling; add only if `frac_groups_adv` stays < 0.5 in the pilot.

## 5. GRPO settings (configs/rl_v2_chip8_curriculum.json)

| setting | v1 | v2 main | reason |
|---|---|---|---|
| init | fresh LoRA on pre-RL model | same (`init_adapter: null`) | independent of the v1 adapter that carries the regression; v1 adapter is a separate baseline |
| steps | 100 | up to 300, early stop | saturation at ~step 30 in v1; chains and adaptive sampling need longer |
| G x P | 8 x 4 | 16 x 4 (pilot: 8 x 8) | more samples per prompt = fewer dead groups; same 64 seqs as the 8x8 timing |
| lr / LoRA | 1e-5, r 16, scale 4 | unchanged | no collapse in v1; do not change two things at once |
| KL | 0 | k3 vs LoRA-off ref, coef 0.02 | cheap (train phase is 2.5 s of ~50 s), second anchor against drift; keep 0 in the pilot's arm B' if you want to measure its effect |
| max_new_tokens | 1500 | 1800 | two tool calls ~ 2x the single-op ~500 tokens |
| micro-batch / chunk | 2 / 32 | 2 / 32 | v1 peak 11.1 GB at chunk 32; do not raise on a 16 GB machine |
| seeds | 1 | {0, 1} (3 if budget) | claims need replication |
| temperature | 1.0 | 1.0 | |

## 6. Regression guard and checkpoint selection (guard_v2.py + train_v2.py)

* Step 0 (pre-RL, zero LoRA delta) is evaluated on the frozen "lite" subsets (every 3rd item) and is the reference.
  Every 40 steps: re-run the same items. Checkpoints saved every 20.
* Comparison is paired on identical items: b = right before/wrong now, c = wrong before/right now, one-sided exact sign test.
  `regress` = (b - c >= 3) and p < 0.05 and drop >= 5 points; `hard` = drop >= 15 points and p < 0.01.
  The v1 failure (27/29 -> 14/29: b = 13, c = 0, p = 1.2e-4) is `hard` (tested).
* Selection: among checkpoints with no guard suite in `regress/hard`, take the highest macro accuracy over `val_single` + `val_chain2`
  (in-distribution only; **never the emergence suites**, so the headline is not selected on). A checkpoint must beat step 0 by
  >= 2 points else step 0 is returned (= "RL did not help").
* Early stop: any `hard` violation, or no val improvement for 3 checks; selection then rolls back to the last eligible checkpoint.
* Guard suites: `guard_arith_v1`, `guard_heldout_v1`, `guard_gcd_call`, `guard_phrasing`; plus the probe sets from
  `results/probes/` via `guard.external_suites: {name: path.json}` (a JSON list of problems with `question, answer, digits, op`;
  add the names to `guard_suites` or `val_suites` as appropriate). I did not touch probes.py; check its output format fits.
* Anchoring: replay share (>= 0.10 floor + 0.25 base), KL coef 0.02. If the guard still trips: raise replay floor to 0.2 and KL to 0.05
  before touching lr.

## 7. Evaluation protocol: emergence vs prompt effect vs tool-selection fix

Run everything with greedy decoding, max 3000 tokens, same frozen suites, per seed.

Conditions (all on the same items):
1. **B0**: pre-RL chip8, standard prompt (step 0). 
2. **B-prompt**: pre-RL chip8 with the composition-hint system prompt (`system_variant: composition_hint`: NUDGE + "call the tool for one step at a time, use each result in the next call"). This is the *no-RL prompt-only control*: if the hint alone fixes chains, "emergence" is a prompt effect.
3. **R-curr** (seeds 0, 1): RL with the `curriculum` mixture, selected checkpoint, standard prompt.
4. **R-single** (>= 1 seed): RL with `singles_only`; the pure-emergence test (no chain ever seen).
5. **R-v1**: the existing v1 adapter (to show the regression is fixed: `guard_gcd_call`, `guard_heldout_v1`).
6. Optional: R-curr evaluated with the hint prompt (does RL stack with prompting?).

Reporting (per family, never pooled): accuracy before/after/control with paired counts (b, c) and the sign-test p; per-category
counts from `rewards_v2.classify` (`correct, ungrounded_correct, no_tool_call, wrong_tool_or_args, partial_plan, post_tool_loop,
stall_no_response, answer_lost, wrong_final, fake_response`); mean `frac_plan`; accuracy by digits and by `pair_in_train` for word problems.

Pre-registered decision rule (`guard_v2.emergence_verdict`, effect size and alpha in `EvalCfg`): a family counts as *emerged*
iff for **every** seed R beats B0 by >= 15 points with p < 0.01 **and** beats B-prompt by >= 15 points with p < 0.01.
Interpretation grid:
* `val_chain2` up, `emerge_pairs` up equally -> compositional generalisation across op pairs.
* `val_chain2` up, `emerge_pairs` flat -> memorised pairs, not composition (what R-curr alone could show).
* `emerge_verbal` / `emerge_right` up but `emerge_pairs` flat -> format/shape transfer only.
* gain in accuracy with no gain in `frac_plan` -> suspicious (answers without correct calls; inspect `ungrounded_correct`).
* gain in `frac_plan` with no gain in accuracy -> right calls, lost answer (the termination failure again).
* R-single up on `emerge_*` -> composition emerged from single-op RL (the strong claim); R-single flat but R-curr up -> curriculum, not emergence.
* B-prompt already high -> the ability is latent and a prompt unlocks it: report as prompt effect.
Gate (before spending GPU on RL): the probes agent's results decide which families can headline. A family where B0 or B-prompt
is already >= 80% cannot show emergence (ceiling) and is reported as a guard; one at ~0% for both is a legitimate target only if
the tool-call format for chains is expressible (check one hand-written trace). Fix the headline families before the first run and
write them next to the manifest.
Power: n = 48 per family, a 15-point gain with discordance mostly one-sided is detectable at p < 0.01 only if >= ~9 net flips with
almost no reverse flips (sign test); small effects will not be resolved: that is why the effect threshold is 15 points. Use two seeds as two
independent replications, not as a pooled sample. Bootstrap CIs over items are a reporting nicety, not the decision rule.

## 8. Compute budget on the 16 GB M2 (estimates, not measurements)

v1 reference: chip8 ~50 s/step at 8x8 (gen ~47 s, train ~2.5 s), peak 11.1 GB gen at chunk 32; eval ~1.4 s/problem batched.
Chains roughly double generated tokens (two calls, ~500 tokens each incl. chip tokens) and generation time is set by the longest
sequence per chunk, so assume 70-100 s/step (use 80). Loops at the 1800 cap make early steps slower; they should disappear.

| item | estimate |
|---|---|
| smoke test (2 steps, 2x4, 8-problem guard, 2 suites) | 10-15 min incl. model load and BIOS prefill |
| **pilot** (1 seed, 40 steps, 8x8, lite guard every 10, 5 final suites) | 40 x 80 s = 53 min + 5 guard evals ~3 min each + final ~8 min = **~1.3-1.5 h** |
| step-0 full eval (B0) + prompt control (B-prompt) on all 880 + 310 | ~30 min + ~15 min |
| main run per seed (300 steps cap, 16x4, guard every 40 = 7 lite evals) | 300 x 80 s = 6.7 h + 7 x 5 min + final full eval ~40 min = **~8 h** (less with early stop) |
| main, 2 seeds | **~16 h** (+ 0.75 h baselines) |
| ablation R-single, 1 seed | ~8 h (shorter completions: maybe 5-6 h) |
| plain arm (config `rl_v2_plain_curriculum.json`), 2 seeds | 300 x ~10 s = 50 min + evals ~1 h each => ~4 h |
| everything | ~25 h chip8 + 4 h plain; run strictly one job at a time (RAM) |

Cheap pilot first: if after 40 steps `frac_groups_adv` < 0.4, or `guard_gcd_call` is not >= B0, or chains show 0% for all samples
(no reward signal), stop and revisit before the 16 h run (see 10). Plain-arm runs are 10x cheaper and are a good place to debug the
reward/sampler dynamics, although the plain arm has no tools so tool-specific terms are off.

## 9. Risks

1. **No chain signal**: if B0 solves 0/8 chain samples, groups are all-zero and nothing is learned; the shaped tool credit (0.2 * plan fraction) gives a gradient toward making the right calls even when the final answer is wrong, but only if the first call is sometimes right. The pilot measures this directly; fall-back is a 3-stage ramp starting with 1-digit second operands or the composition-hint prompt for rollouts only (then train and evaluate under the standard prompt).
2. **Chip-token mechanics unknown**: I assumed tool-response digits are produced by chip tokens (so `n_chip_tokens` can detect a typed fake response). If the response text is produced by the model, the guard is inert and `fake_response` never fires (harmless), but a hack is then possible; the smoke test prints a sample (section 11).
3. **Reward may over-penalise length** and push toward bare numbers; if `val` accuracy is fine this is harmless (the final-answer wording is irrelevant to the task), but check the eval transcripts.
4. **Selection bias**: val suites are in-distribution so a checkpoint that memorises train pairs wins; emergence suites are never used for selection but the *plan* (this file) should be frozen first.
5. **Circuit stalls at 7-8 digits** are not RL-fixable; they stay in `guard_heldout_v1` as flat items (b = c = 0).
6. **Training-time/eval-time mismatch**: eval uses greedy, training samples chip tokens greedily and text tokens at T = 1 (v1 behaviour kept).
7. **Memory**: 11.1 GB rollout peak at chunk 32 on a machine that reports 32 GB; on a true 16 GB Mac keep chunk 32 / micro-batch 2.
8. `train_v2.py` is untested on a model; `rollout` post-processing assumes `arm.stop_ids`/`off` as in v1.
9. A trained `gcd_guard` phrase means "Compute gcd(a, b)." is no longer a held-out phrasing; the held-out phrasing check is `guard_phrasing`.
10. Sampling statistics: bucket p-hats from ~60 prompts per 24-pair chain family at P = 4 are noisy; the shrinkage prior and 0.05 floor limit damage but the adaptive gain is modest early on.

## 10. Pilot go / no-go (read from `v2_log.jsonl` and `guard_step*.json`)

* `frac_groups_adv` mean over steps 10-40 >= 0.4 (v1 late: ~0). `flags.trailing_eq` and `flags.cap` fractions should fall.
* `family_acc.chain2` rising from its start; `guard_gcd_call` not worse than step 0 (paired test).
* `expected_signal` in the sampler summary tracks the measured `frac_groups_adv` within ~0.15 (sanity check of the model).
* Mean generated tokens not exploding (> 1500 means loops are still being sampled).

## 11. Smoke test to schedule when the GPU is free (not run)

```
cd gh
PYTHONPATH=. python -m qwenputer_mlx.train_v2 --config configs/rl_v2_pilot.json --seed 0 --smoke \
    --model-dir <models dir> [--upstream-dir ...]
```
Needs: chip8 checkpoint + upstream chipformer (same env vars as v1), ~12 GB free, GPU idle (probe agent finished).
Do first, CPU only: `python -m pytest tests -q --ignore=tests/test_model_smoke.py` (115 pass).
`--smoke` forces 2 steps, 2 prompts x 4 samples, guard every step on `guard_gcd_call` + `val_chain2` every 40th item (a few
problems), and an `eval_final` with those suites. Success criteria:
1. no exception from `process_samples`, `run_suite`, `GRPOTrainer.train_step` with the replaced sampler;
2. `runs/rl_v2_pilot/seed0/v2_log.jsonl` has 2 lines with `family_acc`, `flags`, `sampler.mass` summing to 1;
3. `guard_step0.json` rows have `category`, `frac_plan`, `raw_tail`; for ~5 rows eyeball that `raw_tail` has the format the
   reward expects (`<tool_response>` contents, `<think>` tags) and that `n_chip_tokens` is > 0 on tool rows (v1 eval rows have the field);
   if `n_chip_tokens` is absent, `fake_response` never triggers (fine) but note it;
4. `selection.json` written (with 2 steps it should select step 0);
5. time per step and peak memory printed; compare with 80 s / 11.1 GB planning numbers;
6. the step-0 reference equals the pre-RL behaviour: re-run `guard_gcd_call` rows against `results/heldout/chip8_before.json`
   categories ("Compute gcd" phrasing ~27/29 correct there).
Also verify once: a hand-written chained prompt, e.g. `Compute (84 + 16) \times 3.`, produces two tool calls under B0 (otherwise the
chain curriculum has no starting signal; decide on the fallback in 9.1).

## 12. Open decisions for the user

1. Is `div/mod/gcd` allowed in training? v2 trains them (needed for the regression guard and for pairs like gcd>sub), so the v1
   "zero-shot held-out ops" claim is retired; `guard_heldout_v1` stays as a guard. Alternative: keep one op (e.g. mod) fully untrained.
2. Main emergence claim: curriculum (R-curr) or singles-only (R-single)? Budget supports both at 2 + 1 seeds (~25 h).
3. Fresh LoRA vs continue from the v1 adapter (`init_adapter`)? Default fresh; continuing makes step 0 not equal to pre-RL (guard reference would be wrong, change it to the v1 adapter evaluation).
4. G x P: 16 x 4 (default) vs 12 x 6 vs 8 x 8 (v1-like); and KL 0.02 vs 0.
5. Which families headline: decide after the probes results (section 7 gate). Also whether to keep `emerge_derived` (lcm) which has several valid plans (plan fraction is then only approximate).
6. Prompt-only control wording (`HINT` in `train_v2.py`) and whether a few-shot variant is also wanted.
7. Whether the plain arm gets the same treatment (cheap; but no tools so only chains-in-the-head, expect near-zero chains).
8. How many seeds for the headline (2 minimum; a third costs ~8 h).
9. Max tokens 1800 in training vs 3000 in eval: OK? Stalls at 7-8 digits might resolve at larger budgets (untested in v1).
10. Probe output format: confirm `results/probes/*.json` can be loaded as a list of `{question, answer, digits, op}` dicts.
