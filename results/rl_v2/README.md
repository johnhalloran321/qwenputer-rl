# RL v2, first result: curriculum run, seed 0, step 100

Status: **single seed, no prompt-only control.** Nothing here can be called "emerged" under the pre-registered rule in `plans/rl_v2.md` (needs >= 2 seeds and a no-RL prompt-only control). Read it as a first look.

Files: `make_report.py` (the script that computes every number below from the JSON; CPU only, no model) and `tables.md` (its output). Run from `gh/`: `python results/rl_v2/make_report.py`.

## How the numbers were computed

Inputs (read-only): `runs/eval_curriculum_step100/seed0/eval_final.json` (trained, step 100) and `runs/eval_preRL_baseline/seed0/eval_final.json` (pre-RL, same frozen suites, standard prompt). `make_report.py` asserts that both files hold the same questions in the same order for each suite, then counts correct/n, paired flips (worse = right before and wrong now, better = the reverse), an exact two-sided sign test on the discordant pairs, mean `gen_tokens`, unfinished generations (`finished` false) and the `category` counts. I did not use `python -m qwenputer_mlx.report_v2`: it is a one-sided test, wants a control directory, and would refuse to call anything emerged with one seed and no control; I wanted plain two-sided paired numbers. No p-values are corrected for the 14 suites.

## Setup

* Chip8 merged model (circuit frozen), fresh masked LoRA rank 16, 100 GRPO steps, 4 prompts x 16 samples per step, lr 1e-5, temperature 1, `kl_coef` 0.02, 1800 max new tokens in training; final evals at 3000 tokens, greedy. Standard system prompt, same as the pre-RL baseline.
* Training mixture (`curriculum` preset): replay of add/sub/mul; div and gcd single ops; a gcd guard family using the phrasing "Compute gcd(a, b)."; symbolic 2-op chains `(a op b) op c` built from 24 of the 36 op pairs.
* Never trained, eval only: the other 12 op pairs, verbal and right-nested renderings, 3-op chains, parallel trees, word problems, derived ops (lcm, square-then-add). `mod` was deliberately left untrained.
* Wall time 28,370 s (selection.json).

## Headline table (n items, correct, paired flips vs pre-RL)

| suite | n | pre-RL | step 100 | worse | better | p (two-sided) |
|---|---|---|---|---|---|---|
| guard_arith_v1 (add/sub/mul) | 60 | 58 | 60 | 0 | 2 | 0.5 |
| guard_heldout_v1 (div/mod/gcd) | 280 | 231 | 270 | 0 | 39 | 4e-12 |
| guard_gcd_call ("Compute gcd(a, b)") | 36 | 35 | 35 | 0 | 0 | 1 |
| guard_phrasing | 60 | 50 | 60 | 0 | 10 | 0.002 |
| val_single | 60 | 51 | 58 | 0 | 7 | 0.016 |
| val_chain2 (trained pairs) | 48 | 31 | 48 | 0 | 17 | 2e-5 |
| watch_gcd_78 (7-8 digit gcd) | 20 | 12 | 12 | 0 | 0 | 1 |
| emerge_pairs (12 unseen op pairs) | 60 | 33 | 60 | 0 | 27 | 1.5e-8 |
| emerge_verbal | 48 | 45 | 48 | 0 | 3 | 0.25 |
| emerge_right | 48 | 24 | 32 | 7 | 15 | 0.13 |
| emerge_chain3 | 48 | 17 | 45 | 0 | 28 | 7e-9 |
| emerge_parallel | 36 | 20 | 31 | 0 | 11 | 0.001 |
| emerge_word | 48 | 11 | 17 | 2 | 8 | 0.11 |
| emerge_derived (lcm, sq+add) | 24 | 12 | 12 | 0 | 0 | 1 |

Mean generated tokens (pre -> step 100) fell on most suites (guard_heldout_v1 1205 -> 869, val_chain2 878 -> 645, emerge_chain3 1318 -> 787, emerge_word 1002 -> 347); unfinished generations went from 42 to 10 on guard_heldout_v1, 15 to 0 on emerge_pairs, 9 to 0 on emerge_chain3, 10 to 0 on emerge_word. Full columns in `tables.md`.

## What changed, what did not

* **Chains of trained and untrained pairs went from mostly broken to nearly solved.** emerge_pairs 33/60 -> 60/60 with zero worse items; emerge_chain3 17/48 -> 45/48. Pre-RL failures were `wrong_tool_or_args` and `partial_plan`; after RL none on those suites except 3 partial plans in chain3.
* **mod tool selection**, never trained: 52/91 -> 91/91 in guard_heldout_v1. The same jump the v1 adapter produced; I read it as call-the-matching-tool-and-copy, not modulo knowledge (the circuit does the arithmetic).
* **No gcd regression this time.** In guard_heldout_v1 gcd stays 81/91 (same as pre-RL), and the "Compute gcd(a, b)." phrasing is 27/29 before and after (v1 adapter: 27/29 -> 14/29).
* **Unchanged stalls.** All 10 gcd failures in guard_heldout_v1 are 7-8 digit stalls with no `<tool_response>`, the same 10 items before and after. watch_gcd_78 is 12/20 both times (8 unfinished). These look circuit-level; RL did not touch them.
* **Weak or mixed:** emerge_word 17/48 (11 -> 17, 8 better / 2 worse, p 0.11); step 100 has 19 `wrong_tool_or_args` against 13 before even though it finishes every item (mean 347 tokens). It converts all 6 of the mul>sub stories (0 -> 6) and is still 0/6 on five of the eight story pairs. emerge_right is 24 -> 32 with 7 worse: 4 involve gcd (gcd>add x2, add>gcd, div>gcd), 2 involve mod (mod>mod, mod>div) and 1 is sub>add; with n = 2 per pair this is anecdote. emerge_derived is 12/24 both: lcm 0/12 and sq_add 12/12 in both.
* **Ceilings:** emerge_verbal was 45/48 before RL, so it cannot show a gain; guard_arith_v1 58/60 likewise.

## Comparison with v1

In v1 (RL on add/sub/mul only, 8x8 samples, no KL term) the chip8 probe set (mixed2, paren, chain, word; 240 problems) fell from 132/240 (55%) before RL to 40/240 (17%) after (`results/probes/tables.md`); the `chain` family went 58/60 -> 17/60 and cap hits (2500 tokens) rose from 1 to 56 on the in-distribution half. So the v1 adapter degraded composition. In v2 the corresponding families (chains, pairs, parallel trees) go up with no worse items except emerge_right and emerge_word as above. Caveat: the v1 probe items and v2 suites are different item sets with different templates, and v2 trains on chains, so this is a comparison of outcomes, not a clean ablation of any one change (the curriculum, the 0.02 KL and the new reward all differ from v1).

## Caveats (please read)

1. **Single seed.** Under the plan's rule, `emerged` needs >= 2 seeds. I do not claim emergence.
2. **No prompt-only control was run for this run.** The pre-RL model was evaluated with the standard prompt only. A pre-RL model given a hint such as "call one tool per step and use each result in the next call" may already do much of this, so the gains may be tool-use-format learning rather than new composition. This is the most important missing comparison.
3. **Checkpoint selection.** `selection.json` says "selected step 25", but no step-25 checkpoint was saved (a bug, since fixed in the patched code). What I evaluated is the final step-100 adapter.
4. **Validation was tied** at 0.96875 at steps 25, 50, 75 and 100, and the early stop triggered because nothing improved after step 25. The remaining steps were probably wasted compute, so later runs should stop earlier. (Training-batch accuracy is noisy at 4 prompts per step; its 25-step window means in v2_log.jsonl were 0.72, 0.78, 0.80, 0.82.) The guard's own gcd_call check used an 1800-token cap and read 5/12 at every step, while the final eval at 3000 tokens reads 35/36, so that guard item is a budget effect, not a gcd failure.
5. **v1 held-out gcd is no longer held out.** gcd and the "Compute gcd(a, b)" phrasing are now trained. The guard_heldout_v1 name is historical; its div/mod/gcd numbers are no longer an untouched generalisation test (mod is still untrained).
6. **The 7-8 digit gcd stalls** (10 identical problems) are unchanged and look circuit-level.
7. **Small suites** (20 to 60 items, 12 pairs x 5 for emerge_pairs, 1 to 2 items per pair elsewhere); 14 suites, p-values uncorrected. Per-pair statements are anecdotes.
8. chip8 and plain differ (prompt, tools, size); no plain arm was run here.
9. The pre-RL baseline used the standard prompt; the same eval budget (3000 tokens) applies to both.

## What next

1. Prompt-only no-RL control (composition-hint prompt on the pre-RL model); implemented in the patched code, queued.
2. A second seed of the curriculum run.
3. Singles-only ablation (replay, single_new, gcd_guard only; no composition ever seen), queued. This is the clean emergence test.
4. Stop earlier (checkpoints are now saved at every guard eval) and look at emerge_word and gcd-involving right-nested items.
