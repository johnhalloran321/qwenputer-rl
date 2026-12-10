# Capability probe: compositional / mixed-operation arithmetic

Question: before designing more training, do the current models already have, lack, or partly have the ability
we might hope RL induces (several operations, correct order, correct composition)? Four runs, one probe set:
chip8 (merged circuit model) before / after the existing RL adapter, plain Qwen3.5-0.8B before / after its RL adapter.
All greedy, batch 20, single seed, one machine. Prompts are exactly the existing arms' prompts (chip8: NUDGE system
prompt + the six declared tools mul/add/sub/div/mod/gcd; plain: the neutral one-line prompt). Nothing in the existing
code was changed.

* Generators / extraction / reward / diagnosis: `qwenputer_mlx/probes.py`; tests: `tests/test_probes.py` (reward and
  extraction checked against hand-computed cases; the classifier is tested on synthetic traces).
* Probe set: 4 families x 2 levels x 30 = 240 problems per run, seed 777, identical for all runs.
  Levels: `in` = all operands exactly 2-6 digits (6 problems per digit length), `ext` = 7-9 digits (10 per length).
  * `mixed2`: `Compute a + b * c.`, `a * b + c`, `a * b - c` (standard precedence; `*` is written as `*`, not `\times`)
  * `paren`: `Compute (a + b) * c.`, `a * (b + c)`, `(a - b) * c`, `a * (b - c)`
  * `chain`: `Add a and b, then multiply by c, then subtract d.` 3-4 sequential ops, exactly one multiply
  * `word`: shop revenue `x*p + y*q`; boxes-minus-given-away; rows-times-trees-plus-more; tickets-minus-discount
  * `calc` (separate side run, chip8 only, 60 problems = the first 15 mixed2 + 15 paren expressions per level, **with the
    upstream `calc` tool additionally declared**). In the main probe calc is not declared; there it is only counted if called.
* All intermediate and final values are non-negative integers (so `sub` is always legal).
* Reward = exact match of the extracted final integer (`probes.extract_answer`: `\boxed{}` first, else last integer;
  commas stripped, `56.0` -> 56, non-integer decimal as last number -> no answer; chip8 uses the existing
  `ChipArm.reward_text`, i.e. text after the last `</tool_response>`, or the last tool response if nothing follows).
* Budget: chip8 max 2500 new tokens, plain 1024 (the earlier evals used 3000 / 768). Wall time: chip8 before 12 min,
  chip8 after 29 min (many runs to the cap), plain 4 min / 3 min.
* Per-problem JSON (`<run>.json`): full decoded text (`raw`, chip tokens removed), reward text, prediction, tool names,
  number of calls, per-call correctness of each tool response (recomputed from the call's own arguments), whether the
  generation hit the token cap, token counts, tool-name sequence vs the correct plan, category.
  Regenerate tables: `python results/probes/make_tables.py` (from `gh/`; also recomputes categories in the JSONs).
  Re-run everything: `results/probes/run_all.sh`. Full tables: `tables.md`.

## Accuracy (correct / 30 per cell)

| family | level | chip8 before | chip8 after RL | plain before | plain after RL |
|---|---|---|---|---|---|
| mixed2 | in | 15 | 0 | 11 | 5 |
| mixed2 | ext | 21 | 4 | 0 | 0 |
| paren | in | 8 | 0 | 16 | 6 |
| paren | ext | 6 | 0 | 0 | 0 |
| chain | in | 29 | 14 | 10 | 7 |
| chain | ext | 29 | 3 | 0 | 0 |
| word | in | 11 | 11 | 6 | 5 |
| word | ext | 13 | 8 | 0 | 0 |
| **all (240)** | | **132 (55%)** | **40 (17%)** | **43 (18%)** | **23 (10%)** |

Tokens per problem: chip8 567 -> 1270 after RL (102 of 240 hit the 2500 cap after RL vs 8 before); plain 560 -> 168.

## Why the models fail (mutually exclusive categories, 240 problems per run)

| category | chip8 before | chip8 after | plain before | plain after |
|---|---|---|---|---|
| correct | 132 | 40 | 43 | 23 |
| expression written inside a tool argument (`b = 67 * 35`) | 40 | 1 | - | - |
| wrong tool / wrong order (e.g. `add` where `mul` is needed) | 57 | 27 | - | - |
| tool response wrong (circuit output wrong for its args) | 3 | 0 | - | - |
| premature stop (first call(s) right, partial result reported as the answer) | 0 | 71 | - | - |
| stuck after the model writes `expr =` (cap hit, text ends with `=`) | 7 | 94 | 3 | 0 |
| other cap hit (non-terminating) | 1 | 7 | 69 | 6 |
| wrong answer, no tool (plain) | - | - | 125 | 211 |
| precedence error (answer equals left-to-right / ignore-parentheses value) | 0 | 0 | 0 | 0 |
| no tool call at all | 0 | 0 | - | - |
| every call right on legit numbers but composition wrong; answer lost after right tool result | 0 | 0 | - | - |

(The expression-in-argument flag overlaps other categories because categories are first-match; as a non-exclusive flag it
is set for 46/240 chip8-before problems (mixed2 20/60, paren 26/60) and 55/240 after RL, mostly then ending in the stuck state.)

chip8 tool use: >= 1 call in 239/240 (before) and 240/240 (after); **calc was never called, 0/240 in either main run and 0/120
when calc was declared in the prompt (side runs)**; mean calls 2.42 -> 1.57. Tool responses were correct for 531/581 calls
before, 314/371 after (I did not break down every wrong response beyond the expression-argument cases).
Given the right tool-name sequence and integer arguments the final answer was right in 100% of cases
(before: 36/36 mixed2, 14/14 paren, 57/57 chain, 15/15 word; after: 17/17 chain, 15/15 word), i.e. **once the tools are
called in the right order with integer arguments, composition and copying are not the problem**.

### What goes wrong, per run

* **chip8 before RL.** No precedence errors and no "never calls a tool". The failures are (a) passing a whole sub-expression
  as a tool argument (`add(24, "67 * 35")`; the circuit then returns something like 24+67 = 91 and the model reports it) in
  mixed2/paren, and (b) choosing the wrong operation or order, mostly substituting `add` for `mul` / `sub` in paren
  and word problems (same-count substitutions: mul->add 13, sub->add 11, sub->mul 7, add->mul 4; 22 more rows made extra calls).
  Chains (explicit stepwise language) are essentially solved: 58/60 with 3.6 calls each.
* **chip8 after RL.** Large regression on every family except word-in (equal). The adapter taught "one call, then answer":
  mean calls 1.0 on mixed2/paren, and (i) 94 generations end in `a + b * c =` and never terminate (the circuit's inline `=`
  mechanism fires on a 3-term expression; 2316 of ~2500 tokens are chip tokens; this looks like the same re-trigger as the `gcd(a, b) =`
  loop in `results/heldout/`, but I did not verify that), and (ii) 71 generations stop after the first correct call and report the partial result
  (chain 43, paren 24). The calc-declared side run behaves the same (6/60).
* **plain before RL.** Wrong answers, not tool problems: direct arithmetic degrades with digit length (21/24 at 2 digits pooled,
  6/24 at 4, 0 at 6+); 72 generations hit the cap (long-hand working). Precedence is not the issue (0 matches of the wrong-order value).
* **plain after RL.** Brevity (168 tokens) trades away the working-out: 211 plain wrong answers, accuracy 43 -> 23.

## Per-family verdict (capability gap / reward signal for RL)

| family | chip8 before | verdict |
|---|---|---|
| mixed2 | 36/60 (60%) | partial, **has headroom with a nonzero baseline**: gap is tool-argument discipline (expression in an arg) + op substitution; no precedence problem |
| paren | 14/60 (23%) | partial, **largest gap with nonzero baseline** (parenthesised sub-expression passed as an argument 26/60; wrong op 19/60) |
| chain | 58/60 (97%) | already solved before RL; use as a regression guard (RL took it to 17/60) |
| word | 24/60 (40%) | partial, headroom with nonzero baseline; wrong-operation errors dominate (e.g. a ticket discount was added instead of subtracted) |
| calc | 0 calls / 0 of 360 | no signal: never called even when declared; not an RL candidate without SFT; this checkpoint's circuit support for calc was not verified |

| family | plain before (in / ext) | verdict |
|---|---|---|
| all four | 43/120 (36%) / **0/120** | `in`: partial signal (mixed2 37%, paren 53%, chain 33%, word 20%); `ext` (7-9 digits): zero reward everywhere, nothing for RL to latch onto (no tool, direct 7-9 digit multiplication) |

Length: chip8 shows no in-range vs extrapolation gap (63/120 vs 69/120 before): digit length is not the issue for the circuit model; the
issue is composition format. For plain the gap is total (43/120 vs 0/120).

## Caveats

* n = 30 per family-level cell (a 95% interval on a cell is roughly +/-17 points); 60 per family; one seed; greedy only. Rollouts at
  temperature 1.0 would give different (probably more diverse) success rates; baseline numbers here are for the greedy policy.
* Generator limitation: in `word` problems the subtrahend (pencils given away, ticket discount) is drawn up to the full product,
  so it can have far more digits than the `nd` label (11/30 `in` word problems have a given number of >6 digits; 15/30 `ext` have >9).
  Treat `word` in/ext as a mixed-difficulty set, not a clean length ladder.
* `*` rather than `\times` is used in questions (the RL training prompts used `\times`); the inline-`=` stall may be sensitive to this.
* The failure categories are heuristics on the decoded text (first-match order in `probes.classify`); "wrong tool / order" means the
  tool-name sequence differs from the canonical plan (a different but valid order would be flagged; I saw no such case in the samples I read).
* Model dir used for chip8: `models/Qwen3.5-0.8B-chip8-mlx` with the adapter from `rl/runs/chip8/adapters`; plain: `models/Qwen3.5-0.8B` +
  `rl/runs/base/adapters`. The token cap differs from earlier evals (2500 vs 3000 chip8, 1024 vs 768 plain); chip8 stalls would not be rescued by more tokens.
* calc: declared via the upstream `CALC_TOOL` appended to the six tools (a separate run, since the main probe must keep the existing prompt);
  zero calls could also mean this checkpoint was never trained to emit calc calls.
