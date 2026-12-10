# Pre-registration: learning composite functions from the prompt

Written before the main run. Generators and scoring are in `qwenputer_mlx/icl.py`; the analysis is mechanical
(`qwenputer_mlx/report_icl.py`) and is not changed after seeing results (bug fixes only, recorded in the README).
Smoke tests used the DEV split (different templates and function names), never the TEST split.

## Question

The chip8 model can call exact add / sub / mul tools. Given a function it has never seen, defined (and perhaps
demonstrated) only in the prompt, does it compose the right tool calls, and how does each RL variant change that?

## Models (4, greedy, max_new 2500, identical problems for all)

| tag | weights |
|---|---|
| pre | chip8 base, LoRA scale 0 (pre-RL) |
| v1 | v1 RL adapter (`rl/runs/chip8/adapters`, add/sub/mul only) |
| curr | v2 curriculum RL, step 100 |
| singles | v2 singles-only RL, step 60 |

## Cells and n (TEST split; templates and names disjoint from DEV)

| cell | what | n |
|---|---|---|
| F1_k0 | "Define zorp(a, b) = (a + b) * b - a." then "Compute zorp(372, 41)." Fresh name and template per problem; 2 and 3 operations, 20/20; 2 or 3 arguments; 3-5 digit operands | 40 |
| F2_k2 / F2_k4 | the SAME 40 problems plus 2 / 4 plain-text worked examples of the same function with other numbers, intermediate steps written out (worded: `zorp(3, 4): 3 plus 4 = 7, 7 times 4 = 28, 28 minus 3 = 25. Answer: 25`) | 40 each |
| F2s_k4 (secondary) | the same as F2_k4 but the demo steps use symbols (`3 + 4 = 7`); see "Pilot finding" below. Not part of any decision rule | 40 |
| plain | the same 40 numbers as a direct expression, "Compute (372 + 41) * 41 - 372." (no function) | 40 |
| F3_k4 | induction: no definition, 4 input->output pairs of a hidden 2-op function, ask for a new input; 2-3 digit inputs; truth is well defined (every 2-op template consistent with the 4 pairs gives the same answer) | 30 |
| F4_k4 | distractor: a definition of T1 plus 4 worked examples of a DIFFERENT function T2 (same name, same number of operations and arguments). Truth = T1 (follow the definition); we also record whether the answer equals T2 | 30 |

Demos for k=2 are the first two of the k=4 demos. No number of the test question (arguments, answer) appears in any demo.

## Pilot finding that changed the demo format (DEV split, before the main run)

With symbolic demo steps (`9760 * 41175 = 401868000`, `3 + 4 = 7`) in the user message, the pre-RL model emitted
only chip tokens from the first position (2,500 chip tokens, no tool call) in 8 of 9 smoke generations; in first-token
probes over 24 DEV prompts (F2 k=2, F2 k=4, F4) 22 started with a chip token when the steps were symbolic and 0 of the
same 24 when the operators were spelled out (`plus`, `minus`, `times`). A prompt format that makes the
circuit run unprompted would swamp the question being asked, so the primary F2 and F4 demos are worded. The symbolic
variant is kept as one secondary cell (F2s_k4) so the artefact itself is reported. This is the only design change after
the first smoke test and was made before any TEST-split run.

## Metrics

* **correct** (primary): rewards_v2 strict correctness: final integer equals the truth, generation finished, and the answer is grounded in a tool response (a right answer without a matching tool result counts as ungrounded, not correct).
* plan completion: every required operation matched by a tool call (op + operands, commutative-aware; `rewards_v2.plan_fraction`), number of calls vs required, no-tool rate.
* answer class: correct_grounded / correct_ungrounded / wrong_copied_tool_result / wrong_ungrounded / no_answer.
* tokens, stall rate (cap hit, trailing `=`, call without response, repeated lines).

## Readouts and decision rules

Statistics: paired by problem id, exact two-sided sign test on discordant pairs. The primary family is the four
k=0 vs k=4 tests (one per model), alpha = 0.05 / 4 = 0.0125. Everything else is descriptive; uncorrected p-values are
shown and labelled exploratory. n = 40 means one problem is 2.5 points; 8-0 is the smallest
result reaching p < 0.0125 (7-0 gives 0.016; 10-1 gives 0.012).

1. **Does a demonstration help (k=0 vs k=2 vs k=4), per model.** Interesting: for at least one model, k=4 beats k=0
   with p < 0.0125 (which already needs a net gain of about 8 problems), and k=2 is not below k=0. Null: |net| <= 3 or p > 0.05 for all four models.
   Negative: k=4 worse than k=0 with p < 0.0125 (demos derail the model). A model with k=0 accuracy >= 90% is at
   ceiling: reported as "ceiling", not as a null.
2. **Does RL change ICL ability (each RL model vs pre).** Per cell, paired flips RL vs pre. Interesting: an RL model
   beats pre on F1_k0 (p < 0.0125) AND its gain k4-k0 differs from pre's by a paired-bootstrap 95% interval that
   excludes 0 (10,000 resamples, seed 0). If the RL model also beats pre on `plain`, the F1 gain is attributed to
   better composition, not better use of definitions: the readout is the 2x2 table plain vs F1_k0 per model
   (problems solved plain but failed with a definition = cost of reading a definition). Null: no RL model differs from
   pre on F1_k0 / F2_k4 at p < 0.05.
3. **Distractor control (F4).** Definition-match = answer equals T1(query); pattern-match = equals T2(query).
   "Reads the definition": definition-match >= 2x pattern-match and definition-match >= 50%. "Copies the pattern":
   pattern-match >= definition-match with pattern-match >= 25%. Otherwise inconclusive. Also reported: plan
   completion against T1's and T2's operations.
4. **Induction (F3, exploratory).** Interesting if any model gets >= 5/30 correct and grounded (chance with a free
   integer is ~0). 1-4/30: anecdotal, inspect the cases. 0: null.

## Predictions (stated in advance, not part of the decision rules)

curr >= pre on every defined-function cell; singles and v1 near their "one call then answer" behaviour, so low on all
2-3 op cells including `plain`; demos help pre more than curr (curr near ceiling); F4 answers mostly match the
definition for models that compose at all; F3 near zero.

## Declared limitations

Single training seed per variant; n = 40 / 30 per cell; one phrasing family and one symbolic notation; demos are text
solutions, not tool-call demos; greedy decoding only; the 7-8 digit gcd stall issue is irrelevant here (no gcd);
templates are drawn from a finite pool: 3,268 TEST templates that realise only 375 distinct functions (up to renaming of arguments: 110), and for the 2-op, 2-argument case only 18 functions (9 up to renaming), so the 30 F3 and F4 problems repeat functions with new names and numbers; the split between DEV and TEST is by function (a * b - b and b * a - b, or any renaming of arguments, are the same function and live on the same side). Operands 3-5 digits (2-3 for F3), so results do
not cover other number sizes or operations (div / mod / gcd definitions are not tested).
