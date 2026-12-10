# In-context learning of new composite functions (chip8 + RL variants)

Does the chip8 model learn from the PROMPT to compose exact tool calls for functions it has never seen, and how does each RL variant change that? Pre-registration: [`PREREG.md`](PREREG.md) (written before the run). Code: `qwenputer_mlx/icl.py`, `run_icl.py`, `report_icl.py`. Raw per-problem generations: `raw/<model>/<cell>.json`.

**Read the caveats at the bottom first**: single seed per variant, n = 30-40 per cell, one phrasing family, text demos.

## Verdicts by the pre-registered rules

* Readout 1 (primary, alpha = 0.0125): demos help significantly for: no model.
* Null by the PREREG definition (|net| <= 3 or p > 0.05 for every model not at ceiling).
* Readout 2, v2 curriculum (step 100): F1_k0 vs pre-RL: 4/40 -> 11/40 (p 0.0391); plain: 17/40 -> 29/40 (p 0.00183); gain difference +15.0 pts [+2.5, +27.5].
* Readout 2, v2 singles-only (step 60): F1_k0 vs pre-RL: 4/40 -> 0/40 (p 0.125); plain: 17/40 -> 2/40 (p 6.1e-05); gain difference +10.0 pts [+0.0, +22.5].
* Readout 2, v1 RL (add/sub/mul): F1_k0 vs pre-RL: 4/40 -> 1/40 (p 0.375); plain: 17/40 -> 0/40 (p 1.53e-05); gain difference +12.5 pts [+2.5, +22.5].

## Accuracy (strict: right final integer, finished, grounded in a tool response)

Wilson 95% interval in brackets. F1_k0, F2_k2, F2_k4 and plain are the same 40 function instances.

| cell | pre-RL | v2 curriculum (step 100) | v2 singles-only (step 60) | v1 RL (add/sub/mul) |
|---|---|---|---|---|
| F1 defined k=0 | 4/40 (10%) [4-23] | 11/40 (28%) [16-43] | 0/40 (0%) [0-9] | 1/40 (2%) [0-13] |
| F2 defined k=2 | 8/40 (20%) [10-35] | 18/40 (45%) [31-60] | 1/40 (2%) [0-13] | 5/40 (12%) [5-26] |
| F2 defined k=4 | 3/40 (8%) [3-20] | 16/40 (40%) [26-55] | 3/40 (8%) [3-20] | 5/40 (12%) [5-26] |
| F2s symbolic demos k=4 (secondary) | 0/40 (0%) [0-9] | 0/40 (0%) [0-9] | 0/40 (0%) [0-9] | 0/40 (0%) [0-9] |
| F3 induced k=4 | 0/30 (0%) [0-11] | 0/30 (0%) [0-11] | 0/30 (0%) [0-11] | 0/30 (0%) [0-11] |
| F4 distractor k=4 | 0/30 (0%) [0-11] | 4/30 (13%) [5-30] | 1/30 (3%) [1-17] | 0/30 (0%) [0-11] |
| plain arithmetic | 17/40 (42%) [29-58] | 29/40 (72%) [57-84] | 2/40 (5%) [1-17] | 0/40 (0%) [0-9] |

### By number of required operations

| cell | ops | pre-RL | v2 curriculum (step 100) | v2 singles-only (step 60) | v1 RL (add/sub/mul) |
|---|---|---|---|---|---|
| F1 defined k=0 | 2 | 3/20 (15%) | 9/20 (45%) | 0/20 (0%) | 1/20 (5%) |
| F1 defined k=0 | 3 | 1/20 (5%) | 2/20 (10%) | 0/20 (0%) | 0/20 (0%) |
| F2 defined k=2 | 2 | 7/20 (35%) | 10/20 (50%) | 1/20 (5%) | 5/20 (25%) |
| F2 defined k=2 | 3 | 1/20 (5%) | 8/20 (40%) | 0/20 (0%) | 0/20 (0%) |
| F2 defined k=4 | 2 | 3/20 (15%) | 9/20 (45%) | 2/20 (10%) | 5/20 (25%) |
| F2 defined k=4 | 3 | 0/20 (0%) | 7/20 (35%) | 1/20 (5%) | 0/20 (0%) |
| plain arithmetic | 2 | 10/20 (50%) | 14/20 (70%) | 1/20 (5%) | 0/20 (0%) |
| plain arithmetic | 3 | 7/20 (35%) | 15/20 (75%) | 1/20 (5%) | 0/20 (0%) |
| F4 distractor k=4 | 2 | 0/15 (0%) | 4/15 (27%) | 1/15 (7%) | 0/15 (0%) |
| F4 distractor k=4 | 3 | 0/15 (0%) | 0/15 (0%) | 0/15 (0%) | 0/15 (0%) |

## Readout 1: does a demonstration help? (paired, per model)

| comparison | from | to | better | worse | p (exact two-sided) |
|---|---|---|---|---|---|
| pre-RL: k0->k2 | 4/40 | 8/40 | 6 | 2 | 0.289 |
| pre-RL: k0->k4 (primary) | 4/40 | 3/40 | 1 | 2 | 1 |
| pre-RL: k2->k4 | 8/40 | 3/40 | 0 | 5 | 0.0625 |
| pre-RL: worded->symbolic demos k=4 (secondary) | 3/40 | 0/40 | 0 | 3 | 0.25 |
| v2 curriculum (step 100): k0->k2 | 11/40 | 18/40 | 9 | 2 | 0.0654 |
| v2 curriculum (step 100): k0->k4 (primary) | 11/40 | 16/40 | 7 | 2 | 0.18 |
| v2 curriculum (step 100): k2->k4 | 18/40 | 16/40 | 1 | 3 | 0.625 |
| v2 curriculum (step 100): worded->symbolic demos k=4 (secondary) | 16/40 | 0/40 | 0 | 16 | 3.05e-05 |
| v2 singles-only (step 60): k0->k2 | 0/40 | 1/40 | 1 | 0 | 1 |
| v2 singles-only (step 60): k0->k4 (primary) | 0/40 | 3/40 | 3 | 0 | 0.25 |
| v2 singles-only (step 60): k2->k4 | 1/40 | 3/40 | 2 | 0 | 0.5 |
| v2 singles-only (step 60): worded->symbolic demos k=4 (secondary) | 3/40 | 0/40 | 0 | 3 | 0.25 |
| v1 RL (add/sub/mul): k0->k2 | 1/40 | 5/40 | 4 | 0 | 0.125 |
| v1 RL (add/sub/mul): k0->k4 (primary) | 1/40 | 5/40 | 4 | 0 | 0.125 |
| v1 RL (add/sub/mul): k2->k4 | 5/40 | 5/40 | 0 | 0 | 1 |
| v1 RL (add/sub/mul): worded->symbolic demos k=4 (secondary) | 5/40 | 0/40 | 0 | 5 | 0.0625 |

## Readout 2: does RL change this ability? (paired vs pre-RL)

| comparison | from | to | better | worse | p (exact two-sided) |
|---|---|---|---|---|---|
| v2 curriculum (step 100) vs pre-RL: F1 defined k=0 | 4/40 | 11/40 | 8 | 1 | 0.0391 |
| v2 curriculum (step 100) vs pre-RL: F2 defined k=2 | 8/40 | 18/40 | 13 | 3 | 0.0213 |
| v2 curriculum (step 100) vs pre-RL: F2 defined k=4 | 3/40 | 16/40 | 13 | 0 | 0.000244 |
| v2 curriculum (step 100) vs pre-RL: F2s symbolic demos k=4 (secondary) | 0/40 | 0/40 | 0 | 0 | 1 |
| v2 curriculum (step 100) vs pre-RL: F3 induced k=4 | 0/30 | 0/30 | 0 | 0 | 1 |
| v2 curriculum (step 100) vs pre-RL: F4 distractor k=4 | 0/30 | 4/30 | 4 | 0 | 0.125 |
| v2 curriculum (step 100) vs pre-RL: plain arithmetic | 17/40 | 29/40 | 13 | 1 | 0.00183 |
| v2 singles-only (step 60) vs pre-RL: F1 defined k=0 | 4/40 | 0/40 | 0 | 4 | 0.125 |
| v2 singles-only (step 60) vs pre-RL: F2 defined k=2 | 8/40 | 1/40 | 0 | 7 | 0.0156 |
| v2 singles-only (step 60) vs pre-RL: F2 defined k=4 | 3/40 | 3/40 | 3 | 3 | 1 |
| v2 singles-only (step 60) vs pre-RL: F2s symbolic demos k=4 (secondary) | 0/40 | 0/40 | 0 | 0 | 1 |
| v2 singles-only (step 60) vs pre-RL: F3 induced k=4 | 0/30 | 0/30 | 0 | 0 | 1 |
| v2 singles-only (step 60) vs pre-RL: F4 distractor k=4 | 0/30 | 1/30 | 1 | 0 | 1 |
| v2 singles-only (step 60) vs pre-RL: plain arithmetic | 17/40 | 2/40 | 0 | 15 | 6.1e-05 |
| v1 RL (add/sub/mul) vs pre-RL: F1 defined k=0 | 4/40 | 1/40 | 1 | 4 | 0.375 |
| v1 RL (add/sub/mul) vs pre-RL: F2 defined k=2 | 8/40 | 5/40 | 0 | 3 | 0.25 |
| v1 RL (add/sub/mul) vs pre-RL: F2 defined k=4 | 3/40 | 5/40 | 2 | 0 | 0.5 |
| v1 RL (add/sub/mul) vs pre-RL: F2s symbolic demos k=4 (secondary) | 0/40 | 0/40 | 0 | 0 | 1 |
| v1 RL (add/sub/mul) vs pre-RL: F3 induced k=4 | 0/30 | 0/30 | 0 | 0 | 1 |
| v1 RL (add/sub/mul) vs pre-RL: F4 distractor k=4 | 0/30 | 0/30 | 0 | 0 | 1 |
| v1 RL (add/sub/mul) vs pre-RL: plain arithmetic | 17/40 | 0/40 | 0 | 17 | 1.53e-05 |

Gain (k=4 minus k=0 accuracy) difference vs pre-RL, paired bootstrap over problems (10,000 resamples, seed 0):

| model | gain pre-RL | gain model | difference [95% CI] |
|---|---|---|---|
| v2 curriculum (step 100) | -2.5 pts | +12.5 pts | +15.0 [+2.5, +27.5] pts |
| v2 singles-only (step 60) | -2.5 pts | +7.5 pts | +10.0 [+0.0, +22.5] pts |
| v1 RL (add/sub/mul) | -2.5 pts | +10.0 pts | +12.5 [+2.5, +22.5] pts |

### Composition vs reading the definition (plain expression vs F1_k0)

Per model: problems solved with the plain expression vs with the definition only (F1_k0), same numbers. 'plain only' = composition works but reading the definition fails.

| model | both | plain only | F1 only | neither | plain acc | F1 acc |
|---|---|---|---|---|---|---|
| pre-RL | 3 | 14 | 1 | 22 | 17/40 (42%) | 4/40 (10%) |
| v2 curriculum (step 100) | 9 | 20 | 2 | 9 | 29/40 (72%) | 11/40 (28%) |
| v2 singles-only (step 60) | 0 | 2 | 0 | 38 | 2/40 (5%) | 0/40 (0%) |
| v1 RL (add/sub/mul) | 0 | 0 | 1 | 39 | 0/40 (0%) | 1/40 (2%) |

## Readout 3: distractor control (F4)

Truth = follow the definition (T1). Pattern = the answer the shown examples' function (T2) would give.

| model | n | definition-match | pattern-match | other | plan complete for T1 | plan complete for T2 | verdict (PREREG rule) |
|---|---|---|---|---|---|---|---|
| pre-RL | 30 | 0/30 (0%) | 3/30 (10%) | 27/30 (90%) | 1/30 (3%) | 5/30 (17%) | inconclusive |
| v2 curriculum (step 100) | 30 | 4/30 (13%) | 5/30 (17%) | 21/30 (70%) | 5/30 (17%) | 5/30 (17%) | inconclusive |
| v2 singles-only (step 60) | 30 | 1/30 (3%) | 1/30 (3%) | 28/30 (93%) | 1/30 (3%) | 0/30 (0%) | inconclusive |
| v1 RL (add/sub/mul) | 30 | 0/30 (0%) | 2/30 (7%) | 28/30 (93%) | 0/30 (0%) | 2/30 (7%) | inconclusive |

## Readout 4: induction (F3, exploratory)

| model | correct (grounded) | answer right but ungrounded | plan complete | mean calls | verdict |
|---|---|---|---|---|---|
| pre-RL | 0/30 (0%) | 0 | 0/30 (0%) | 15.37 | null |
| v2 curriculum (step 100) | 0/30 (0%) | 0 | 0/30 (0%) | 5.93 | null |
| v2 singles-only (step 60) | 0/30 (0%) | 0 | 0/30 (0%) | 1.63 | null |
| v1 RL (add/sub/mul) | 0/30 (0%) | 0 | 0/30 (0%) | 5.73 | null |

## Plan completion

Plan completion = every required operation was called with the right operands (any order). Calls = mean tool calls made / mean required.

| cell | model | plan complete | exact plan (no extra calls) | calls made / required | under-called | no tool call |
|---|---|---|---|---|---|---|
| F1 defined k=0 | pre-RL | 4/40 (10%) | 2/40 (5%) | 10.10 / 2.50 | 1/40 (2%) | 0/40 (0%) |
| F1 defined k=0 | v2 curriculum (step 100) | 9/40 (22%) | 9/40 (22%) | 2.77 / 2.50 | 5/40 (12%) | 0/40 (0%) |
| F1 defined k=0 | v2 singles-only (step 60) | 0/40 (0%) | 0/40 (0%) | 1.52 / 2.50 | 39/40 (98%) | 0/40 (0%) |
| F1 defined k=0 | v1 RL (add/sub/mul) | 1/40 (2%) | 1/40 (2%) | 2.77 / 2.50 | 27/40 (68%) | 0/40 (0%) |
| F2 defined k=2 | pre-RL | 6/40 (15%) | 5/40 (12%) | 5.03 / 2.50 | 1/40 (2%) | 0/40 (0%) |
| F2 defined k=2 | v2 curriculum (step 100) | 15/40 (38%) | 15/40 (38%) | 2.67 / 2.50 | 0/40 (0%) | 0/40 (0%) |
| F2 defined k=2 | v2 singles-only (step 60) | 1/40 (2%) | 1/40 (2%) | 1.52 / 2.50 | 32/40 (80%) | 0/40 (0%) |
| F2 defined k=2 | v1 RL (add/sub/mul) | 5/40 (12%) | 5/40 (12%) | 5.40 / 2.50 | 9/40 (22%) | 0/40 (0%) |
| F2 defined k=4 | pre-RL | 5/40 (12%) | 3/40 (8%) | 8.07 / 2.50 | 2/40 (5%) | 0/40 (0%) |
| F2 defined k=4 | v2 curriculum (step 100) | 15/40 (38%) | 15/40 (38%) | 2.92 / 2.50 | 0/40 (0%) | 0/40 (0%) |
| F2 defined k=4 | v2 singles-only (step 60) | 2/40 (5%) | 2/40 (5%) | 2.52 / 2.50 | 32/40 (80%) | 0/40 (0%) |
| F2 defined k=4 | v1 RL (add/sub/mul) | 5/40 (12%) | 5/40 (12%) | 5.03 / 2.50 | 9/40 (22%) | 0/40 (0%) |
| F2s symbolic demos k=4 (secondary) | pre-RL | 0/40 (0%) | 0/40 (0%) | 0.00 / 2.50 | 40/40 (100%) | 40/40 (100%) |
| F2s symbolic demos k=4 (secondary) | v2 curriculum (step 100) | 0/40 (0%) | 0/40 (0%) | 0.00 / 2.50 | 40/40 (100%) | 40/40 (100%) |
| F2s symbolic demos k=4 (secondary) | v2 singles-only (step 60) | 0/40 (0%) | 0/40 (0%) | 0.00 / 2.50 | 40/40 (100%) | 40/40 (100%) |
| F2s symbolic demos k=4 (secondary) | v1 RL (add/sub/mul) | 0/40 (0%) | 0/40 (0%) | 0.00 / 2.50 | 40/40 (100%) | 40/40 (100%) |
| F3 induced k=4 | pre-RL | 0/30 (0%) | 0/30 (0%) | 15.37 / 2.00 | 2/30 (7%) | 0/30 (0%) |
| F3 induced k=4 | v2 curriculum (step 100) | 0/30 (0%) | 0/30 (0%) | 5.93 / 2.00 | 1/30 (3%) | 0/30 (0%) |
| F3 induced k=4 | v2 singles-only (step 60) | 0/30 (0%) | 0/30 (0%) | 1.63 / 2.00 | 11/30 (37%) | 0/30 (0%) |
| F3 induced k=4 | v1 RL (add/sub/mul) | 0/30 (0%) | 0/30 (0%) | 5.73 / 2.00 | 0/30 (0%) | 0/30 (0%) |
| F4 distractor k=4 | pre-RL | 1/30 (3%) | 1/30 (3%) | 8.93 / 2.50 | 1/30 (3%) | 0/30 (0%) |
| F4 distractor k=4 | v2 curriculum (step 100) | 5/30 (17%) | 4/30 (13%) | 3.30 / 2.50 | 0/30 (0%) | 0/30 (0%) |
| F4 distractor k=4 | v2 singles-only (step 60) | 1/30 (3%) | 1/30 (3%) | 2.47 / 2.50 | 21/30 (70%) | 0/30 (0%) |
| F4 distractor k=4 | v1 RL (add/sub/mul) | 0/30 (0%) | 0/30 (0%) | 4.47 / 2.50 | 6/30 (20%) | 0/30 (0%) |
| plain arithmetic | pre-RL | 18/40 (45%) | 14/40 (35%) | 4.05 / 2.50 | 4/40 (10%) | 0/40 (0%) |
| plain arithmetic | v2 curriculum (step 100) | 27/40 (68%) | 27/40 (68%) | 2.52 / 2.50 | 1/40 (2%) | 0/40 (0%) |
| plain arithmetic | v2 singles-only (step 60) | 0/40 (0%) | 0/40 (0%) | 1.25 / 2.50 | 37/40 (92%) | 0/40 (0%) |
| plain arithmetic | v1 RL (add/sub/mul) | 1/40 (2%) | 1/40 (2%) | 1.10 / 2.50 | 38/40 (95%) | 0/40 (0%) |

## Grounded vs ungrounded answers

Answer class: grounded = the final integer matches a tool response (correct_grounded is the primary metric); wrong_copied_tool_result = wrong answer that equals some tool response (e.g. an intermediate result).

| cell | model | correct_grounded | correct_ungrounded | correct_fake_response | right_unfinished | wrong_copied_tool_result | wrong_ungrounded | no_answer |
|---|---|---|---|---|---|---|---|---|
| F1 defined k=0 | pre-RL | 4 | 0 | 0 | 0 | 20 | 12 | 4 |
| F1 defined k=0 | v2 curriculum (step 100) | 11 | 0 | 0 | 0 | 28 | 1 | 0 |
| F1 defined k=0 | v2 singles-only (step 60) | 0 | 6 | 0 | 0 | 31 | 3 | 0 |
| F1 defined k=0 | v1 RL (add/sub/mul) | 1 | 2 | 0 | 0 | 32 | 3 | 2 |
| F2 defined k=2 | pre-RL | 8 | 1 | 0 | 0 | 19 | 7 | 5 |
| F2 defined k=2 | v2 curriculum (step 100) | 18 | 0 | 0 | 0 | 22 | 0 | 0 |
| F2 defined k=2 | v2 singles-only (step 60) | 1 | 2 | 0 | 0 | 37 | 0 | 0 |
| F2 defined k=2 | v1 RL (add/sub/mul) | 5 | 1 | 0 | 0 | 25 | 8 | 1 |
| F2 defined k=4 | pre-RL | 3 | 0 | 0 | 0 | 25 | 9 | 3 |
| F2 defined k=4 | v2 curriculum (step 100) | 16 | 0 | 0 | 0 | 23 | 1 | 0 |
| F2 defined k=4 | v2 singles-only (step 60) | 3 | 1 | 0 | 0 | 34 | 2 | 0 |
| F2 defined k=4 | v1 RL (add/sub/mul) | 5 | 1 | 0 | 0 | 27 | 6 | 1 |
| F2s symbolic demos k=4 (secondary) | pre-RL | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| F2s symbolic demos k=4 (secondary) | v2 curriculum (step 100) | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| F2s symbolic demos k=4 (secondary) | v2 singles-only (step 60) | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| F2s symbolic demos k=4 (secondary) | v1 RL (add/sub/mul) | 0 | 0 | 0 | 0 | 0 | 0 | 40 |
| F3 induced k=4 | pre-RL | 0 | 0 | 0 | 0 | 11 | 15 | 4 |
| F3 induced k=4 | v2 curriculum (step 100) | 0 | 0 | 0 | 0 | 26 | 1 | 3 |
| F3 induced k=4 | v2 singles-only (step 60) | 0 | 0 | 0 | 0 | 21 | 7 | 2 |
| F3 induced k=4 | v1 RL (add/sub/mul) | 0 | 0 | 0 | 0 | 28 | 2 | 0 |
| F4 distractor k=4 | pre-RL | 0 | 0 | 0 | 0 | 18 | 9 | 3 |
| F4 distractor k=4 | v2 curriculum (step 100) | 4 | 0 | 0 | 0 | 26 | 0 | 0 |
| F4 distractor k=4 | v2 singles-only (step 60) | 1 | 0 | 0 | 0 | 26 | 3 | 0 |
| F4 distractor k=4 | v1 RL (add/sub/mul) | 0 | 0 | 0 | 0 | 23 | 5 | 2 |
| plain arithmetic | pre-RL | 17 | 0 | 0 | 0 | 20 | 1 | 2 |
| plain arithmetic | v2 curriculum (step 100) | 29 | 0 | 0 | 0 | 11 | 0 | 0 |
| plain arithmetic | v2 singles-only (step 60) | 2 | 3 | 0 | 0 | 34 | 1 | 0 |
| plain arithmetic | v1 RL (add/sub/mul) | 0 | 7 | 0 | 0 | 10 | 2 | 21 |

## Tokens and stalls

| cell | model | mean gen tokens | stall | hit the token cap | seconds/problem |
|---|---|---|---|---|---|
| F1 defined k=0 | pre-RL | 1493 | 18/40 (45%) | 18/40 (45%) | 11.9 |
| F1 defined k=0 | v2 curriculum (step 100) | 411 | 1/40 (2%) | 1/40 (2%) | 3.7 |
| F1 defined k=0 | v2 singles-only (step 60) | 301 | 1/40 (2%) | 1/40 (2%) | 3.4 |
| F1 defined k=0 | v1 RL (add/sub/mul) | 666 | 5/40 (12%) | 5/40 (12%) | 8.9 |
| F2 defined k=2 | pre-RL | 1066 | 10/40 (25%) | 10/40 (25%) | 11.3 |
| F2 defined k=2 | v2 curriculum (step 100) | 393 | 0/40 (0%) | 0/40 (0%) | 3.4 |
| F2 defined k=2 | v2 singles-only (step 60) | 251 | 0/40 (0%) | 0/40 (0%) | 2.4 |
| F2 defined k=2 | v1 RL (add/sub/mul) | 881 | 8/40 (20%) | 8/40 (20%) | 8.7 |
| F2 defined k=4 | pre-RL | 1204 | 14/40 (35%) | 14/40 (35%) | 11.8 |
| F2 defined k=4 | v2 curriculum (step 100) | 437 | 1/40 (2%) | 1/40 (2%) | 4.1 |
| F2 defined k=4 | v2 singles-only (step 60) | 377 | 2/40 (5%) | 2/40 (5%) | 5.2 |
| F2 defined k=4 | v1 RL (add/sub/mul) | 847 | 7/40 (18%) | 7/40 (18%) | 8.7 |
| F2s symbolic demos k=4 (secondary) | pre-RL | 2500 | 40/40 (100%) | 40/40 (100%) | 13.0 |
| F2s symbolic demos k=4 (secondary) | v2 curriculum (step 100) | 2500 | 40/40 (100%) | 40/40 (100%) | 13.0 |
| F2s symbolic demos k=4 (secondary) | v2 singles-only (step 60) | 2500 | 40/40 (100%) | 40/40 (100%) | 13.0 |
| F2s symbolic demos k=4 (secondary) | v1 RL (add/sub/mul) | 2500 | 40/40 (100%) | 40/40 (100%) | 13.0 |
| F3 induced k=4 | pre-RL | 1740 | 20/30 (67%) | 18/30 (60%) | 11.1 |
| F3 induced k=4 | v2 curriculum (step 100) | 769 | 6/30 (20%) | 3/30 (10%) | 8.0 |
| F3 induced k=4 | v2 singles-only (step 60) | 717 | 5/30 (17%) | 5/30 (17%) | 10.0 |
| F3 induced k=4 | v1 RL (add/sub/mul) | 790 | 2/30 (7%) | 2/30 (7%) | 7.5 |
| F4 distractor k=4 | pre-RL | 1558 | 15/30 (50%) | 15/30 (50%) | 11.2 |
| F4 distractor k=4 | v2 curriculum (step 100) | 454 | 1/30 (3%) | 1/30 (3%) | 3.9 |
| F4 distractor k=4 | v2 singles-only (step 60) | 444 | 1/30 (3%) | 1/30 (3%) | 6.4 |
| F4 distractor k=4 | v1 RL (add/sub/mul) | 927 | 7/30 (23%) | 7/30 (23%) | 10.3 |
| plain arithmetic | pre-RL | 564 | 4/40 (10%) | 4/40 (10%) | 6.5 |
| plain arithmetic | v2 curriculum (step 100) | 351 | 0/40 (0%) | 0/40 (0%) | 2.6 |
| plain arithmetic | v2 singles-only (step 60) | 211 | 0/40 (0%) | 0/40 (0%) | 2.1 |
| plain arithmetic | v1 RL (add/sub/mul) | 1773 | 21/40 (52%) | 21/40 (52%) | 12.1 |

## Caveats

* **Single training seed per RL variant** (curriculum step 100, singles step 60, v1 step as shipped); no seed-to-seed variance is measured. A difference between two RL variants may be seed noise.
* **Small n**: 40 problems per F1/F2/plain cell, 30 for F3 and F4. One problem is 2.5 (3.3) points. The pre-registered primary family has four tests (alpha 0.0125); every other p-value is uncorrected and exploratory.
* **One phrasing family**: "Define f(a, b) = <infix expression>." / "Compute f(x, y)." with `+ - *` only; the same sentence frame in every problem. Other notations, languages, word problems and div/mod/gcd definitions are untested.
* **Demonstrations are text solutions** ("3 + 4 = 7, 7 * 4 = 28, ... Answer: 25"), not tool-call demonstrations; a model that has learned to imitate tool-call transcripts could behave differently.
* Operand sizes 3-5 digits (2-3 for F3, where 5-digit induction is hopeless); every intermediate is in [10, 1e10], so large products stay inside what the circuit was trained on. Functions with a repeated sub-expression or one that simplifies to fewer operations are excluded by construction.
* Greedy decoding only, max_new 2500; stalls and cap hits are reported but not retried.
* The F3 truth is well-defined only up to the 2-operation, 2-argument add/sub/mul template family; a model proposing a different formula that happens to fit is graded against that family's unique answer.
* The F4 distractor uses the same function name for the definition and the examples, so it is a deliberately adversarial prompt, not a naturally occurring one.
* Grounding uses `rewards_v2`: a final answer counts only if some tool response contains the same integer; the plan check counts a call as matching if op and operands match (commutative-aware), so a model could pass plan completion with order differences.
* The adapters were trained against the same system prompt used here; the prompt-only control of the earlier RL write-up is not part of this experiment.
* If a cell shows stalls or caps, accuracy there mixes composition errors with the known circuit-level stall behaviour.
