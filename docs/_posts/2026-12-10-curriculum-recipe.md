---
layout: post
title: "A curriculum recipe for RL on Qwenputer"
date: 2026-12-10
author: John T. Halloran
---

<p><img src="{{ '/assets/logo.png' | relative_url }}" alt="qwenputer-rl logo: a smiling retro computer under a synthwave sun" style="max-width:100%"></p>

*Follow-up to [the first post]({{ '/2026/12/08/qwenputer-rl.html' | relative_url }}). Same caveats: unofficial port built on [Qwenputer](https://github.com/divagr18/qwenputer) (MIT, Divyansh Agrawal), one laptop, one seed per recipe. Code, per-problem results and tables are in the [repository](https://github.com/johnhalloran321/qwenputer-rl).*

The first run (v1) trained on single add/sub/mul problems with a binary reward. It reached 100% on the original 440-problem set, but a follow-up probe showed it had become worse at putting operations together: on 240 mixed problems (chains, parentheses, word stories) the chip8 model went from 132 correct (55%) before RL to 40 (17%) after. So I tried a second recipe on the same model and compared the two.

### What is different in recipe 2

| | v1 (first run) | v2 (curriculum) |
|---|---|---|
| data | add/sub/mul, one operation | add/sub/mul replay, div and gcd singles, a gcd guard family, and symbolic two-operation chains from 24 of 36 op pairs |
| reward | 1 if the final integer is right | shaped: no credit for an unfinished or ungrounded answer, small penalties for stalls, extra calls and long post-tool text |
| sampling | uniform | difficulty-adaptive |
| step shape | 8 prompts x 8 samples, no KL | 4 prompts x 16 samples, KL 0.02 |
| length | 100 steps | 100 steps |
| selection | final step | guard evals with paired sign tests at every checkpoint |

Everything else (masked LoRA, rank 16, lr 1e-5, the circuit frozen) is unchanged.

### Accuracy

All comparisons are on frozen items, paired per problem, with exact sign tests.

**Against the pre-RL model** (14 suites, 20 to 280 items each). Net accuracy is equal or higher on every suite. Two suites not shown here (right-nested phrasing, word problems) also had a few items that got worse (7 and 2) while more improved (15 and 8):

| suite | n | pre-RL | recipe 2 |
|---|---|---|---|
| add/sub/mul guard | 60 | 58 | 60 |
| div/mod/gcd | 280 | 231 | 270 |
| rephrased singles | 60 | 50 | 60 |
| chains of trained op pairs | 48 | 31 | 48 |
| 12 op pairs never trained on | 60 | 33 | 60 |
| three-operation chains | 48 | 17 | 45 |
| parallel trees | 36 | 20 | 31 |
| word problems | 48 | 11 | 17 |

**Against recipe 1 on identical items.** I ran all four adapters on a new set of 40 "define a function, then compute it" problems and on the same 40 as plain expressions (strict scoring: right integer, finished, grounded in a tool response):

| | pre-RL | recipe 1 | recipe 2 |
|---|---|---|---|
| plain expression, 2-3 ops | 17/40 | 0/40 | **29/40** |
| function definition, k=2 examples | 8/40 | 5/40 | **18/40** |
| function definition, k=4 examples | 3/40 | 5/40 | **16/40** |

Recipe 1 stops after one call on most of these (it under-calls on 95% of the plain expressions); recipe 2 makes about as many calls as the problem needs (2.5 per problem against 2.5 required).

Other things that improved: unfinished generations on the div/mod/gcd set fell from 42 to 10, and the earlier gcd regression ("Compute gcd(a, b).", 27/29 to 14/29 under recipe 1) does not appear (27/29 before and after).

### Which part matters

I also ran recipe 2 with the chains removed (singles only, 60 steps). It improved single-operation accuracy (div/mod/gcd 270/280, mod never trained) but collapsed on every multi-step suite (two-op chains 2/48, unseen pairs 1/60, word problems 0/48). So the two-operation chains in the training mixture are what keep and extend composition; the reward and sampling changes alone do not.

### Limits

- **One seed per recipe.** Run-to-run variance is unmeasured.
- **Part of the gain comes from the prompt.** A pre-RL model given a "one tool call per step, feed the result forward" hint scores higher than the plain pre-RL baseline (for example 38/60 vs 33/60 on unseen pairs). Recipe 2 still beats that hint-prompted control clearly on unseen pairs (60 vs 38 of 60) and three-op chains (45 vs 20 of 48). Against the control, parallel trees (31 vs 25 of 36, p = 0.055), right-nested phrasing and word problems are not significant.
- **Unseen pairs and three-op chains are new combinations of operations seen in training**, so I describe this as better composition from a better recipe, not as a new skill appearing.
- **Not changed:** 7-8 digit gcd still stalls (the same 10 problems before and after; it looks circuit-level), and lcm is still 0/12.
- **Demonstrations in the prompt add little.** Over the four models, showing worked examples of a new function did not significantly raise accuracy (curriculum 11/40 at k=0 vs 16/40 at k=4, p = 0.18), and the model could not infer a function from input-output pairs alone (0/30). The recipe-2 advantage holds without any examples.
- **Evaluation items differ** between the v1 probe set and the v2 suites, so the "55% to 17%" figure and the v2 numbers are not on the same items; the recipe 1 vs recipe 2 table above is the like-for-like comparison.
- Small suites; 14 uncorrected tests.

Files: `results/rl_v2/` (tables, scripts), `results/icl/` (like-for-like comparison, pre-registration), `results/probes/` (v1 probe), `plans/rl_v2.md` (design).
