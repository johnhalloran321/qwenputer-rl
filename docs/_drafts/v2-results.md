## Second round: RL with a curriculum, and what composition looks like

*Draft section. One seed, no prompt-only control; I do not claim anything emerged.*

Last time the adapter fixed `mod` tool selection but broke the "Compute gcd(a, b)." phrasing, and a separate probe showed worse news: on 240 mixed problems (chains, parentheses, word stories) the v1 adapter took the chip8 model from 132 correct (55%) to 40 (17%). RL on single operations had made it worse at putting them together. So for v2 I changed what it trains on and what I measure.

### Setup

Fresh masked LoRA on the merged model, 100 steps, 4 prompts times 16 samples per step, a small KL term (0.02). The training mixture was replay of add, sub and mul; division and gcd as single operations; a guard family of "Compute gcd(a, b)." prompts (the phrasing v1 broke); and symbolic two-operation chains like `(a op b) op c` from 24 of the 36 operation pairs. Everything else is for evaluation only: the other 12 pairs, verbal and right-nested phrasings, three-operation chains, parallel trees, word problems, and derived operations (lcm). I left `mod` out of training on purpose. The suites are frozen items, evaluated before and after on identical problems, so I can count paired flips and run an exact sign test.

### Results

| suite | n | pre-RL | step 100 | worse / better | p |
|---|---|---|---|---|---|
| add/sub/mul guard | 60 | 58 | 60 | 0 / 2 | 0.5 |
| div/mod/gcd (v1 held-out) | 280 | 231 | 270 | 0 / 39 | 4e-12 |
| "Compute gcd(a, b)" | 36 | 35 | 35 | 0 / 0 | 1 |
| rephrased singles | 60 | 50 | 60 | 0 / 10 | 0.002 |
| val_single | 60 | 51 | 58 | 0 / 7 | 0.016 |
| val_chain2 (trained pairs) | 48 | 31 | 48 | 0 / 17 | 2e-5 |
| 7-8 digit gcd | 20 | 12 | 12 | 0 / 0 | 1 |
| 12 unseen op pairs | 60 | 33 | 60 | 0 / 27 | 1.5e-8 |
| verbal phrasing | 48 | 45 | 48 | 0 / 3 | 0.25 |
| right-nested | 48 | 24 | 32 | 7 / 15 | 0.13 |
| 3-op chains | 48 | 17 | 45 | 0 / 28 | 7e-9 |
| parallel trees | 36 | 20 | 31 | 0 / 11 | 0.001 |
| word problems | 48 | 11 | 17 | 2 / 8 | 0.11 |
| lcm, square-then-add | 24 | 12 | 12 | 0 / 0 | 1 |

"Worse" means right before and wrong now; "better" the reverse; p is an exact two-sided sign test on those pairs, uncorrected for 14 suites. All numbers are computed from the per-item JSON by `results/rl_v2/make_report.py`.

What I take from it:

- **v1's damage did not repeat.** Chains, the 12 unseen pairs, 3-op chains and parallel trees all went up, mostly with no item getting worse. The gcd phrasing that v1 broke (27/29 to 14/29) stays at 27/29, and gcd in the old held-out set is unchanged at 81/91. `mod`, which was never trained, again went from 52/91 to 91/91, which I read again as tool selection, not modulo.
- **The unseen pairs and 3-op chains are the interesting part**: 33 to 60 of 60 and 17 to 45 of 48, never trained on. But each op was seen in each position in training pairs, so this is new combinations of familiar pieces, not new skills.
- **What did not move.** The 7-8 digit gcd problems still stall (the same 10 problems before and after, a correct call, then no response); I think that is the circuit, and RL does not touch it. lcm is 0/12 both times. Word problems are weak: 17/48, with 19 wrong-tool-or-args failures, and five of the eight story types remain at zero. Right-nested items improved overall but lost seven, six of them involving gcd or mod.
- **Ceilings.** The verbal rephrasing was already 45/48 before RL, so it cannot show a gain.

### Caveats

- **One seed.** My own pre-registered rule needs at least two seeds before I may say "emerged", so I do not.
- **No prompt-only control.** I did not run the pre-RL model with a hint telling it to call one tool per step and feed results forward. A pre-RL model given that hint may already do much of this, so the gain may be tool-use format learning, not composition. This is the most important missing comparison. The pre-RL baseline used the standard prompt.
- **A checkpoint bug.** The guard picked step 25, but no step-25 checkpoint was saved (fixed since), so I evaluated the final step-100 adapter.
- **Probably wasted compute.** Validation was tied at 0.97 at steps 25, 50, 75 and 100, and early stopping triggered because nothing improved after step 25. Many later steps may have bought nothing.
- **The held-out set is not held out any more.** I trained gcd and its phrasing, so v1's gcd result no longer measures generalisation.
- **Small suites** (20 to 60 items), 14 comparisons, per-pair breakdowns are anecdotes. The v1 probe and these suites are different item sets, so "55% to 17% versus up" compares outcomes, not a controlled ablation. Curriculum, KL and reward all changed from v1 together.

### What's next

1. The prompt-only no-RL control (implemented in the patched code, queued).
2. A second seed of this run.
3. A singles-only ablation (no composition ever seen in training; queued), which is the clean emergence test.
4. Stop earlier, and look at word problems and gcd-involving right-nested items.
