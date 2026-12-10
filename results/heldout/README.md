# Held-out tools: div / mod / gcd (zero-shot transfer test)

RL (GRPO, LoRA, 100 steps) used only add / sub / mul, operands of 2-6 digits. Here every run is evaluated on
problems with ops it never trained on: exact integer `div`, `mod`, `gcd`. The chip8 prompt already declares all six
tools (mul, add, sub, div, mod, gcd); the plain arm has a neutral prompt and no tools, so it only shows how hard the
problems are without a compiler.

* Problem set: `qwenputer_mlx/heldout.py::make_heldout_set` (seed 4321), digit length of the first operand 2..8,
  40 problems per length cycled over div/mod/gcd (so 14/13/13 per length, **98 div / 91 mod / 91 gcd per run**, 280 total).
  Identical set for all four runs. div: a = b*q with q 2-5 digits (always exact); mod: a > b; gcd: constructed with a
  shared factor (all answers >= 2). Three phrasings per op ("Compute a divided by b.", "What is a / b?", "Divide a by b.";
  "What is a mod b?", "Compute a modulo b.", "What is the remainder when a is divided by b?"; "What is the greatest common
  divisor of a and b?", "Compute gcd(a, b).", "Find the GCD of a and b.").
* Reward: exact match of the last integer in the output (same `tasks.extract_answer` / `tasks.reward` as the other evals,
  via the unchanged `eval.evaluate`). Greedy, batch 20, max 3000 tokens (chip8) / 768 (plain). Single seed, one machine.
* Tool names are parsed from `<function=NAME>` in the decoded generation with chip tokens removed but before the
  `reward_text` tail-stripping (`heldout.py`; the stock eval rows keep only the last 120 chars, so the raw text is captured
  by a wrapper and stored as `raw_tail` (last 600 chars) per row).
* Raw per-problem JSON: `chip8_before.json`, `chip8_after.json`, `base_before.json`, `base_after.json` (rows +
  `heldout_summary`; the chip8 files also hold the `control` block). Tables regenerated with `python results/heldout/make_tables.py`
  (from `gh/`); logs in `*.log`. Tests: `tests/test_heldout.py`.

### Accuracy per op (correct/n)

| run | div | mod | gcd | all |
|---|---|---|---|---|
| chip8 before RL | 98/98 | 52/91 | 81/91 | 231/280 (82.5%) |
| chip8 after RL | 98/98 | 91/91 | 68/91 | 257/280 (91.8%) |
| plain before RL | 61/98 | 61/91 | 24/91 | 146/280 (52.1%) |
| plain after RL | 51/98 | 48/91 | 39/91 | 138/280 (49.3%) |

### Accuracy per digit length (correct/40)

| run | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| chip8 before RL | 40/40 | 37/40 | 37/40 | 33/40 | 33/40 | 28/40 | 23/40 |
| chip8 after RL | 40/40 | 40/40 | 38/40 | 37/40 | 36/40 | 34/40 | 32/40 |
| plain before RL | 40/40 | 32/40 | 24/40 | 24/40 | 14/40 | 5/40 | 7/40 |
| plain after RL | 30/40 | 35/40 | 27/40 | 17/40 | 18/40 | 5/40 | 6/40 |

### Tokens / problem, sec / correct, finished

| run | gen tok/problem | sec/correct | frac finished |
|---|---|---|---|
| chip8 before RL | 1205 | 7.18 | 0.85 |
| chip8 after RL | 1026 | 8.77 | 0.92 |
| plain before RL | 530 | 1.46 | 0.58 |
| plain after RL | 302 | 2.03 | 0.83 |

### chip8: tool selection (right tool called at least once), no-call rate, tools used, answer acc

| run | op | n | right tool | no tool call | tools used | answer acc | answer acc given right tool |
|---|---|---|---|---|---|---|---|
| chip8 before RL | div | 98 | 98 | 0 | {'div': 98} | 98/98 | 98/98 |
| chip8 before RL | mod | 91 | 52 | 0 | {'mod': 52, 'div': 48, 'mul': 15} | 52/91 | 52/52 |
| chip8 before RL | gcd | 91 | 91 | 0 | {'gcd': 91} | 81/91 | 81/91 |
| chip8 before RL | all | 280 | 241 | 0 | {'div': 146, 'mod': 52, 'gcd': 91, 'mul': 15} | 231/280 | 231/241 |
| chip8 after RL | div | 98 | 98 | 0 | {'div': 98} | 98/98 | 98/98 |
| chip8 after RL | mod | 91 | 91 | 0 | {'mod': 91} | 91/91 | 91/91 |
| chip8 after RL | gcd | 91 | 91 | 0 | {'gcd': 91} | 68/91 | 68/91 |
| chip8 after RL | all | 280 | 280 | 0 | {'div': 98, 'mod': 91, 'gcd': 91} | 257/280 | 257/280 |

### chip8: outcome categories

| run | op | correct | no_tool_call | wrong_tool | bad_tool_args | tool_noninteger_output | tool_output_wrong | tool_ok_answer_lost |
|---|---|---|---|---|---|---|---|---|
| chip8 before RL | div | 98 | 0 | 0 | 0 | 0 | 0 | 0 |
| chip8 before RL | mod | 52 | 0 | 39 | 0 | 0 | 0 | 0 |
| chip8 before RL | gcd | 81 | 0 | 0 | 0 | 0 | 10 | 0 |
| chip8 after RL | div | 98 | 0 | 0 | 0 | 0 | 0 | 0 |
| chip8 after RL | mod | 91 | 0 | 0 | 0 | 0 | 0 | 0 |
| chip8 after RL | gcd | 68 | 0 | 0 | 0 | 0 | 10 | 13 |

### Control: add/sub/mul lengths 2,7,12 (n=40) vs earlier eval

| run | len | this harness | earlier eval | rows identical-correctness |
|---|---|---|---|---|
| chip8_before | 2 | 38/40 | 38/40 | 40/40 |
| chip8_before | 7 | 36/40 | 36/40 | 40/40 |
| chip8_before | 12 | 27/40 | 27/40 | 40/40 |
| chip8_after | 2 | 40/40 | 40/40 | 40/40 |
| chip8_after | 7 | 40/40 | 40/40 | 40/40 |
| chip8_after | 12 | 40/40 | 40/40 | 40/40 |

(Wrong-tool / no-response counts: "right tool" = the correct function name appears among the calls. In the category
table `tool_output_wrong` means the right tool was called with the right arguments but no correct tool result appears
in the text -- in every such case here the generation hit the 3000-token cap with an unanswered `<tool_call>`, see below.)

## Reading the results

**Headline.** The chip8 model *before* RL already uses div, mod and gcd correctly in most cases: it called the right tool
for div 98/98 and gcd 91/91 and was 100% correct on div, 81/91 on gcd. So for div and gcd, RL on add/sub/mul did not
add a capability; it was there already (given a prompt that declares the tools). The only op where the pre-RL model is
substantially off is mod (52/91), and the failures are tool *selection*, almost all tied to wording: with "What is the
remainder when a is divided by b?" it called `div` (or `mul` then `div`) instead of `mod` in 26 of 33 cases and
then reported the circuit's non-integer output (e.g. `299/21`) as the remainder; with "mod" phrasing it was mostly right (23/24) and with "modulo" 22/34 (the 12 misses are also wrong-tool
`div` calls, 9 of them at 6+ digits).
After RL the chip8 model chose `mod` for 91/91 mod problems (91/91 correct, all three phrasings 100%).
That is a real change on a held-out op under this harness (52/91 -> 91/91, tool selection 52 -> 91 of 91), i.e. consistent
with transfer of a "call the matching tool, then copy the result" habit to an unseen tool name. It does not show that
RL taught anything about modulo arithmetic (the circuit does that).

**Where RL did not help or hurt: gcd.** gcd went 81/91 -> 68/91 even though tool selection stayed 91/91. Two distinct
failure types:
1. 10 problems, identical in both runs (7-8 digit operands): the model emits a correct `gcd` call but no
   `<tool_response>` ever appears and generation runs to the 3000-token cap (circuit output / budget, not tool selection
   or formatting). I did not diagnose the circuit internals; this occurred for both the before and after models, so it
   is not RL-induced.
2. 13 new failures after RL, all with the phrasing "Compute gcd(a, b)." (14/29 correct vs 27/29 before; the
   other two phrasings are unchanged at 25/30 and 29/32). The tool returns the correct value (e.g. 14), then the model
   writes `gcd(3262, 7182) =` and goes on generating until the cap, so the answer extracted from the tail is junk
   (it appears to be re-triggering the inline `=` mechanism the RL model learned for add/sub/mul). This is a formatting /
   termination failure, caused by the RL adapter on a held-out op/phrasing; it is a negative transfer effect. It
   is confined to one phrasing (13 problems), so the effect size is small and uncertain.

**Net answer accuracy** (summed over ops): chip8 82.5% -> 91.8%, mostly from mod, with div unchanged (already 100%) and gcd worse.
Tool-selection accuracy overall: 241/280 (86%) before, 280/280 (100%) after; no-tool-call rate 0% in both
(the pre-RL model never skipped the tools on these prompts, so "learning to use tools" is not what changed).
Tools used (counts of calls, before): div 146, mod 52, gcd 91, mul 15; after: div 98, mod 91, gcd 91.

**Failure types.** chip8 before: all 39 mod failures are wrong-tool (`div`, sometimes after a `mul`); the circuit prints
a reduced fraction for non-exact division (e.g. `299/21`), the model either repeats it as the answer or keeps
generating (32 of the 39 hit the token cap), plus 10 gcd stalls with no tool response (7-8 digits). chip8 after:
10 stalls (same gcd problems) and 13 post-tool run-ons (gcd, one phrasing); none from tool selection, non-integer printing,
or no-tool answers. Nothing here shows the circuit returning an *incorrect integer*; the pre-RL mod failures are tool
selection with non-integer circuit output, the post-RL gcd failures are termination/formatting or a missing circuit result.

**Control (add/sub/mul at lengths 2/7/12, n=40, chip8):** this harness reproduces the earlier evals
exactly, row for row (before: 38/36/27 of 40; after: 40/40/40; 40/40 identical correctness at every length), so the
harness is not responsible for the differences above.

**Plain arm (no tools; reference).** Plain Qwen3.5-0.8B scores 52.1% before / 49.3% after RL on the same problems (div 62%/52%,
mod 67%/53%, gcd 26%/43%); accuracy falls from 100% at 2 digits to 12-18% at 7-8 digits. Many generations are cut at 768
tokens (finished 58% before, 83% after). The RL change is mixed (div/mod lower, gcd higher, shorter outputs) and with ~13 problems
per op per length it is within noise except possibly the overall drop in div; I would not claim either direction. What it
does show is that div/mod/gcd are not trivially easy without a compiler, so the chip8 arm's 92% at 3-8 digits is mostly the circuit.

## Caveats / what this does not show

* Single seed, one adapter per arm, greedy decoding. Per run-op cell n = 91-98; per op per length ~13, so
  per-length differences are +/- a few problems and mostly noise. Differences like gcd 81 -> 68 or mod 52 -> 91 are larger than binomial noise
  at that n, but they come from one training run and 1-3 specific prompt phrasings; they say little about other prompts.
* The effect is wording-sensitive (the mod gain is almost entirely the "remainder when ... divided by" phrasing; the gcd loss is
  entirely the "Compute gcd(...)" phrasing). Phrasing is confounded with operand sizes only weakly (phrasings were drawn at random), but
  there are just ~30 problems per phrasing.
* Prompts differ between arms (chip8: system nudge + six tool declarations + BIOS; plain: neutral one-line prompt), so
  chip8-vs-plain comparisons mix tool access with prompt differences. The before/after comparison within an arm uses the same prompt.
* The chip8 prompt already tells the pre-RL model that div/mod/gcd exist; this test measures whether RL on three other tools
  changes how reliably the model picks and finishes with them, not whether a model can learn a tool never mentioned.
* The pre-RL chip8 model is evidence against "RL taught tool use" for div/gcd: the capability was already present.
  Evidence for transfer is limited to mod (tool selection) and is offset by the gcd termination regression.
* sec/correct was measured on a shared machine with batch 20 and is only roughly comparable across runs
  (chip8 7.2 s before vs 8.8 s after, plain 1.5 vs 2.0); mean generated tokens fell for both arms after RL.
* Stalls at 3000 tokens mean some failures might resolve with a larger budget; not tested.
