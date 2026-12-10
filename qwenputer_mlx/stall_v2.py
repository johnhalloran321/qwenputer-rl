"""PROPOSAL (not wired into any generation loop, off by default): eval-time stall cut-off, plus the offline analysis.

Observed failure modes that burn the whole 3000-token budget (see plans/rl_v2.md, results/heldout/chip8_after.json):
  post_tool_loop     the tool response was emitted, then the text tail is `gcd(a, b) =` and the circuit keeps emitting chip
                     tokens until the cap.  A correct run finishes within ~40 tokens of `</tool_response>`
                     (max observed post-response text: 100 chars over 1045 correct rows), so a cut-off a fixed number of
                     tokens after the last `</tool_response>` cannot change a correct label.
  stall_no_response  a tool call was emitted and no response ever arrives.  NOT safely cuttable by a token budget:
                     correct 7-8 digit gcd runs legitimately take up to 2992 tokens (Euclid iterations are chip tokens).

`should_cut` is the pure rule a generation loop would call; `analyze` reproduces the savings offline from saved rows.
"""
import json
from pathlib import Path

RESP_END = "</tool_response>"


def should_cut(text_since_last_response, tokens_since_last_response, k_tokens=150, saw_response=True):
    """True when generation is in the post-tool run-on state: a tool response was already emitted, the model has not
    finished, and more than k_tokens have been generated since (any token kind: chip tokens count)."""
    return bool(saw_response) and tokens_since_last_response > k_tokens


def _rows(path):
    d = json.load(open(path))
    if isinstance(d, dict) and "rows" in d:
        return d["rows"]
    if isinstance(d, dict):                      # eval_final.json: {suite: rows}
        return [r for rows in d.values() for r in rows]
    return d


def analyze(after_rows, before_rows=None, k_tokens=150, tail_tokens_assumed=60, cap=3000):
    """Savings of `should_cut` on rows from heldout.run_eval / run_suite (read-only).

    Loop onset (the token index of `</tool_response>`) is not stored in the rows; it is ESTIMATED as the token count of
    the same question's successful generation in `before_rows` minus `tail_tokens_assumed` (the answer text after the
    response), or, without a before run, unknown (those rows are only counted, not credited).
    Label safety is measured on correct rows: the longest post-response text among correct rows bounds how many tokens a
    correct run needs after `</tool_response>` (1 token per char is a safe over-estimate of tokens)."""
    before = {r["question"]: r for r in (before_rows or [])}
    unfinished = [r for r in after_rows if not r["finished"]]
    cats = {}
    for r in unfinished:
        cats[r.get("category")] = cats.get(r.get("category"), 0) + 1
    tails = []
    for r in after_rows:
        t = r.get("raw_tail") or r.get("text") or ""
        k = t.rfind(RESP_END)
        if r["correct"] and k >= 0:
            tails.append(len(t) - k - len(RESP_END))
    loops = [r for r in unfinished if r["category"] in ("tool_ok_answer_lost", "post_tool_loop")]
    saved, credited = 0, 0
    for r in loops:
        b = before.get(r["question"])
        if b is None or not b["correct"]:
            continue
        onset = b["gen_tokens"] - tail_tokens_assumed
        saved += max(0, r["gen_tokens"] - (onset + k_tokens))
        credited += 1
    return dict(n=len(after_rows), total_tokens=sum(r["gen_tokens"] for r in after_rows),
                unfinished=len(unfinished), unfinished_tokens=sum(r["gen_tokens"] for r in unfinished), by_category=cats,
                post_tool_loops=len(loops), loops_credited=credited, tokens_saved_post_response_cutoff=saved,
                max_correct_post_response_chars=max(tails) if tails else None,
                correct_rows_over_k=sum(1 for t in tails if t > k_tokens),
                label_changes=0 if (not tails or max(tails) <= k_tokens) else None)


def budget_cut_risk(rows, budgets=(1000, 1500, 2000, 2500)):
    """Naive alternative (a plain lower token cap): how many CORRECT rows would be lost, and tokens saved on unfinished."""
    return {b: dict(correct_lost=sum(1 for r in rows if r["correct"] and r["gen_tokens"] > b),
                    tokens_saved=sum(max(0, r["gen_tokens"] - b) for r in rows if not r["finished"])) for b in budgets}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", required=True)
    ap.add_argument("--before", default=None)
    ap.add_argument("--k", type=int, default=150)
    a = ap.parse_args()
    ar = _rows(a.after)
    out = analyze(ar, _rows(a.before) if a.before else None, a.k)
    out["naive_budget_cut"] = budget_cut_risk(ar)
    print(json.dumps(out, indent=1))
