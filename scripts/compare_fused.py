"""Teacher-forced comparison: (base + unmerged adapter) vs fused checkpoint on greedy generations.

  python scripts/compare_fused.py --arm chip8 --base DIR --adapter DIR --fused DIR [--lengths 2 7 12] [--n 7] --out res.json

Greedy generations come from the adapter model (as in the eval harness); both models are then run teacher-forced on
prompt+generation and compared at every generated position (argmax agreement, max |logit diff|, mean |logprob diff|).
Needs QWENPUTER_MODELS_DIR / QWENPUTER_UPSTREAM_DIR (chip8 arm) like the rest of the package; run from gh/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx.core as mx

from qwenputer_mlx import fuse as F
from qwenputer_mlx import grpo as G
from qwenputer_mlx import tasks as T
from qwenputer_mlx.arms import get_arm


def prep(arm, model, tok):
    bc = arm.base_cache(model)
    pc = arm.step_cache(model, bc, tok)
    if pc is not None:
        mx.eval([c.state for c in pc])
    return pc


def tf_logits(arm, model, pc, suffix, gen, start_chunk=256):
    """yield fp32 logits chunks for the generated positions (teacher forced)."""
    inner, head = G._head(model)
    x = mx.array(suffix + gen[:-1])[None]
    cache = arm.copy(pc) if pc is not None else None
    h = inner(x, cache=cache)[:, len(suffix) - 1:][0]
    for s in range(0, h.shape[0], start_chunk):
        yield head(h[s:s + start_chunk]).astype(mx.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["base", "chip8"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--fused", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[2, 7, 12])
    ap.add_argument("--n", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arm_a = get_arm(a.arm, a.base)
    arm_f = get_arm(a.arm, a.fused)
    m_a, tok = F.load_with_adapter(a.base, a.adapter)
    m_f, _ = arm_f.load()
    m_a.eval(); m_f.eval()
    pc_a, pc_f = prep(arm_a, m_a, tok), prep(arm_f, m_f, tok)
    probs = T.make_eval_set(a.lengths, a.n)
    prompts = [arm_a.suffix_ids(tok, p) for p in probs]
    res = G.generate_tokens(m_a, arm_a.stop_ids(tok), prompts, pc_a, a.max_tokens or arm_a.default_max_new * 2,
                            arm_a.make_sampler(0.0), batch_size=len(prompts), copy_fn=arm_a.copy)
    off = getattr(arm_a, "off", 10 ** 9)
    rows = []
    for p, sfx, (gen, fin) in zip(probs, prompts, res):
        agree = n = 0
        maxd, maxd_txt, maxlp, lpd, self_agree = 0.0, 0.0, 0.0, 0.0, 0
        pos = 0
        for la, lf in zip(tf_logits(arm_a, m_a, pc_a, sfx, gen), tf_logits(arm_f, m_f, pc_f, sfx, gen)):
            k = la.shape[0]
            aa, af = mx.argmax(la, -1), mx.argmax(lf, -1)
            tgt = mx.array(gen[pos:pos + k])
            lpa = mx.take_along_axis(la, tgt[:, None], -1)[:, 0] - mx.logsumexp(la, -1)
            lpf = mx.take_along_axis(lf, tgt[:, None], -1)[:, 0] - mx.logsumexp(lf, -1)
            agree += int((aa == af).sum().item()); self_agree += int((aa == tgt).sum().item()); n += k
            d = mx.abs(la - lf)
            maxd = max(maxd, float(d.max().item()))
            maxd_txt = max(maxd_txt, float(d[:, :off].max().item()))  # text vocab only (chip-token logits live on a 2^20+ scale)
            maxlp = max(maxlp, float(mx.abs(lpa - lpf).max().item()))
            lpd += float(mx.abs(lpa - lpf).sum().item())
            pos += k
        rows.append(dict(digits=p["digits"], op=p["op"], n_tokens=n, argmax_agree=agree / n, adapter_argmax_eq_gen=self_agree / n,
                         max_logit_diff_all=maxd, max_logit_diff_text_vocab=maxd_txt, max_abs_logprob_diff=maxlp, mean_abs_logprob_diff=lpd / n, finished=fin))
        print(rows[-1], flush=True)
    tot = sum(r["n_tokens"] for r in rows)
    summ = dict(arm=a.arm, n_sequences=len(rows), n_positions=tot,
                argmax_agreement=sum(r["argmax_agree"] * r["n_tokens"] for r in rows) / tot,
                min_seq_agreement=min(r["argmax_agree"] for r in rows),
                n_seq_fully_agree=sum(r["argmax_agree"] == 1.0 for r in rows),
                max_logit_diff_all=max(r["max_logit_diff_all"] for r in rows),
                max_logit_diff_text_vocab=max(r["max_logit_diff_text_vocab"] for r in rows),
                max_abs_logprob_diff=max(r["max_abs_logprob_diff"] for r in rows),
                mean_abs_logprob_diff=sum(r["mean_abs_logprob_diff"] * r["n_tokens"] for r in rows) / tot)
    print(json.dumps(summ, indent=1))
    if a.out:
        json.dump(dict(summary=summ, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
