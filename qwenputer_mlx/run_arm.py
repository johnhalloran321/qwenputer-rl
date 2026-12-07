"""CLI: python -m qwenputer_mlx.run_arm --arm base|chip8 --steps N --group-size G --prompts-per-step P --out DIR"""
import argparse
import json
import os
import time


from . import paths as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["base", "chip8"])
    ap.add_argument("--model", default=None, help="explicit checkpoint dir (default: <model-dir>/<arm checkpoint>)")
    P.add_path_args(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora-scale", type=float, default=4.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--rollout-chunk", type=int, default=0)
    ap.add_argument("--kl", type=float, default=0.0)
    ap.add_argument("--format-bonus", type=float, default=0.0)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--train-lengths", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--ops", nargs="+", default=["add", "sub", "mul"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--eval-n", type=int, default=20, help="problems per length before/after (0=skip)")
    ap.add_argument("--eval-lengths", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    ap.add_argument("--eval-batch", type=int, default=20)
    ap.add_argument("--eval-max-tokens", type=int, default=None)
    ap.add_argument("--skip-eval-before", action="store_true")
    ap.add_argument("--system", default=None, help="override arm system prompt key/text")
    ap.add_argument("--resume", default=None, help="adapter dir (a step_N dir resumes at step N)")
    a = ap.parse_args()
    P.apply_path_args(a)

    import mlx.core as mx
    mx.set_cache_limit(2 * 1024 ** 3)  # keep the allocator cache small (machine also runs other things)
    from . import grpo as G
    from . import eval as E
    from . import tasks as T
    from .arms import get_arm
    os.makedirs(a.out, exist_ok=True)
    arm = get_arm(a.arm, a.model)
    if a.system:
        arm.system = a.system
    max_new = a.max_new_tokens or arm.default_max_new
    emax = a.eval_max_tokens or arm.default_max_new * 2
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    tr = G.GRPOTrainer(arm, a.out, lr=a.lr, rank=a.rank, lora_scale=a.lora_scale, group_size=a.group_size,
                       prompts_per_step=a.prompts_per_step, temp=a.temp, max_new_tokens=max_new,
                       micro_batch=a.micro_batch, kl_coef=a.kl, format_bonus=a.format_bonus,
                       grad_checkpoint=not a.no_grad_checkpoint, train_lengths=a.train_lengths,
                       ops=a.ops, seed=a.seed, adapter_path=a.resume, rollout_chunk=a.rollout_chunk)
    if a.resume and os.path.basename(a.resume.rstrip("/")).startswith("step_"):
        tr.step_i = int(os.path.basename(a.resume.rstrip("/")).split("_")[1])
        for _ in range(tr.step_i):
            tr.sampler.sample(tr.P)  # fast-forward the problem stream

    def do_eval(tag):
        if not a.eval_n:
            return
        probs = T.make_eval_set(a.eval_lengths, a.eval_n, ops=tuple(a.ops))
        res = E.evaluate(arm, tr.model, tr.tok, probs, emax, a.eval_batch, tr.params_base, base_cache=tr.base_cache)
        print(f"[eval {tag}]"); E.print_table(res)
        json.dump(res, open(os.path.join(a.out, f"eval_{tag}.json"), "w"), indent=1)
    if not a.resume and not a.skip_eval_before:
        do_eval("before")
    t0 = time.time(); s0 = tr.step_i
    tr.train(a.steps, a.save_every)
    el = time.time() - t0
    print(f"[run] {a.steps - s0} steps in {el:.1f}s = {el/max(1,a.steps-s0):.1f} s/step, peak {mx.get_peak_memory()/1e9:.2f} GB", flush=True)
    do_eval("after")


if __name__ == "__main__":
    main()
