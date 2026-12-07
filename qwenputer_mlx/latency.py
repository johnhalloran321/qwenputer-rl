"""Batch-1 latency eval: 6 problems at each of 4, 8, 12 digits (add/sub/mul x2).

    python -m qwenputer_mlx.latency ARM ADAPTER|none OUT.json [--model-dir D] [--upstream-dir U]
"""
import argparse
import json

import mlx.core as mx

from . import eval as E
from . import grpo as G
from . import paths as P
from . import tasks as T
from .arms import get_arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["base", "chip8"])
    ap.add_argument("adapter", help="adapter dir or 'none'")
    ap.add_argument("out")
    P.add_path_args(ap)
    a = ap.parse_args()
    P.apply_path_args(a)
    adapter = None if a.adapter == "none" else a.adapter
    mx.set_cache_limit(2 * 1024 ** 3)
    arm = get_arm(a.arm)
    model, tok = arm.load()
    params = E.count_params(model)
    if adapter:
        cfg = json.load(open(f"{adapter}/adapter_config.json"))
        arm.apply_lora_cfg(model, cfg)
        G.load_adapter_weights(model, adapter)
    probs = T.make_eval_set([4, 8, 12], 6)
    res = E.evaluate(arm, model, tok, probs, arm.default_max_new * 2, 1, params)
    E.print_table(res)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
