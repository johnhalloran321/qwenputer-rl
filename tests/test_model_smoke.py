"""Heavy: need real weights. Skipped automatically when the model dirs are absent.
Run with: QWENPUTER_MODELS_DIR=... [QWENPUTER_UPSTREAM_DIR=...] pytest -m model"""
import pytest

pytestmark = pytest.mark.model


def _smoke(arm_name, max_tokens):
    from qwenputer_mlx import eval as E, tasks as T
    from qwenputer_mlx.arms import get_arm
    arm = get_arm(arm_name)
    model, tok = arm.load()
    probs = T.make_eval_set([2], 2)
    res = E.evaluate(arm, model, tok, probs, max_tokens, 2, E.count_params(model))
    assert len(res["rows"]) == 2
    return res


def test_base_eval_smoke():
    _smoke("base", 16)


def test_chip8_eval_smoke():
    res = _smoke("chip8", 400)
    assert all(r["gen_tokens"] > 0 for r in res["rows"])
