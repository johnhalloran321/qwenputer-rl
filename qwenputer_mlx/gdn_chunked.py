"""Chunked (parallel-within-chunk) gated-delta-rule in pure MLX ops, differentiable.

mlx_lm's training path for Qwen3.5 linear-attention layers is a Python loop over every token
(S sequential steps per layer, S states kept for backward -> ~20 GB at S=300,B=8 and slow).
This replaces it with the chunked algorithm (chunk=64): S/64 sequential steps and one state per chunk.
patch() swaps it into mlx_lm.models.qwen3_5 for the non-kernel (training) path only."""
import math

import mlx.core as mx
import mlx.nn as nn

C = 64


def _inv_unit_lower(Tm, leaf=8):
    """Inverse of a unit lower-triangular [...,n,n] matrix: Neumann series on leaf x leaf diagonal
    blocks (exact, tiny growth), then hierarchical 2x2 block combination (stable; a global Neumann
    series over 64x64 cancels catastrophically)."""
    def rec(lo, hi):
        n = hi - lo
        if n == leaf:
            blk = Tm[..., lo:hi, lo:hi]
            I = mx.eye(n, dtype=Tm.dtype)
            Nn = I - blk
            inv, P = I + Nn, Nn
            for _ in range(int(math.log2(n)) - 1):
                P = P @ P
                inv = inv @ (I + P)
            return inv
        mid = (lo + hi) // 2
        A, D = rec(lo, mid), rec(mid, hi)
        C = Tm[..., mid:hi, lo:mid]
        low = -(D @ C @ A)
        top = mx.concatenate([A, mx.zeros(A.shape[:-1] + (hi - mid,), A.dtype)], axis=-1)
        bot = mx.concatenate([low, D], axis=-1)
        return mx.concatenate([top, bot], axis=-2)
    return rec(0, Tm.shape[-1])


def chunk_gated_delta(q, k, v, g_log, beta, state, chunk=C):
    """q,k: [B,T,H,Dk] (q already scaled as mlx_lm does), v: [B,T,H,Dv], g_log,beta: [B,T,H],
    state: [B,H,Dv,Dk] or None.  Returns y [B,T,H,Dv], new state [B,H,Dv,Dk]."""
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    dt = q.dtype
    f = lambda x: x.astype(mx.float32).swapaxes(1, 2)  # [B,H,T,*]
    q, k, v, g, beta = f(q), f(k), f(v), f(g_log[..., None])[..., 0], f(beta[..., None])[..., 0]
    pad = (-T) % chunk
    if pad:
        z = lambda x, n: mx.concatenate([x, mx.zeros(x.shape[:2] + (pad,) + x.shape[3:], x.dtype)], axis=2)
        q, k, v, g, beta = z(q, 0), z(k, 0), z(v, 0), z(g, 0), z(beta, 0)
    N = (T + pad) // chunk
    rs = lambda x: x.reshape(B, H, N, chunk, x.shape[-1])
    q, k, v = rs(q), rs(k), rs(v)
    g = g.reshape(B, H, N, chunk).cumsum(axis=-1)
    beta = beta.reshape(B, H, N, chunk)
    k_beta, v_beta = k * beta[..., None], v * beta[..., None]

    idx = mx.arange(chunk)
    lower_incl = idx[:, None] >= idx[None, :]
    lower_strict = idx[:, None] > idx[None, :]
    gd = g[..., :, None] - g[..., None, :]
    decay = mx.exp(mx.where(lower_incl, gd, 0.0)) * lower_incl
    kk = k_beta @ k.swapaxes(-1, -2)
    Mn = -(kk * decay) * lower_strict          # N = -M, strictly lower, nilpotent
    inv = _inv_unit_lower(mx.eye(chunk, dtype=mx.float32) - Mn)  # (I + M)^-1
    v_c = inv @ v_beta
    k_cum = inv @ (k_beta * mx.exp(g)[..., None])
    qk = (q @ k.swapaxes(-1, -2)) * decay      # lower incl diag already (decay masked)

    S = mx.zeros((B, H, Dk, Dv), mx.float32) if state is None else state.astype(mx.float32).swapaxes(-1, -2)
    outs = []
    for i in range(N):
        v_new = v_c[:, :, i] - k_cum[:, :, i] @ S
        outs.append((q[:, :, i] * mx.exp(g[:, :, i])[..., None]) @ S + qk[:, :, i] @ v_new)
        gl = g[:, :, i, -1]
        S = S * mx.exp(gl)[..., None, None] + (k[:, :, i] * mx.exp(gl[..., None] - g[:, :, i])[..., None]).swapaxes(-1, -2) @ v_new
    y = mx.stack(outs, axis=2).reshape(B, H, N * chunk, Dv)[:, :, :T].swapaxes(1, 2)
    return y.astype(dt), S.swapaxes(-1, -2)


_patched = False


def patch():
    global _patched
    if _patched:
        return
    from mlx_lm.models import qwen3_5, gated_delta
    orig = qwen3_5.gated_delta_update

    def gdu(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, use_kernel=True):
        if use_kernel or mask is not None or q.shape[1] < 2:
            return orig(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel)
        beta = mx.sigmoid(b)
        g_log = -mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias)
        Hk, Hv = q.shape[-2], v.shape[-2]
        if Hv // Hk > 1:
            q = mx.repeat(q, Hv // Hk, -2); k = mx.repeat(k, Hv // Hk, -2)
        return chunk_gated_delta(q, k, v, g_log, beta, state)
    qwen3_5.gated_delta_update = gdu
    _patched = True
