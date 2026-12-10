# RL v2 results (paired, frozen items)

flips are `worse/better` = right-before-wrong-now / wrong-before-right-now; p is the one-sided exact sign test for 'better'. Seeds are independent replications, never pooled.

| suite | baseline | control | runs/eval_curriculum_step100/seed0 | runs/eval_curriculum_step100/seed0 vs base | runs/eval_curriculum_step100/seed0 vs ctrl |
|---|---|---|---|---|---|
| guard_gcd_call | 35/36 | 35/36 | 35/36 | 0/0 p=1 | 0/0 p=1 |
| guard_phrasing | 50/60 | 52/60 | 60/60 | 0/10 p=0.000977 | 0/8 p=0.00391 |
| val_single | 51/60 | 52/60 | 58/60 | 0/7 p=0.00781 | 0/6 p=0.0156 |
| val_chain2 | 31/48 | 37/48 | 48/48 | 0/17 p=7.63e-06 | 0/11 p=0.000488 |
| watch_gcd_78 | 12/20 | 12/20 | 12/20 | 0/0 p=1 | 0/0 p=1 |
| emerge_pairs | 33/60 | 38/60 | 60/60 | 0/27 p=7.45e-09 | 0/22 p=2.38e-07 |
| emerge_verbal | 45/48 | 47/48 | 48/48 | 0/3 p=0.125 | 0/1 p=0.5 |
| emerge_right | 24/48 | 28/48 | 32/48 | 7/15 p=0.0669 | 8/12 p=0.252 |
| emerge_chain3 | 17/48 | 20/48 | 45/48 | 0/28 p=3.73e-09 | 1/26 p=2.09e-07 |
| emerge_parallel | 20/36 | 25/36 | 31/36 | 0/11 p=0.000488 | 2/8 p=0.0547 |
| emerge_word | 11/48 | 13/48 | 17/48 | 2/8 p=0.0547 | 2/6 p=0.145 |
| emerge_derived | 12/24 | 12/24 | 12/24 | 0/0 p=1 | 0/0 p=1 |
| guard_arith_v1 | 58/60 | 59/60 | 60/60 | 0/2 p=0.25 | 0/1 p=0.5 |
| guard_heldout_v1 | 231/280 | 239/280 | 270/280 | 0/39 p=1.82e-12 | 0/31 p=4.66e-10 |

## Emergence verdict (pre-registered: every seed beats baseline AND prompt control by >= 0.15, p < 0.01, >= 2 seeds)

| family | verdict | per-seed gain vs baseline | per-seed gain vs control |
|---|---|---|---|
| emerge_pairs | **insufficient seeds** | +0.45 | +0.37 |
| emerge_verbal | **insufficient seeds** | +0.06 | +0.02 |
| emerge_right | **insufficient seeds** | +0.17 | +0.08 |
| emerge_chain3 | **insufficient seeds** | +0.58 | +0.52 |
| emerge_parallel | **insufficient seeds** | +0.31 | +0.17 |
| emerge_word | **insufficient seeds** | +0.13 | +0.08 |
| emerge_derived | **insufficient seeds** | +0.00 | +0.00 |

> WARNING: baseline adapter is 'sha1:af7cc195c259d0836f38aa5df0294fb0360d0ad9', not 'pre_rl'
