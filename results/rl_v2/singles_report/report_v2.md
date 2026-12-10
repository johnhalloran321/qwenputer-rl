# RL v2 results (paired, frozen items)

flips are `worse/better` = right-before-wrong-now / wrong-before-right-now; p is the one-sided exact sign test for 'better'. Seeds are independent replications, never pooled.

| suite | baseline | control | runs/eval_singles_step60 | runs/eval_singles_step60 vs base | runs/eval_singles_step60 vs ctrl |
|---|---|---|---|---|---|
| guard_gcd_call | 35/36 | 35/36 | 35/36 | 0/0 p=1 | 0/0 p=1 |
| guard_phrasing | 50/60 | 52/60 | 60/60 | 0/10 p=0.000977 | 0/8 p=0.00391 |
| val_single | 51/60 | 52/60 | 58/60 | 0/7 p=0.00781 | 0/6 p=0.0156 |
| val_chain2 | 31/48 | 37/48 | 2/48 | 30/1 p=1 | 36/1 p=1 |
| watch_gcd_78 | 12/20 | 12/20 | 12/20 | 0/0 p=1 | 0/0 p=1 |
| emerge_pairs | 33/60 | 38/60 | 1/60 | 33/1 p=1 | 38/1 p=1 |
| emerge_verbal | 45/48 | 47/48 | 11/48 | 34/0 p=1 | 36/0 p=1 |
| emerge_right | 24/48 | 28/48 | 8/48 | 19/3 p=1 | 23/3 p=1 |
| emerge_chain3 | 17/48 | 20/48 | 7/48 | 15/5 p=0.994 | 17/4 p=0.999 |
| emerge_parallel | 20/36 | 25/36 | 15/36 | 11/6 p=0.928 | 14/4 p=0.996 |
| emerge_word | 11/48 | 13/48 | 0/48 | 11/0 p=1 | 13/0 p=1 |
| emerge_derived | 12/24 | 12/24 | 2/24 | 10/0 p=1 | 10/0 p=1 |
| guard_arith_v1 | 58/60 | 59/60 | 60/60 | 0/2 p=0.25 | 0/1 p=0.5 |
| guard_heldout_v1 | 231/280 | 239/280 | 270/280 | 0/39 p=1.82e-12 | 0/31 p=4.66e-10 |

## Emergence verdict (pre-registered: every seed beats baseline AND prompt control by >= 0.15, p < 0.01, >= 2 seeds)

| family | verdict | per-seed gain vs baseline | per-seed gain vs control |
|---|---|---|---|
| emerge_pairs | **insufficient seeds** | -0.53 | -0.62 |
| emerge_verbal | **insufficient seeds** | -0.71 | -0.75 |
| emerge_right | **insufficient seeds** | -0.33 | -0.42 |
| emerge_chain3 | **insufficient seeds** | -0.21 | -0.27 |
| emerge_parallel | **insufficient seeds** | -0.14 | -0.28 |
| emerge_word | **insufficient seeds** | -0.23 | -0.27 |
| emerge_derived | **insufficient seeds** | -0.42 | -0.42 |

> WARNING: baseline adapter is 'sha1:af7cc195c259d0836f38aa5df0294fb0360d0ad9', not 'pre_rl'
