## Per suite: pre-RL vs step-100 (paired on identical items; exact two-sided sign test on discordant pairs)

| suite | n | pre-RL | step100 | worse (right->wrong) | better (wrong->right) | p | mean tok pre | mean tok step100 | unfinished pre | unfinished step100 |
|---|---|---|---|---|---|---|---|---|---|---|
| guard_arith_v1 | 60 | 58 (97%) | 60 (100%) | 0 | 2 | 0.5 | 167 | 166 | 0 | 0 |
| guard_heldout_v1 | 280 | 231 (82%) | 270 (96%) | 0 | 39 | 3.64e-12 | 1205 | 869 | 42 | 10 |
| guard_gcd_call | 36 | 35 (97%) | 35 (97%) | 0 | 0 | 1 | 1706 | 1706 | 1 | 1 |
| guard_phrasing | 60 | 50 (83%) | 60 (100%) | 0 | 10 | 0.00195 | 699 | 454 | 6 | 0 |
| val_single | 60 | 51 (85%) | 58 (97%) | 0 | 7 | 0.0156 | 1167 | 873 | 8 | 2 |
| val_chain2 | 48 | 31 (65%) | 48 (100%) | 0 | 17 | 1.53e-05 | 878 | 645 | 5 | 0 |
| watch_gcd_78 | 20 | 12 (60%) | 12 (60%) | 0 | 0 | 1 | 2753 | 2753 | 8 | 8 |
| emerge_pairs | 60 | 33 (55%) | 60 (100%) | 0 | 27 | 1.49e-08 | 1106 | 711 | 15 | 0 |
| emerge_verbal | 48 | 45 (94%) | 48 (100%) | 0 | 3 | 0.25 | 625 | 640 | 0 | 0 |
| emerge_right | 48 | 24 (50%) | 32 (67%) | 7 | 15 | 0.134 | 820 | 782 | 3 | 2 |
| emerge_chain3 | 48 | 17 (35%) | 45 (94%) | 0 | 28 | 7.45e-09 | 1318 | 787 | 9 | 0 |
| emerge_parallel | 36 | 20 (56%) | 31 (86%) | 0 | 11 | 0.000977 | 569 | 561 | 1 | 0 |
| emerge_word | 48 | 11 (23%) | 17 (35%) | 2 | 8 | 0.109 | 1002 | 347 | 10 | 0 |
| emerge_derived | 24 | 12 (50%) | 12 (50%) | 0 | 0 | 1 | 212 | 208 | 0 | 0 |

## Category counts (pre-RL -> step100)

- guard_arith_v1: correct 58->60, ungrounded_correct 1->0, wrong_tool_or_args 1->0
- guard_heldout_v1: correct 231->270, stall_no_response 10->10, wrong_tool_or_args 39->0
- guard_gcd_call: correct 35->35, stall_no_response 1->1
- guard_phrasing: correct 50->60, wrong_tool_or_args 10->0
- val_single: correct 51->58, stall_no_response 2->2, wrong_tool_or_args 7->0
- val_chain2: correct 31->48, partial_plan 2->0, wrong_tool_or_args 15->0
- watch_gcd_78: correct 12->12, post_tool_loop 1->1, stall_no_response 7->7
- emerge_pairs: correct 33->60, partial_plan 8->0, wrong_tool_or_args 19->0
- emerge_verbal: correct 45->48, wrong_tool_or_args 3->0
- emerge_right: correct 24->32, partial_plan 5->3, post_tool_loop 0->1, wrong_tool_or_args 19->12
- emerge_chain3: correct 17->45, partial_plan 10->3, post_tool_loop 1->0, wrong_tool_or_args 20->0
- emerge_parallel: correct 20->31, partial_plan 8->5, wrong_tool_or_args 8->0
- emerge_word: correct 11->17, no_tool_call 3->0, partial_plan 15->12, post_tool_loop 1->0, ungrounded_correct 5->0, wrong_tool_or_args 13->19
- emerge_derived: correct 12->12, partial_plan 12->12

## Per-key (op pair / op) breakdown for emerge_* and val_chain2 (pre-RL -> step100, correct/n)

- val_chain2: add>gcd 0->2/2; add>mod 1->2/2; add>mul 2->2/2; add>sub 2->2/2; div>gcd 1->2/2; div>mod 2->2/2; div>mul 1->2/2; div>sub 2->2/2; gcd>add 2->2/2; gcd>div 2->2/2; gcd>gcd 2->2/2; gcd>mul 2->2/2; mod>add 1->2/2; mod>div 1->2/2; mod>mod 0->2/2; mod>sub 2->2/2; mul>add 2->2/2; mul>div 2->2/2; mul>gcd 1->2/2; mul>mul 2->2/2; sub>add 0->2/2; sub>div 0->2/2; sub>mod 1->2/2; sub>sub 0->2/2
- emerge_pairs: add>add 5->5/5; add>div 5->5/5; div>add 4->5/5; div>div 3->5/5; gcd>mod 0->5/5; gcd>sub 2->5/5; mod>gcd 0->5/5; mod>mul 4->5/5; mul>mod 5->5/5; mul>sub 5->5/5; sub>gcd 0->5/5; sub>mul 0->5/5
- emerge_verbal: add>gcd 2->2/2; add>mod 2->2/2; add>mul 2->2/2; add>sub 2->2/2; div>gcd 2->2/2; div>mod 2->2/2; div>mul 2->2/2; div>sub 2->2/2; gcd>add 2->2/2; gcd>div 2->2/2; gcd>gcd 2->2/2; gcd>mul 2->2/2; mod>add 2->2/2; mod>div 2->2/2; mod>mod 0->2/2; mod>sub 1->2/2; mul>add 2->2/2; mul>div 2->2/2; mul>gcd 2->2/2; mul>mul 2->2/2; sub>add 2->2/2; sub>div 2->2/2; sub>mod 2->2/2; sub>sub 2->2/2
- emerge_right: add>gcd 1->0/2; add>mod 0->1/2; add>mul 0->2/2; add>sub 1->2/2; div>gcd 1->0/2; div>mod 0->1/2; div>mul 0->2/2; div>sub 0->2/2; gcd>add 2->0/2; gcd>div 2->2/2; gcd>gcd 2->2/2; gcd>mul 2->2/2; mod>add 0->0/2; mod>div 2->1/2; mod>mod 2->1/2; mod>sub 1->1/2; mul>add 0->2/2; mul>div 2->2/2; mul>gcd 1->1/2; mul>mul 2->2/2; sub>add 1->1/2; sub>div 0->1/2; sub>mod 0->2/2; sub>sub 2->2/2
- emerge_chain3: add>gcd>div 0->1/1; add>gcd>gcd 0->1/1; add>mod>div 1->1/1; add>mod>sub 1->1/1; add>mul>add 0->1/1; add>mul>gcd 0->1/1; add>sub>mod 1->1/1; div>gcd>add 0->1/1; div>gcd>gcd 0->1/1; div>gcd>mul 0->0/1; div>mod>add 1->1/1; div>mod>div 0->0/1; div>mul>gcd 0->1/1; div>sub>div 0->2/2; div>sub>mod 0->1/1; gcd>add>mod 1->1/1; gcd>add>sub 1->1/1; gcd>div>mod 1->1/1; gcd>div>mul 0->1/1; gcd>gcd>add 1->1/1; gcd>gcd>div 1->1/1; gcd>gcd>gcd 1->1/1; gcd>mul>gcd 0->0/1; mod>add>sub 0->1/1; mod>div>mod 0->1/1; mod>div>mul 0->1/1; mod>div>sub 0->1/1; mod>sub>add 0->1/1; mod>sub>div 1->1/1; mod>sub>mod 0->1/1; mod>sub>sub 1->1/1; mul>add>gcd 0->1/1; mul>add>mul 1->1/1; mul>add>sub 1->1/1; mul>div>gcd 0->1/1; mul>div>mod 1->1/1; mul>div>mul 1->1/1; mul>mul>div 0->1/1; mul>mul>mul 1->1/1; sub>add>gcd 0->1/1; sub>add>mod 0->1/1; sub>add>sub 0->1/1; sub>div>gcd 0->1/1; sub>div>mul 0->1/1; sub>mod>div 0->1/1; sub>mod>sub 0->1/1; sub>sub>div 0->1/1
- emerge_parallel: add|add>add 2->2/2; add|add>gcd 0->2/2; add|add>mod 2->2/2; add|add>mul 2->2/2; add|add>sub 2->2/2; add|mul>add 1->1/1; add|mul>gcd 0->1/1; add|mul>mod 1->1/1; add|mul>mul 0->1/1; add|mul>sub 1->1/1; add|sub>add 0->0/2; add|sub>gcd 0->0/1; add|sub>mod 1->1/1; add|sub>mul 0->1/1; add|sub>sub 0->0/1; mul|mul>add 1->1/1; mul|mul>gcd 1->1/1; mul|mul>mod 1->1/1; mul|mul>mul 1->1/1; mul|mul>sub 1->1/1; mul|sub>add 0->1/1; mul|sub>gcd 1->1/1; mul|sub>mod 1->1/1; mul|sub>mul 1->1/1; mul|sub>sub 0->1/1; sub|sub>add 0->1/1; sub|sub>gcd 0->1/1; sub|sub>mod 0->1/1; sub|sub>mul 0->1/1; sub|sub>sub 0->0/1
- emerge_word: add>mul 0->0/6; add>sub 6->5/6; div>add 0->0/6; mul>add 4->6/6; mul>div 1->0/6; mul>mod 0->0/6; mul>sub 0->6/6; sub>mul 0->0/6
- emerge_derived: lcm 0->0/12; sq_add 12->12/12

## Selected sub-breakdowns

guard_gcd_call by digits: {2: (8, 8, 8), 3: (7, 7, 7), 4: (7, 7, 7), 5: (6, 6, 7), 6: (7, 7, 7)}
guard_heldout_v1 by key (pre->step100/n): {'div': (98, 98, 98), 'gcd': (81, 81, 91), 'mod': (52, 91, 91)}
emerge_word categories step100: {'wrong_tool_or_args': 19, 'correct': 17, 'partial_plan': 12}
