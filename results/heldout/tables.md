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
