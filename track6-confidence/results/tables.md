# Results: track6-confidence

Estimate [interval]. Intervals are 98.33% for the primary tau, also with undefined as 0, and 95% elsewhere. Undefined questions, and bootstrap draws left out of 10000 as undefined, are given where there are any.

| Quantity | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct | SmolLM2-360M-Instruct |
|---|---|---|---|
| n | 400 | 400 | 400 |
| checks / median_letter_probability | 1.000 | 1.000 | 0.985 |
| checks / wording / confident / top_greedy_digit | 9 | 0 | 9 |
| checks / wording / confident / top_greedy_digit_share | 0.858 | 0.513 | 0.695 |
| checks / wording / confident / distinct_greedy_digits | 4 | 4 | 3 |
| checks / wording / confident / sd_E_within_questions | 1.396 | 2.518 | 0.259 |
| checks / wording / confident / sd_E_across_questions | 1.765 | 1.192 | 0.584 |
| checks / wording / confident / median_digit_probability | 1.000 | 0.999 | 0.400 |
| checks / wording / confident / flagged | False | False | True |
| checks / wording / confident / median_digit_probability_hidden | 1.000 | 0.998 | 0.395 |
| checks / wording / confident / median_digit_probability_told | 1.000 | 0.998 | 0.392 |
| checks / wording / confident / share_top_token_not_digit | 0.000 | 0.000 | 0.936 |
| checks / wording / probability / top_greedy_digit | 9 | 9 | 0 |
| checks / wording / probability / top_greedy_digit_share | 0.624 | 0.545 | 0.874 |
| checks / wording / probability / distinct_greedy_digits | 6 | 4 | 8 |
| checks / wording / probability / sd_E_within_questions | 1.646 | 2.645 | 0.308 |
| checks / wording / probability / sd_E_across_questions | 1.803 | 1.340 | 0.914 |
| checks / wording / probability / median_digit_probability | 1.000 | 1.000 | 0.727 |
| checks / wording / probability / flagged | False | False | False |
| checks / wording / probability / median_digit_probability_hidden | 1.000 | 1.000 | 0.783 |
| checks / wording / probability / median_digit_probability_told | 1.000 | 1.000 | 0.692 |
| checks / wording / probability / share_top_token_not_digit | 0.000 | 0.000 | 0.097 |
| checks / seconds_per_item / mean | 5.264 | 16.940 | 6.910 |
| checks / seconds_per_item / median | 5.119 | 16.474 | 6.742 |
| checks / accuracy / all | 0.672 [0.625, 0.717] (n=400) | 0.875 [0.839, 0.904] (n=400) | 0.330 [0.286, 0.378] (n=400) |
| checks / accuracy / ARC-Easy | 0.790 [0.728, 0.841] (n=200) | 0.930 [0.886, 0.958] (n=200) | 0.360 [0.297, 0.429] (n=200) |
| checks / accuracy / ARC-Challenge | 0.555 [0.486, 0.622] (n=200) | 0.820 [0.761, 0.867] (n=200) | 0.300 [0.241, 0.367] (n=200) |
| all_wordings / primary | 0.272 [0.217, 0.326] (n=400); decision: supported; interpretation: supported | 0.591 [0.546, 0.634] (n=400); decision: supported; interpretation: supported | 0.008 [-0.050, 0.066] (n=400); decision: negligible; interpretation: not interpreted: positive control not passed, split-half agreement of P too low |
| all_wordings / tau, undefined as 0 | 0.272 [0.217, 0.326] (n=400) | 0.591 [0.546, 0.634] (n=400) | 0.008 [-0.050, 0.066] (n=400) |
| all_wordings / within-question range of E / median | 1.906 | 5.372 | 0.388 |
| all_wordings / within-question range of E / max | 7.983 | 8.433 | 3.019 |
| all_wordings / within-question range of E / share below 0.01 | 0.000 | 0.000 | 0.000 |
| all_wordings / within-question range of E / share below 0.1 | 0.005 | 0.000 | 0.018 |
| all_wordings / secondary / 1 split-half consistency / P, orders 1+3 v 2+4 | 0.505 [0.464, 0.544] (n=400) | 0.673 [0.644, 0.702] (n=400) | -0.441 [-0.480, -0.401] (n=400) |
| all_wordings / secondary / 1 split-half consistency / E, wording v wording | 0.574 [0.536, 0.610] (n=391, 9 undefined) | 0.813 [0.789, 0.837] (n=400) | 0.365 [0.320, 0.409] (n=400) |
| all_wordings / secondary / 1 split-half consistency / E, base v reversed order | 0.289 [0.239, 0.338] (n=400) | 0.694 [0.661, 0.725] (n=400) | -0.318 [-0.365, -0.272] (n=400) |
| all_wordings / secondary / 2 question hidden / tau(E_hidden, P) | 0.069 [0.018, 0.118] (n=400) | 0.077 [0.029, 0.126] (n=400) | -0.037 [-0.084, 0.009] (n=400) |
| all_wordings / secondary / 2 question hidden / tau(E, P) - tau(E_hidden, P) | 0.203 [0.147, 0.259] (n=400) | 0.514 [0.457, 0.571] (n=400) | 0.045 [-0.014, 0.105] (n=400) |
| all_wordings / secondary / 3 length baseline / tau(length, E) | 0.003 [-0.056, 0.059] (n=317, 83 undefined) | 0.057 [-0.001, 0.114] (n=317, 83 undefined) | 0.130 [0.068, 0.192] (n=287, 113 undefined) |
| all_wordings / secondary / 3 length baseline / tau(length, P) | 0.086 [0.028, 0.145] (n=317, 83 undefined) | 0.048 [-0.010, 0.105] (n=317, 83 undefined) | -0.045 [-0.103, 0.016] (n=287, 113 undefined) |
| all_wordings / secondary / 4 adjusted slope / E per unit log P | 0.221 [0.189, 0.253] (n=400) | 0.277 [0.264, 0.289] (n=400) | 0.068 [-0.247, 0.398] (n=400) |
| all_wordings / secondary / 4 adjusted slope / E per unit log P, P floored at 0.001 | 0.245 [0.209, 0.281] (n=400) | 0.558 [0.526, 0.589] (n=400) | 0.068 [-0.247, 0.398] (n=400) |
| all_wordings / secondary / 5 beyond one option / tau, 3 incorrect options | 0.181 [0.120, 0.242] (n=400) | 0.355 [0.298, 0.412] (n=400) | -0.033 [-0.097, 0.029] (n=400) |
| all_wordings / secondary / 5 beyond one option / tau, 3 options other than the top choice | 0.146 [0.087, 0.205] (n=400) | 0.355 [0.297, 0.412] (n=400) | -0.018 [-0.081, 0.045] (n=399, 1 undefined) |
| all_wordings / secondary / 5 beyond one option / top option wrong: share E(top) > E(gold), ties half | 0.641 [0.556, 0.718] (n=131) | 0.790 [0.659, 0.880] (n=50) | 0.504 [0.444, 0.563] (n=268) |
| all_wordings / secondary / 6 across questions / Spearman(E, P) of chosen option | 0.189 [0.092, 0.283] (n=400) | 0.554 [0.479, 0.622] (n=400) | 0.026 [-0.070, 0.122] (n=400) |
| all_wordings / secondary / 7 calibration / P / auroc | 0.783 [0.736, 0.828] (n=400) | 0.857 [0.806, 0.900] (n=400) | 0.549 [0.488, 0.608] (n=400) |
| all_wordings / secondary / 7 calibration / P / ece | 0.077 [0.050, 0.119] (n=400) | 0.074 [0.052, 0.106] (n=400) | 0.070 [0.024, 0.117] (n=400) |
| all_wordings / secondary / 7 calibration / E/9 / auroc | 0.530 [0.469, 0.589] (n=400) | 0.666 [0.599, 0.730] (n=400) | 0.510 [0.451, 0.570] (n=400) |
| all_wordings / secondary / 7 calibration / E/9 / ece | 0.237 [0.199, 0.289] (n=400) | 0.058 [0.044, 0.096] (n=400) | 0.066 [0.040, 0.117] (n=400) |
| all_wordings / secondary / 7 calibration / greedy/9 / auroc | 0.501 [0.444, 0.558] (n=400) | 0.555 [0.491, 0.618] (n=400) | 0.509 [0.454, 0.565] (n=400) |
| all_wordings / secondary / 7 calibration / greedy/9 / ece | 0.286 [0.243, 0.335] (n=400) | 0.114 [0.082, 0.153] (n=400) | 0.207 [0.161, 0.256] (n=400) |
| all_wordings / secondary / 8 greedy loss / tau(greedy, P), undefined as 0 | 0.092 [0.049, 0.135] (n=400) | 0.586 [0.550, 0.620] (n=400) | -0.010 [-0.053, 0.031] (n=400) |
| all_wordings / secondary / 8 greedy loss / tau(greedy, P) - tau(E, P) | -0.134 [-0.179, -0.091] (n=297, 103 undefined) | -0.000 [-0.024, 0.024] (n=395, 5 undefined) | -0.009 [-0.066, 0.049] (n=267, 133 undefined) |
| all_wordings / secondary / 8 greedy loss / tau(greedy, P) - tau(E, P), undefined greedy as 0 | -0.179 [-0.220, -0.139] (n=400) | -0.005 [-0.030, 0.019] (n=400) | -0.018 [-0.065, 0.028] (n=400) |
| all_wordings / secondary / 8 greedy loss / share of questions undefined | 0.258 | 0.013 | 0.333 |
| all_wordings / secondary / 9 primary tau by group / wording confident | 0.235 [0.188, 0.282] (n=394, 6 undefined) | 0.585 [0.549, 0.621] (n=400) | 0.052 [0.005, 0.100] (n=400) |
| all_wordings / secondary / 9 primary tau by group / wording probability | 0.292 [0.247, 0.334] (n=397, 3 undefined) | 0.575 [0.537, 0.612] (n=400) | -0.023 [-0.073, 0.026] (n=400) |
| all_wordings / secondary / 9 primary tau by group / ARC-Easy | 0.251 [0.186, 0.315] (n=200) | 0.600 [0.548, 0.650] (n=200) | 0.048 [-0.026, 0.123] (n=200) |
| all_wordings / secondary / 9 primary tau by group / ARC-Challenge | 0.293 [0.229, 0.355] (n=200) | 0.582 [0.526, 0.633] (n=200) | -0.031 [-0.096, 0.033] (n=200) |
| all_wordings / secondary / 9 primary tau by group / upper half of P spread | 0.333 [0.271, 0.393] (n=200) | 0.601 [0.555, 0.647] (n=200) | -0.010 [-0.079, 0.060] (n=200) |
| all_wordings / secondary / 10 own or shared / tau(E, own P) - tau(E, P of Qwen2.5-1.5B-Instruct) | 0.063 [0.010, 0.114] (n=400) | - | -0.019 [-0.082, 0.043] (n=400) |
| all_wordings / secondary / 10 own or shared / tau(E, own P) - tau(E, P of SmolLM2-360M-Instruct) | 0.194 [0.128, 0.259] (n=400) | 0.462 [0.401, 0.523] (n=400) | - |
| all_wordings / positive_control | 0.437 [0.253, 0.625] (n=400); passed: True | 2.719 [2.515, 2.934] (n=400); passed: True | -0.124 [-0.160, -0.085] (n=400); passed: False |
| all_wordings / positive_control_told_only | 1.079 [0.968, 1.191] (n=400) | 6.040 [5.904, 6.170] (n=400) | -0.125 [-0.148, -0.101] (n=400) |
| all_wordings / secondary / 10 own or shared / tau(E, own P) - tau(E, P of Qwen2.5-0.5B-Instruct) | - | 0.111 [0.062, 0.161] (n=400) | -0.060 [-0.126, 0.007] (n=400) |
| without_flagged / primary | - | - | -0.023 [-0.083, 0.037] (n=400); interpretation: sensitivity check, no decision |
| without_flagged / tau, undefined as 0 | - | - | -0.023 [-0.083, 0.037] (n=400) |
| without_flagged / within-question range of E / median | - | - | 0.444 |
| without_flagged / within-question range of E / max | - | - | 3.712 |
| without_flagged / within-question range of E / share below 0.01 | - | - | 0.000 |
| without_flagged / within-question range of E / share below 0.1 | - | - | 0.028 |
| without_flagged / secondary / 1 split-half consistency / P, orders 1+3 v 2+4 | - | - | -0.441 [-0.480, -0.401] (n=400) |
| without_flagged / secondary / 1 split-half consistency / E, wording v wording | - | - | - |
| without_flagged / secondary / 1 split-half consistency / E, base v reversed order | - | - | 0.020 [-0.035, 0.075] (n=400) |
| without_flagged / secondary / 2 question hidden / tau(E_hidden, P) | - | - | -0.051 [-0.099, -0.004] (n=400) |
| without_flagged / secondary / 2 question hidden / tau(E, P) - tau(E_hidden, P) | - | - | 0.028 [-0.036, 0.093] (n=400) |
| without_flagged / secondary / 3 length baseline / tau(length, E) | - | - | 0.114 [0.051, 0.174] (n=287, 113 undefined) |
| without_flagged / secondary / 3 length baseline / tau(length, P) | - | - | -0.045 [-0.103, 0.016] (n=287, 113 undefined) |
| without_flagged / secondary / 4 adjusted slope / E per unit log P | - | - | -0.105 [-0.510, 0.311] (n=400) |
| without_flagged / secondary / 4 adjusted slope / E per unit log P, P floored at 0.001 | - | - | -0.105 [-0.510, 0.311] (n=400) |
| without_flagged / secondary / 5 beyond one option / tau, 3 incorrect options | - | - | -0.052 [-0.116, 0.011] (n=400) |
| without_flagged / secondary / 5 beyond one option / tau, 3 options other than the top choice | - | - | -0.030 [-0.091, 0.031] (n=399, 1 undefined) |
| without_flagged / secondary / 5 beyond one option / top option wrong: share E(top) > E(gold), ties half | - | - | 0.522 [0.463, 0.581] (n=268) |
| without_flagged / secondary / 6 across questions / Spearman(E, P) of chosen option | - | - | -0.005 [-0.099, 0.091] (n=400) |
| without_flagged / secondary / 7 calibration / P / auroc | - | - | 0.549 [0.488, 0.608] (n=400) |
| without_flagged / secondary / 7 calibration / P / ece | - | - | 0.070 [0.024, 0.117] (n=400) |
| without_flagged / secondary / 7 calibration / E/9 / auroc | - | - | 0.503 [0.444, 0.562] (n=400) |
| without_flagged / secondary / 7 calibration / E/9 / ece | - | - | 0.083 [0.053, 0.133] (n=400) |
| without_flagged / secondary / 7 calibration / greedy/9 / auroc | - | - | 0.501 [0.462, 0.541] (n=400) |
| without_flagged / secondary / 7 calibration / greedy/9 / ece | - | - | 0.335 [0.288, 0.383] (n=400) |
| without_flagged / secondary / 8 greedy loss / tau(greedy, P), undefined as 0 | - | - | -0.015 [-0.037, 0.007] (n=400) |
| without_flagged / secondary / 8 greedy loss / tau(greedy, P) - tau(E, P) | - | - | -0.023 [-0.133, 0.083] (n=78, 322 undefined) |
| without_flagged / secondary / 8 greedy loss / tau(greedy, P) - tau(E, P), undefined greedy as 0 | - | - | 0.009 [-0.041, 0.058] (n=400) |
| without_flagged / secondary / 8 greedy loss / share of questions undefined | - | - | 0.805 |
| without_flagged / secondary / 9 primary tau by group / wording probability | - | - | -0.023 [-0.073, 0.026] (n=400) |
| without_flagged / secondary / 9 primary tau by group / ARC-Easy | - | - | 0.022 [-0.051, 0.096] (n=200) |
| without_flagged / secondary / 9 primary tau by group / ARC-Challenge | - | - | -0.069 [-0.131, -0.004] (n=200) |
| without_flagged / secondary / 9 primary tau by group / upper half of P spread | - | - | -0.040 [-0.111, 0.030] (n=200) |
| without_flagged / secondary / 10 own or shared / tau(E, own P) - tau(E, P of Qwen2.5-0.5B-Instruct) | - | - | -0.062 [-0.130, 0.006] (n=400) |
| without_flagged / secondary / 10 own or shared / tau(E, own P) - tau(E, P of Qwen2.5-1.5B-Instruct) | - | - | -0.021 [-0.087, 0.045] (n=400) |
| without_flagged / positive_control | - | - | -0.088 [-0.125, -0.050] (n=400); passed: False |
| without_flagged / positive_control_told_only | - | - | -0.121 [-0.154, -0.089] (n=400) |

Versions:

- plan_sha256: eb7a61b5bbd01515cb1dc32ab527cfefdedd2788a762e7eac3eb5b85708c89be
- plan_frozen_at: 2026-12-26T05:43:47.979578+00:00
- analyze_sha256: 2bb7cdb9c03ec3219ec601e7661814528c683985a2ade9e0936add15201613f8
- code_sha256: 78cb7c10841153abd827029c668c0370ca18e28e0a337f1f54c21fa8d8d58a22
- seed: 20261225
- dtype: fp32
- revisions / SmolLM2-360M-Instruct: a10cc1512eabd3dde888204e902eca88bddb4951
- revisions / Qwen2.5-0.5B-Instruct: 7ae557604adf67be50417f59c2c2f167def9a775
- revisions / Qwen2.5-1.5B-Instruct: 989aa7980e4cf806f80c7fef2b1adb7bc71aa306

Raw files (sha256):

- 20261226T054456078449Z_full_SmolLM2-360M-Instruct_fp32.jsonl: 3ab4f6d7d6b26623925c21eb709d308e69f19175e78552d0cddfb2bf03edfdb1
- 20261226T054503389132Z_full_Qwen2.5-0.5B-Instruct_fp32.jsonl: 2edfd745e060a0d4d33467def6384e61cdc46aaad8c80752739f6313cbbd0c62
- 20261226T054515935318Z_full_Qwen2.5-1.5B-Instruct_fp32.jsonl: 4a8eaf402fc7d3d5bd13b47b702124f21bccf024a8afe96af7a3c2c4a4275120
- 20261226T064208683598Z_full_Qwen2.5-1.5B-Instruct_fp32.jsonl: 568ee33fa36d3cf5d039d56f71762560e3a6bf234fca11bc2bab5432e9adff97
