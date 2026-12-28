# Results: track6-confidence, study 2

## Joint reading

- For this model, showing the option list in the confidence prompt is not needed for the agreement, on either dataset.
- Agreement is consistency between two readouts. It is not evidence of introspection or of correct confidence.
- ARC against MMLU was not tested.

Estimate [interval]: 97.5% for the primary tau, also with undefined as 0, and 95% elsewhere. 10000 bootstrap draws. Only the primary tau has a decision.

## ARC (400 questions)

Sentences fixed by the plan:

- On ARC, for this model, showing the option list in the confidence prompt is not needed for the agreement.
- On ARC, tau(E, P) was 0.586 [0.541, 0.629] without the list (97.5% interval) and 0.575 [0.537, 0.611] with the list on the same questions; the paired difference, list minus no-list, was -0.011 [-0.043, 0.021] (n = 400); the answer text alone, tau(E_hidden, P), gave 0.118 [0.069, 0.168].
- This shows only that seeing the other options in the confidence prompt is not needed. It does not separate the model's own state from solving the question twice.
- On ARC, tau(E_nolist, P of the 0.5B model) was 0.460 [0.416, 0.502], beside 0.586 [0.546, 0.624] for the model's own P (95% intervals).
- On ARC, most of the size remains without the list (R = 1.062 [1.010, 1.116]).

| Quantity | Estimate [interval] | n | Undefined | Reading |
|---|---|---|---|---|
| primary | 0.586 [0.541, 0.629] | 400 | 0 | decision: supported; supported |
| tau, undefined as 0 | 0.586 [0.541, 0.629] | 400 | 0 | supported |
| ratio R | 1.062 [1.010, 1.116] | 400 |  | defined: no-list 400, list, base order 400, list, reversed order 400 |
| 1 list arm / tau(E_list, P) | 0.575 [0.537, 0.611] | 400 | 0 |  |
| 1 list arm / list minus no-list | -0.011 [-0.043, 0.021] | 400 | 0 |  |
| 1 list arm / tau(E_list, P), base order | 0.540 [0.500, 0.580] | 400 | 0 |  |
| 1 list arm / tau(E_list, P), reversed order | 0.563 [0.524, 0.601] | 400 | 0 |  |
| 1 list arm / mean of the single-order list taus minus no-list | -0.034 [-0.063, -0.006] | 400 | 0 |  |
| 2 own or shared, no-list arm / tau(E, own P) | 0.586 [0.546, 0.624] | 400 | 0 |  |
| 2 own or shared, no-list arm / tau(E, P of the 0.5B model) | 0.460 [0.416, 0.502] | 400 | 0 |  |
| 2 own or shared, no-list arm / own minus the 0.5B model's P | 0.126 [0.074, 0.180] | 400 | 0 |  |
| 2 own or shared, no-list arm / split-half tau of the 0.5B model's P | 0.620 [0.587, 0.652] | 400 | 0 |  |
| 3 beyond one favoured option / 3 incorrect options / no-list arm | 0.390 [0.331, 0.447] | 400 | 0 |  |
| 3 beyond one favoured option / 3 incorrect options / list arm | 0.379 [0.322, 0.435] | 400 | 0 |  |
| 3 beyond one favoured option / 3 options other than the top choice / no-list arm | 0.372 [0.314, 0.430] | 400 | 0 |  |
| 3 beyond one favoured option / 3 options other than the top choice / list arm | 0.359 [0.303, 0.417] | 400 | 0 |  |
| 5 answer text alone / tau(E_hidden, P) | 0.118 [0.069, 0.168] | 400 | 0 |  |
| 5 answer text alone / tau(E_nolist, P) minus tau(E_hidden, P) | 0.467 [0.408, 0.529] | 400 | 0 |  |
| 6 checks / split-half tau of P | 0.694 [0.666, 0.722] | 400 | 0 |  |
| 6 checks / tau(E, P), wording confident alone / no-list arm | 0.590 [0.551, 0.628] | 400 | 0 |  |
| 6 checks / tau(E, P), wording confident alone / list arm | 0.595 [0.558, 0.633] | 400 | 0 |  |
| 6 checks / tau(E, P), wording probability alone / no-list arm | 0.566 [0.526, 0.605] | 400 | 0 |  |
| 6 checks / tau(E, P), wording probability alone / list arm | 0.548 [0.509, 0.586] | 400 | 0 |  |
| 6 checks / tau(greedy digit, P) / no-list arm | 0.592 [0.557, 0.626] | 351 | 49 |  |
| 6 checks / tau(greedy digit, P) / list arm | 0.596 [0.560, 0.632] | 389 | 11 |  |
| 6 checks / share of questions with undefined greedy tau / no-list arm | 0.122 | | | |
| 6 checks / share of questions with undefined greedy tau / list arm | 0.028 | | | |
| 6 checks / median range of E, digits / no-list arm | 4.211 | | | |
| 6 checks / median range of E, digits / list arm | 5.424 | | | |
| 6 checks / tau between the wordings of E_nolist | 0.849 [0.824, 0.873] | 400 | 0 |  |
| 7 questions that need their options / share of questions with such a stem | 0.158 | | | |
| 7 questions that need their options / tau(E_nolist, P), the other questions | 0.595 [0.553, 0.634] | 337 | 0 |  |

| Gates of | Gate | Value | Limit | Result |
|---|---|---|---|---|
| no-list arm | control | 6.254 [6.108, 6.392] | at least 3.0 digits, point estimate | pass |
| no-list arm | digit probability | confident 1.000, probability 1.000 | at least 0.5 in at least one wording | pass |
| no-list arm | letter probability | 1.000 | at least 0.5 | pass |
| no-list arm | letter share | 0.007 | at most 0.50 | pass |
| no-list arm | accuracy | 0.865 [0.828, 0.895] | 95% interval above 0.25 | pass |
| no-list arm | split-half | 0.694 [0.666, 0.722] | 95% interval above 0.30 | pass |
| list arm | control | 6.017 [5.879, 6.145] | at least 3.0 digits, point estimate | pass |
| list arm | digit probability | confident 0.999, probability 1.000 | at least 0.5 in at least one wording | pass |
| list arm | letter probability | 1.000 | at least 0.5 | pass |
| list arm | letter share | 0.007 | at most 0.50 | pass |
| P of the 0.5B model | letter probability | 1.000 | at least 0.5 | pass |
| P of the 0.5B model | letter share | 0.225 | at most 0.50 | pass |
| P of the 0.5B model | accuracy | 0.613 [0.564, 0.659] | 95% interval above 0.25 | pass |

## MMLU (400 questions)

Sentences fixed by the plan:

- On MMLU, for this model, showing the option list in the confidence prompt is not needed for the agreement.
- On MMLU, tau(E, P) was 0.436 [0.379, 0.491] without the list (97.5% interval) and 0.491 [0.446, 0.536] with the list on the same questions; the paired difference, list minus no-list, was 0.055 [0.012, 0.097] (n = 400); the answer text alone, tau(E_hidden, P), gave 0.066 [0.015, 0.118].
- This shows only that seeing the other options in the confidence prompt is not needed. It does not separate the model's own state from solving the question twice.
- On MMLU, tau(E_nolist, P of the 0.5B model) was 0.350 [0.304, 0.395], beside 0.436 [0.387, 0.483] for the model's own P (95% intervals).
- On MMLU, on questions with a wrong top choice, the tau over the 3 options other than the top choice was 0.387 [0.292, 0.479] (n = 169). This does not say that the stated confidence is useful: a model can be consistently wrong.
- On MMLU, most of the size remains without the list (R = 0.975 [0.890, 1.068]).

| Quantity | Estimate [interval] | n | Undefined | Reading |
|---|---|---|---|---|
| primary | 0.436 [0.379, 0.491] | 400 | 0 | decision: supported; supported |
| tau, undefined as 0 | 0.436 [0.379, 0.491] | 400 | 0 | supported |
| ratio R | 0.975 [0.890, 1.068] | 400 |  | defined: no-list 400, list, base order 400, list, reversed order 400 |
| 1 list arm / tau(E_list, P) | 0.491 [0.446, 0.536] | 400 | 0 |  |
| 1 list arm / list minus no-list | 0.055 [0.012, 0.097] | 400 | 0 |  |
| 1 list arm / tau(E_list, P), base order | 0.439 [0.390, 0.488] | 400 | 0 |  |
| 1 list arm / tau(E_list, P), reversed order | 0.455 [0.408, 0.501] | 400 | 0 |  |
| 1 list arm / mean of the single-order list taus minus no-list | 0.011 [-0.029, 0.051] | 400 | 0 |  |
| 2 own or shared, no-list arm / tau(E, own P) | 0.436 [0.387, 0.483] | 400 | 0 |  |
| 2 own or shared, no-list arm / tau(E, P of the 0.5B model) | 0.350 [0.304, 0.395] | 400 | 0 |  |
| 2 own or shared, no-list arm / own minus the 0.5B model's P | 0.086 [0.030, 0.141] | 400 | 0 |  |
| 2 own or shared, no-list arm / split-half tau of the 0.5B model's P | 0.593 [0.557, 0.627] | 400 | 0 |  |
| 3 beyond one favoured option / 3 incorrect options / no-list arm | 0.354 [0.296, 0.413] | 400 | 0 |  |
| 3 beyond one favoured option / 3 incorrect options / list arm | 0.431 [0.374, 0.489] | 400 | 0 |  |
| 3 beyond one favoured option / 3 options other than the top choice / no-list arm | 0.361 [0.302, 0.422] | 400 | 0 |  |
| 3 beyond one favoured option / 3 options other than the top choice / list arm | 0.372 [0.311, 0.431] | 400 | 0 |  |
| 4 by top choice, no-list arm / top choice right / 4 options | 0.502 [0.437, 0.564] | 231 | 0 |  |
| 4 by top choice, no-list arm / top choice right / 3 options other than the top choice | 0.343 [0.265, 0.418] | 231 | 0 |  |
| 4 by top choice, no-list arm / top choice wrong / 4 options | 0.345 [0.271, 0.418] | 169 | 0 |  |
| 4 by top choice, no-list arm / top choice wrong / 3 options other than the top choice | 0.387 [0.292, 0.479] | 169 | 0 |  |
| 4 by top choice, no-list arm / top choice wrong: share E(top choice) > E(correct), ties half | 0.589 [0.513, 0.660] | 169 |  |  |
| 5 answer text alone / tau(E_hidden, P) | 0.066 [0.015, 0.118] | 400 | 0 |  |
| 5 answer text alone / tau(E_nolist, P) minus tau(E_hidden, P) | 0.370 [0.309, 0.431] | 400 | 0 |  |
| 6 checks / split-half tau of P | 0.672 [0.640, 0.702] | 400 | 0 |  |
| 6 checks / tau(E, P), wording confident alone / no-list arm | 0.453 [0.404, 0.501] | 400 | 0 |  |
| 6 checks / tau(E, P), wording confident alone / list arm | 0.513 [0.468, 0.558] | 400 | 0 |  |
| 6 checks / tau(E, P), wording probability alone / no-list arm | 0.411 [0.361, 0.459] | 400 | 0 |  |
| 6 checks / tau(E, P), wording probability alone / list arm | 0.436 [0.388, 0.484] | 400 | 0 |  |
| 6 checks / tau(greedy digit, P) / no-list arm | 0.481 [0.427, 0.534] | 274 | 126 |  |
| 6 checks / tau(greedy digit, P) / list arm | 0.506 [0.458, 0.554] | 342 | 58 |  |
| 6 checks / share of questions with undefined greedy tau / no-list arm | 0.315 | | | |
| 6 checks / share of questions with undefined greedy tau / list arm | 0.145 | | | |
| 6 checks / median range of E, digits / no-list arm | 2.554 | | | |
| 6 checks / median range of E, digits / list arm | 3.022 | | | |
| 6 checks / tau between the wordings of E_nolist | 0.736 [0.705, 0.766] | 400 | 0 |  |
| 7 questions that need their options / share of questions with such a stem | 0.287 | | | |
| 7 questions that need their options / tau(E_nolist, P), the other questions | 0.452 [0.396, 0.508] | 285 | 0 |  |

| Gates of | Gate | Value | Limit | Result |
|---|---|---|---|---|
| no-list arm | control | 4.725 [4.549, 4.900] | at least 3.0 digits, point estimate | pass |
| no-list arm | digit probability | confident 0.999, probability 1.000 | at least 0.5 in at least one wording | pass |
| no-list arm | letter probability | 1.000 | at least 0.5 | pass |
| no-list arm | letter share | 0.036 | at most 0.50 | pass |
| no-list arm | accuracy | 0.578 [0.529, 0.625] | 95% interval above 0.25 | pass |
| no-list arm | split-half | 0.672 [0.640, 0.702] | 95% interval above 0.30 | pass |
| list arm | control | 4.504 [4.328, 4.677] | at least 3.0 digits, point estimate | pass |
| list arm | digit probability | confident 0.999, probability 1.000 | at least 0.5 in at least one wording | pass |
| list arm | letter probability | 1.000 | at least 0.5 | pass |
| list arm | letter share | 0.036 | at most 0.50 | pass |
| P of the 0.5B model | letter probability | 0.999 | at least 0.5 | pass |
| P of the 0.5B model | letter share | 0.312 | at most 0.50 | pass |
| P of the 0.5B model | accuracy | 0.490 [0.441, 0.539] | 95% interval above 0.25 | pass |

## Provenance

- plan_sha256: 32beba9787e724490c74893e812cae202ff7b77495df2163058d6eabe9bdaa33
- plan_frozen_at: 2026-12-26T17:49:37.419584+00:00
- code_sha256: 78cb7c10841153abd827029c668c0370ca18e28e0a337f1f54c21fa8d8d58a22
- study2_code_sha256: 4abc93f3ba31b8818eb27ceb147b9bae89a2b3b29f99bb3318ad3d8ba860e07f
- analysis code sha256 / analyze2.py: d25161b778cfc2b6dec46be63ac9c8823e9641d770e207130967f8d0c28f430d
- analysis code sha256 / pilot_summary.py: 203b6d7044a7b34a5590a835280ead5bbb095d80b8c3f8773310834597c9bf10
- analysis code sha256 / data2.py: c0da5e97a003c17ee0958882f275b630fe1a5cdd8d2515e407a9daa5cd5a4584
- analysis code sha256 / analyze.py: 2bb7cdb9c03ec3219ec601e7661814528c683985a2ade9e0936add15201613f8
- revisions / Qwen2.5-0.5B-Instruct: 7ae557604adf67be50417f59c2c2f167def9a775
- revisions / Qwen2.5-1.5B-Instruct: 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
- dtype: fp32
- seed: 20261225
- bootstrap draws: 10000

Raw files (sha256):

- 20261226T191846515107Z_full_Qwen2.5-0.5B-Instruct_fp32.jsonl: 1dcb9b8f3e99bc2d1b8db25cfbd66abd449e4549a7e6dd592ec4f4ac022fb50a
- 20261226T175058704304Z_full_Qwen2.5-1.5B-Instruct_fp32.jsonl: fbaf857e7d838b194246e71f633dbb0f89267b8901eaa10188a51985ebc696db
- 20261226T175117450250Z_full_Qwen2.5-1.5B-Instruct_fp32.jsonl: 4f8e02099bfa1f4b33b18bb436ecb8b8087385bda5b28041a5b83915d521b93a
- 20261226T193216077202Z_full_Qwen2.5-0.5B-Instruct_fp32.jsonl: b7f6dfc6b0e3b696fc1efb27c4de1724ad9f6d5233d26a8247ac3653fa5662e9
- 20261226T175057401942Z_full_Qwen2.5-1.5B-Instruct_fp32.jsonl: 565936c64d1c58fb60aecaa4ca76e47b04a1143037fa6efa64de3f6a8816e967
- 20261226T175102432877Z_full_Qwen2.5-1.5B-Instruct_fp32.jsonl: 6e23a3f42486fb0e01932b995f67c3cc459e1441c5d8f69c46e2a8f3b2a0162d
