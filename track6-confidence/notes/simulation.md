# Simulation of the primary analysis

Synthetic data only; no model output was read. It checks plan.md sections 5 and 9.

From ai-studies/ (one process, one thread):
```
python -m shared.heavyjob ./track6-confidence/.venv/Scripts/python.exe track6-confidence/code/simulate.py
```
It uses `tau_b` (with the plan's tie limits `TIE_E` and `TIE_P`), `mean`, `resamples`, `boot` and `decide` from analyze.py. Many
studies are bootstrapped at once for speed, and the script stops if that differs from `boot`. All numbers are in
results/simulation.json.

## Conclusions

Run on 2026-12-26 against the draft plan.md, sections 5 and 9 (about 4 minutes, one thread).

1. **The interval works.** Coverage of the 98.33% interval is 98.26% over all 112 cells, and 98.1% to 98.4% per scenario and n.
2. **The decision rule works.** At a true mean of exactly 0.10, "supported" is wrongly called in 0.7% to 1.2% of studies (average
   0.89%, target 0.83%) and "negligible" in 0% to 1.3%. "Negative" was never called at a true mean of 0 or more.
3. **Precision at n = 400.**

   | Scenario | SD of tau at mean 0.10 | Half-width | Mean for 80% power | "Negligible": always below / never above | P(negligible) at true mean 0 |
   |---|---|---|---|---|---|
   | simple | 0.49 | 0.058 | 0.178 | 0.037 / 0.045 | 91% |
   | mixed | 0.55 | 0.065 | 0.188 | 0.031 / 0.039 | 78% |
   | wide | 0.65 | 0.077 | 0.206 | 0.017 / 0.029 | 50% |
   | near-constant, 40% undefined | 0.53 | 0.082 | 0.210 | 0.010 / 0.024 | 36% |

   A true mean of 0.15 is usually "inconclusive": "supported" is called in 17% to 38% of studies. At n = 600 the half-width is
   0.048 to 0.067, the mean for 80% power 0.165 to 0.189, and P(negligible) at 0 is 74% to 99%.
4. **Leaving out undefined questions can bias the mean.** If being undefined is unrelated to tau, the shift is at most 0.011,
   even with 40% undefined. If they are related, it is large: with 21% undefined and a correlation of 0.5, a true mean of 0.10
   becomes 0.156 and is called "supported" in 31% of studies; with 40% undefined, 0.193 and 62%. The opposite relation lowers the
   mean (0.062 and 0.023 in the same two cases). Counting undefined questions as 0 pulls the mean towards 0. It does not remove
   the bias, so it is only a sensitivity check.
5. **With the tie limit, a question is undefined only if E moves less than 0.01 of a digit.** The undefined count therefore
   does not show stated confidence that is merely close to constant; the share of questions with an E range below 0.1 does.

n = 500 is not in the grid only because adding it would have lengthened this simulation script by about 32%, more than the quarter set
as a limit for the script. That limit has nothing to do with the run time of the study, which plan.md section 9 covers.

6. **The two taus of plan.md 6.5** (one-off check on 2026-12-26, 400,000 synthetic questions, not part of simulate.py). If E picks out
   only the top-P option in 40% of questions and is random otherwise, mean tau is 0.20. Over the 3 incorrect options it is 0.16, 0.14,
   0.11 and 0.05 at an accuracy of 40%, 50%, 60% and 80%. Over the 3 options other than the top choice it is 0.00 at each. The SD of tau for
   random rankings of 3 options is 0.64, so the 95% half-width at n = 400 is 0.062 to 0.063.

## Scenarios and limits

- `simple`: the same agreement for every question. `mixed`: adds an SD of 0.3 in agreement between questions. `wide`: 0.5
  instead of 0.3. None of these three has undefined questions to speak of. `near-constant`: `mixed` with stated confidence moving
  so little (about a hundredth of a digit) that 40% are undefined.
- E is the expected digit from 0 to 9, not rounded, and log P is natural log, as in analyze.py. The earlier version rounded E to
  steps of 0.25 to make ties. Ties now come from the limits alone, so the `near-constant` scale went from 0.05 to 0.0029 to keep
  40% undefined, and the scales behind Table 3 are 0.0095, 0.0047 and 0.0029 (6%, 21% and 40% undefined). `mixed` and `wide`
  had about 1% undefined before and have almost none now.
- The scenarios are assumptions, not estimates from any model. Scores are normal and questions are independent.
- Monte Carlo standard error, with 2,000 studies per cell: at most 1.1 points for a decision probability, 0.29 points for one
  coverage value, 0.11 for coverage pooled over the 7 means, and 0.2 for an error rate at the margin.

## The old pilot rule

The draft plan chose n from the SD of tau in a 40-question pilot (400, raised only if the SD was above 0.58). A simulation on
2026-12-25 (rounded E, exact ties) found two faults. It ignored undefined questions unless the SD was high: with 40% undefined, 57%
to 68% of pilots kept n = 400, although more than 800 questions were needed for a half-width of 0.06. And for a moderate true SD
(0.55 to 0.56) it was close to a coin toss: one model raised n in 25% to 34% of pilots, at least one of three in 58% to 71%. For
random rankings the pilot SD was above 0.5 in 41% of pilots (97.5th percentile 0.578). This is why n is now fixed. That part of the
script has been removed.

<!-- Everything below this line is written by code/simulate.py -->

## Table 1. Coverage and section 9 quantities

Coverage is pooled over the 7 true means. The last two columns are the estimate below which every simulated study was negligible, and above which none was.

| scenario | n | coverage | half-width | false supported at 0.10 | false negligible at 0.10 | mean for 80% power | P(negligible) at 0 | always negligible below | never above |
|---|---|---|---|---|---|---|---|---|---|
| simple | 200 | 98.24% | 0.082 | 0.90% | 1.30% | 0.211 | 38.0% | 0.007 | 0.026 |
| simple | 300 | 98.26% | 0.067 | 0.80% | 0.50% | 0.191 | 73.0% | 0.025 | 0.036 |
| simple | 400 | 98.35% | 0.058 | 1.05% | 0.60% | 0.178 | 90.6% | 0.037 | 0.045 |
| simple | 600 | 98.31% | 0.048 | 1.00% | 1.05% | 0.165 | 99.4% | 0.050 | 0.055 |
| mixed | 200 | 98.31% | 0.092 | 0.70% | 0.50% | 0.226 | 13.2% | 0.000 | 0.015 |
| mixed | 300 | 98.34% | 0.076 | 0.70% | 1.00% | 0.203 | 55.6% | 0.017 | 0.029 |
| mixed | 400 | 98.31% | 0.065 | 0.90% | 0.55% | 0.188 | 78.3% | 0.031 | 0.039 |
| mixed | 600 | 98.26% | 0.053 | 0.80% | 0.80% | 0.173 | 95.7% | 0.043 | 0.049 |
| wide | 200 | 98.16% | 0.109 | 0.75% | 0.00% | 0.247 | 0.0% | 0.000 | - |
| wide | 300 | 98.29% | 0.089 | 1.00% | 0.65% | 0.219 | 21.6% | 0.004 | 0.016 |
| wide | 400 | 98.23% | 0.077 | 1.10% | 0.75% | 0.206 | 50.3% | 0.017 | 0.029 |
| wide | 600 | 98.11% | 0.063 | 0.75% | 0.55% | 0.184 | 84.0% | 0.033 | 0.041 |
| near-constant | 200 | 98.24% | 0.116 | 0.75% | 0.00% | 0.253 | 0.0% | 0.000 | - |
| near-constant | 300 | 98.33% | 0.095 | 0.90% | 0.30% | 0.225 | 8.2% | 0.000 | 0.012 |
| near-constant | 400 | 98.08% | 0.082 | 1.20% | 0.60% | 0.210 | 36.1% | 0.010 | 0.024 |
| near-constant | 600 | 98.35% | 0.067 | 0.95% | 1.00% | 0.189 | 74.5% | 0.028 | 0.037 |

## Table 2. Decision probabilities

### simple

| n | true mean | coverage | supported | negligible | negative | inconclusive |
|---|---|---|---|---|---|---|
| 200 | 0.00 | 98.55% | 0.0% | 38.0% | 0.0% | 62.0% |
| 200 | 0.05 | 98.50% | 0.0% | 13.6% | 0.0% | 86.5% |
| 200 | 0.10 | 97.80% | 0.9% | 1.3% | 0.0% | 97.8% |
| 200 | 0.15 | 98.20% | 17.9% | 0.0% | 0.0% | 82.0% |
| 200 | 0.20 | 98.20% | 70.6% | 0.0% | 0.0% | 29.4% |
| 200 | 0.25 | 98.35% | 97.0% | 0.0% | 0.0% | 3.0% |
| 200 | 0.30 | 98.05% | 100.0% | 0.0% | 0.0% | 0.0% |
| 300 | 0.00 | 98.00% | 0.0% | 73.0% | 0.0% | 27.1% |
| 300 | 0.05 | 98.05% | 0.0% | 25.9% | 0.0% | 74.1% |
| 300 | 0.10 | 98.70% | 0.8% | 0.5% | 0.0% | 98.7% |
| 300 | 0.15 | 98.70% | 27.9% | 0.0% | 0.0% | 72.1% |
| 300 | 0.20 | 98.30% | 87.8% | 0.0% | 0.0% | 12.2% |
| 300 | 0.25 | 98.10% | 99.9% | 0.0% | 0.0% | 0.1% |
| 300 | 0.30 | 98.00% | 100.0% | 0.0% | 0.0% | 0.0% |
| 400 | 0.00 | 98.35% | 0.0% | 90.6% | 0.0% | 9.4% |
| 400 | 0.05 | 98.25% | 0.0% | 34.8% | 0.0% | 65.2% |
| 400 | 0.10 | 98.35% | 1.1% | 0.6% | 0.0% | 98.4% |
| 400 | 0.15 | 98.15% | 38.2% | 0.0% | 0.0% | 61.8% |
| 400 | 0.20 | 98.60% | 96.2% | 0.0% | 0.0% | 3.9% |
| 400 | 0.25 | 98.50% | 100.0% | 0.0% | 0.0% | 0.0% |
| 400 | 0.30 | 98.25% | 100.0% | 0.0% | 0.0% | 0.0% |
| 600 | 0.00 | 98.80% | 0.0% | 99.4% | 0.0% | 0.6% |
| 600 | 0.05 | 98.30% | 0.0% | 55.5% | 0.0% | 44.5% |
| 600 | 0.10 | 97.95% | 1.0% | 1.1% | 0.0% | 98.0% |
| 600 | 0.15 | 97.80% | 53.8% | 0.0% | 0.0% | 46.2% |
| 600 | 0.20 | 98.35% | 99.6% | 0.0% | 0.0% | 0.4% |
| 600 | 0.25 | 98.15% | 100.0% | 0.0% | 0.0% | 0.0% |
| 600 | 0.30 | 98.85% | 100.0% | 0.0% | 0.0% | 0.0% |

### mixed

| n | true mean | coverage | supported | negligible | negative | inconclusive |
|---|---|---|---|---|---|---|
| 200 | 0.00 | 98.55% | 0.0% | 13.2% | 0.0% | 86.8% |
| 200 | 0.05 | 98.10% | 0.0% | 5.9% | 0.0% | 94.0% |
| 200 | 0.10 | 98.45% | 0.7% | 0.5% | 0.0% | 98.8% |
| 200 | 0.15 | 98.25% | 14.2% | 0.1% | 0.0% | 85.8% |
| 200 | 0.20 | 98.70% | 58.8% | 0.0% | 0.0% | 41.2% |
| 200 | 0.25 | 98.25% | 92.5% | 0.0% | 0.0% | 7.5% |
| 200 | 0.30 | 97.85% | 99.6% | 0.0% | 0.0% | 0.4% |
| 300 | 0.00 | 98.35% | 0.0% | 55.6% | 0.0% | 44.4% |
| 300 | 0.05 | 98.50% | 0.0% | 19.6% | 0.0% | 80.4% |
| 300 | 0.10 | 98.25% | 0.7% | 1.0% | 0.0% | 98.3% |
| 300 | 0.15 | 98.50% | 21.4% | 0.0% | 0.0% | 78.5% |
| 300 | 0.20 | 98.30% | 76.5% | 0.0% | 0.0% | 23.4% |
| 300 | 0.25 | 98.20% | 99.3% | 0.0% | 0.0% | 0.7% |
| 300 | 0.30 | 98.25% | 100.0% | 0.0% | 0.0% | 0.0% |
| 400 | 0.00 | 98.10% | 0.0% | 78.3% | 0.0% | 21.7% |
| 400 | 0.05 | 98.10% | 0.0% | 29.0% | 0.0% | 71.0% |
| 400 | 0.10 | 98.55% | 0.9% | 0.5% | 0.0% | 98.6% |
| 400 | 0.15 | 97.90% | 27.3% | 0.0% | 0.0% | 72.8% |
| 400 | 0.20 | 98.80% | 90.4% | 0.0% | 0.0% | 9.6% |
| 400 | 0.25 | 97.85% | 99.9% | 0.0% | 0.0% | 0.1% |
| 400 | 0.30 | 98.90% | 100.0% | 0.0% | 0.0% | 0.0% |
| 600 | 0.00 | 97.75% | 0.0% | 95.7% | 0.0% | 4.3% |
| 600 | 0.05 | 98.10% | 0.0% | 44.1% | 0.0% | 55.9% |
| 600 | 0.10 | 98.40% | 0.8% | 0.8% | 0.0% | 98.4% |
| 600 | 0.15 | 98.55% | 42.4% | 0.0% | 0.0% | 57.6% |
| 600 | 0.20 | 98.10% | 97.9% | 0.0% | 0.0% | 2.1% |
| 600 | 0.25 | 98.45% | 100.0% | 0.0% | 0.0% | 0.0% |
| 600 | 0.30 | 98.45% | 100.0% | 0.0% | 0.0% | 0.0% |

### wide

| n | true mean | coverage | supported | negligible | negative | inconclusive |
|---|---|---|---|---|---|---|
| 200 | 0.00 | 98.30% | 0.0% | 0.0% | 0.0% | 100.0% |
| 200 | 0.05 | 97.90% | 0.0% | 0.0% | 0.0% | 100.0% |
| 200 | 0.10 | 98.50% | 0.8% | 0.0% | 0.0% | 99.2% |
| 200 | 0.15 | 97.65% | 10.6% | 0.0% | 0.0% | 89.4% |
| 200 | 0.20 | 98.75% | 41.0% | 0.0% | 0.0% | 59.0% |
| 200 | 0.25 | 98.20% | 81.5% | 0.0% | 0.0% | 18.4% |
| 200 | 0.30 | 97.85% | 97.7% | 0.0% | 0.0% | 2.4% |
| 300 | 0.00 | 98.45% | 0.0% | 21.6% | 0.0% | 78.3% |
| 300 | 0.05 | 98.35% | 0.0% | 9.8% | 0.0% | 90.1% |
| 300 | 0.10 | 98.25% | 1.0% | 0.7% | 0.0% | 98.4% |
| 300 | 0.15 | 97.85% | 15.2% | 0.1% | 0.0% | 84.8% |
| 300 | 0.20 | 98.40% | 62.6% | 0.0% | 0.0% | 37.4% |
| 300 | 0.25 | 98.55% | 95.8% | 0.0% | 0.0% | 4.2% |
| 300 | 0.30 | 98.15% | 100.0% | 0.0% | 0.0% | 0.1% |
| 400 | 0.00 | 98.60% | 0.0% | 50.3% | 0.0% | 49.7% |
| 400 | 0.05 | 97.95% | 0.1% | 16.7% | 0.0% | 83.3% |
| 400 | 0.10 | 98.15% | 1.1% | 0.8% | 0.0% | 98.2% |
| 400 | 0.15 | 98.00% | 20.1% | 0.0% | 0.0% | 79.9% |
| 400 | 0.20 | 98.15% | 74.1% | 0.0% | 0.0% | 25.9% |
| 400 | 0.25 | 98.40% | 99.0% | 0.0% | 0.0% | 1.1% |
| 400 | 0.30 | 98.35% | 100.0% | 0.0% | 0.0% | 0.1% |
| 600 | 0.00 | 97.80% | 0.0% | 84.0% | 0.0% | 16.0% |
| 600 | 0.05 | 98.00% | 0.0% | 30.7% | 0.0% | 69.3% |
| 600 | 0.10 | 98.70% | 0.8% | 0.5% | 0.0% | 98.7% |
| 600 | 0.15 | 98.15% | 31.3% | 0.0% | 0.0% | 68.7% |
| 600 | 0.20 | 98.65% | 92.6% | 0.0% | 0.0% | 7.4% |
| 600 | 0.25 | 97.40% | 99.9% | 0.0% | 0.0% | 0.1% |
| 600 | 0.30 | 98.10% | 100.0% | 0.0% | 0.0% | 0.0% |

### near-constant

| n | true mean | coverage | supported | negligible | negative | inconclusive |
|---|---|---|---|---|---|---|
| 200 | 0.00 | 98.40% | 0.0% | 0.0% | 0.0% | 100.0% |
| 200 | 0.05 | 97.90% | 0.0% | 0.0% | 0.0% | 100.0% |
| 200 | 0.10 | 98.45% | 0.8% | 0.0% | 0.0% | 99.2% |
| 200 | 0.15 | 98.35% | 8.7% | 0.0% | 0.0% | 91.3% |
| 200 | 0.20 | 98.25% | 39.3% | 0.0% | 0.0% | 60.7% |
| 200 | 0.25 | 98.00% | 78.0% | 0.0% | 0.0% | 22.1% |
| 200 | 0.30 | 98.35% | 96.5% | 0.0% | 0.0% | 3.5% |
| 300 | 0.00 | 98.20% | 0.0% | 8.2% | 0.0% | 91.8% |
| 300 | 0.05 | 98.50% | 0.1% | 3.3% | 0.0% | 96.7% |
| 300 | 0.10 | 98.25% | 0.9% | 0.3% | 0.0% | 98.8% |
| 300 | 0.15 | 98.45% | 12.2% | 0.0% | 0.0% | 87.8% |
| 300 | 0.20 | 98.30% | 59.7% | 0.0% | 0.0% | 40.3% |
| 300 | 0.25 | 98.00% | 92.2% | 0.0% | 0.0% | 7.8% |
| 300 | 0.30 | 98.60% | 99.9% | 0.0% | 0.0% | 0.1% |
| 400 | 0.00 | 98.00% | 0.0% | 36.1% | 0.0% | 63.9% |
| 400 | 0.05 | 98.10% | 0.0% | 13.4% | 0.0% | 86.7% |
| 400 | 0.10 | 98.10% | 1.2% | 0.6% | 0.0% | 98.2% |
| 400 | 0.15 | 98.45% | 16.5% | 0.0% | 0.0% | 83.5% |
| 400 | 0.20 | 97.80% | 70.5% | 0.0% | 0.0% | 29.5% |
| 400 | 0.25 | 98.15% | 98.1% | 0.0% | 0.0% | 1.9% |
| 400 | 0.30 | 97.95% | 100.0% | 0.0% | 0.0% | 0.1% |
| 600 | 0.00 | 98.20% | 0.0% | 74.5% | 0.0% | 25.6% |
| 600 | 0.05 | 98.55% | 0.0% | 27.0% | 0.0% | 73.0% |
| 600 | 0.10 | 98.05% | 0.9% | 1.0% | 0.0% | 98.0% |
| 600 | 0.15 | 98.50% | 28.0% | 0.0% | 0.0% | 72.0% |
| 600 | 0.20 | 98.55% | 89.7% | 0.0% | 0.0% | 10.3% |
| 600 | 0.25 | 98.40% | 100.0% | 0.0% | 0.0% | 0.1% |
| 600 | 0.30 | 98.20% | 100.0% | 0.0% | 0.0% | 0.0% |

## Table 3. Undefined questions related to tau

`link` is the correlation between a question's agreement and the log spread of its stated confidence. The true mean is over all questions, without tie limits.

| link | true mean, all | undefined | mean, defined only | shift | MC SE | mean, undefined as 0 | supported, n=400 | coverage of true mean, n=400 |
|---|---|---|---|---|---|---|---|---|
| -0.5 | 0.10 | 5.6% | 0.096 | -0.004 | 0.0013 | 0.090 | 0.5% | 98.3% |
| -0.5 | 0.20 | 5.6% | 0.200 | -0.000 | 0.0012 | 0.189 | - | - |
| 0.0 | 0.10 | 5.7% | 0.107 | +0.007 | 0.0013 | 0.101 | 1.6% | 98.0% |
| 0.0 | 0.20 | 5.6% | 0.211 | +0.011 | 0.0013 | 0.199 | - | - |
| 0.5 | 0.10 | 5.6% | 0.118 | +0.018 | 0.0013 | 0.112 | 3.8% | 96.2% |
| 0.5 | 0.20 | 5.7% | 0.225 | +0.025 | 0.0012 | 0.213 | - | - |
| 0.9 | 0.10 | 5.7% | 0.128 | +0.028 | 0.0013 | 0.121 | 8.3% | 91.7% |
| 0.9 | 0.20 | 5.8% | 0.235 | +0.035 | 0.0012 | 0.222 | - | - |
| -0.5 | 0.10 | 21.0% | 0.062 | -0.038 | 0.0014 | 0.049 | 0.0% | 85.2% |
| -0.5 | 0.20 | 20.8% | 0.167 | -0.033 | 0.0013 | 0.133 | - | - |
| 0.0 | 0.10 | 20.9% | 0.105 | +0.005 | 0.0014 | 0.083 | 1.0% | 98.8% |
| 0.0 | 0.20 | 21.2% | 0.211 | +0.011 | 0.0013 | 0.167 | - | - |
| 0.5 | 0.10 | 21.1% | 0.156 | +0.056 | 0.0014 | 0.123 | 30.9% | 69.1% |
| 0.5 | 0.20 | 21.0% | 0.261 | +0.061 | 0.0013 | 0.206 | - | - |
| 0.9 | 0.10 | 21.2% | 0.192 | +0.092 | 0.0013 | 0.151 | 74.8% | 25.2% |
| 0.9 | 0.20 | 20.8% | 0.302 | +0.102 | 0.0013 | 0.239 | - | - |
| -0.5 | 0.10 | 40.1% | 0.023 | -0.077 | 0.0015 | 0.014 | 0.0% | 58.1% |
| -0.5 | 0.20 | 40.3% | 0.129 | -0.071 | 0.0015 | 0.077 | - | - |
| 0.0 | 0.10 | 40.1% | 0.105 | +0.005 | 0.0015 | 0.063 | 1.4% | 97.9% |
| 0.0 | 0.20 | 40.3% | 0.210 | +0.010 | 0.0015 | 0.126 | - | - |
| 0.5 | 0.10 | 40.1% | 0.193 | +0.093 | 0.0015 | 0.115 | 61.7% | 38.3% |
| 0.5 | 0.20 | 40.1% | 0.295 | +0.095 | 0.0014 | 0.177 | - | - |
| 0.9 | 0.10 | 39.9% | 0.267 | +0.167 | 0.0014 | 0.161 | 99.7% | 0.4% |
| 0.9 | 0.20 | 39.7% | 0.373 | +0.173 | 0.0013 | 0.225 | - | - |
