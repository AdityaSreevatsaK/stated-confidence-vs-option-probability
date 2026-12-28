# Study 2: power and precision by simulation

2,000 simulated studies per cell, 10,000 bootstrap draws each, fixed seed. No pilot file was read. All numbers are in simulation.json.

## What this says for the plan
- **n = 400 per dataset is enough for a clear yes.** A true mean of 0.18 to 0.20 gives 80% power for one test, and at 0.25 both tests are supported in at
  least 98% of studies. The 97.5% half-width is 0.06 to 0.07. n = 500 lowers the mean needed by only about 0.01; n = 300 raises it by about 0.01.
- **A true mean of 0.05 to 0.15 will usually be inconclusive** (61% to 98% of studies). At exactly 0.10 each wrong label comes up in at most 1.5%, and at least one false
  "supported" in the two tests in about 3% (nominal at most 2.5%; the Monte Carlo error is about 0.5 points).
- **"Negligible" is not assured even at a true mean of 0:** 94%, 85% or 61% of studies, depending on how much agreement varies between questions.
- **List minus no-list:** half-width 0.03 to 0.06. "Same question" lets the no-list arm keep study 1's exact tau in a share of questions, so the difference is 0
  there: this is optimistic. "Unrelated" pairs questions at random: this is conservative unless the two arms are negatively related. Plan with 0.06.
- **Own P minus the other model's P:** half-width 0.05, so a true difference of about 0.07 is needed for 80% power to show it is above 0.
- **What the design cannot settle:** tau where the top choice is wrong on ARC (about 50 questions, half-width 0.11 to 0.14); 3-option taus below about 0.10 in the smaller
  MMLU subset; and whether a low tau on MMLU is weak agreement or noise in P. With a split-half tau of 0.30, a latent 0.59 would show as 0.36 and a latent 0.30 as 0.20.
- **Accuracy gate:** safe if true accuracy is 35% or more, about 65% at 30%, 8% at 26%. The pilot's MMLU interval (26% to 55%) does not exclude a failure.
- **Two prompts instead of four** cost study 1 about 0.02 in tau (exploratory, with the list shown). So averaging fewer prompts
  alone is unlikely to explain a much lower no-list tau.
- **Limits:** the SD of tau on MMLU and without the list is unknown; the scenarios are guesses at it. The 0.591 already contains study 1's own noise, so section 5 is an
  illustration and not a prediction. It also assumes normal scores and the same agreement in every question.

<!-- Everything below this line is written by code/simulate2.py -->

## 1. Primary test, one dataset (97.5% interval)

`study 1 mixture` is based on study 1's data; `mixed` and `wide` are made up. Coverage is pooled over the 8 true means.

| scenario | n | coverage | half-width at 0.10 | false supported at 0.10 | false negligible at 0.10 | mean for 80% power | P(negligible) at 0 |
|---|---|---|---|---|---|---|---|
| study 1 mixture | 200 | 97.19% | 0.083 | 1.55% | 1.35% | 0.218 | 49.7% |
| study 1 mixture | 300 | 97.34% | 0.068 | 1.15% | 1.30% | 0.196 | 78.8% |
| study 1 mixture | 400 | 97.36% | 0.058 | 1.40% | 1.10% | 0.183 | 94.2% |
| study 1 mixture | 500 | 97.52% | 0.052 | 1.50% | 1.10% | 0.173 | 97.7% |
| mixed | 200 | 97.34% | 0.087 | 1.55% | 1.05% | 0.219 | 24.4% |
| mixed | 300 | 97.56% | 0.071 | 1.30% | 1.45% | 0.196 | 64.3% |
| mixed | 400 | 97.64% | 0.061 | 1.50% | 1.10% | 0.183 | 84.5% |
| mixed | 500 | 97.21% | 0.055 | 1.35% | 1.60% | 0.176 | 93.0% |
| wide | 200 | 97.39% | 0.102 | 1.85% | 0.00% | 0.239 | 0.9% |
| wide | 300 | 97.35% | 0.083 | 1.25% | 1.10% | 0.214 | 33.4% |
| wide | 400 | 97.40% | 0.072 | 1.50% | 0.85% | 0.199 | 61.4% |
| wide | 500 | 97.29% | 0.065 | 1.30% | 2.00% | 0.188 | 78.8% |

n = 400: supported / negligible / inconclusive (SD of tau, half-width). "Negative" was reached in at most 0.0% of studies in any cell.

| true mean | study 1 mixture | mixed | wide |
|---|---|---|---|
| 0.0 | 0.0% / 94.2% / 5.9% (0.49, 0.055) | 0.0% / 84.5% / 15.5% (0.55, 0.062) | 0.0% / 61.4% / 38.6% (0.65, 0.073) |
| 0.05 | 0.0% / 38.6% / 61.4% (0.51, 0.057) | 0.0% / 34.1% / 65.9% (0.55, 0.062) | 0.0% / 23.4% / 76.5% (0.65, 0.073) |
| 0.1 | 1.4% / 1.1% / 97.5% (0.52, 0.058) | 1.5% / 1.1% / 97.4% (0.55, 0.061) | 1.5% / 0.9% / 97.7% (0.65, 0.072) |
| 0.15 | 36.0% / 0.0% / 63.9% (0.53, 0.059) | 33.9% / 0.1% / 66.1% (0.55, 0.061) | 25.5% / 0.0% / 74.5% (0.64, 0.072) |
| 0.2 | 92.8% / 0.0% / 7.2% (0.53, 0.060) | 93.0% / 0.0% / 7.0% (0.54, 0.060) | 81.0% / 0.0% / 19.1% (0.64, 0.071) |
| 0.25 | 100.0% / 0.0% / 0.0% (0.53, 0.060) | 100.0% / 0.0% / 0.0% (0.53, 0.060) | 99.2% / 0.0% / 0.8% (0.63, 0.070) |
| 0.3 | 100.0% / 0.0% / 0.0% (0.53, 0.059) | 100.0% / 0.0% / 0.0% (0.52, 0.058) | 100.0% / 0.0% / 0.0% (0.62, 0.069) |
| 0.4 | 100.0% / 0.0% / 0.0% (0.50, 0.056) | 100.0% / 0.0% / 0.0% (0.50, 0.056) | 100.0% / 0.0% / 0.0% (0.59, 0.066) |

## 2. Both tests together (independent datasets, same true mean in both, n = 400)

| scenario | any false supported, both at 0.10 | both supported at 0.15 | both supported at 0.20 | both supported at 0.25 | both supported at 0.30 |
|---|---|---|---|---|---|
| study 1 mixture | 2.78% | 13.0% | 86.1% | 100.0% | 100.0% |
| mixed | 2.98% | 11.5% | 86.6% | 100.0% | 100.0% |
| wide | 2.98% | 6.5% | 65.5% | 98.5% | 100.0% |

## 3. Secondary analyses (95% interval; based on study 1's data, except random rankings)

Cells: SD, expected half-width. Coverage was 93.7% to 95.3% over these cells.

List arm minus no-list arm, n = 400, by how the arms are paired:

| no-list mean | same question | unrelated |
|---|---|---|
| 0.1 | 0.61, 0.059 | 0.64, 0.063 |
| 0.3 | 0.52, 0.051 | 0.65, 0.063 |
| 0.5 | 0.32, 0.032 | 0.59, 0.057 |

Own P minus the 0.5B model's P, n = 400: SD 0.51, half-width 0.050 (study 1's difference: 0.111).

Tau over 3 options:

| source | n = 400 | n = 350 | n = 240 | n = 160 |
|---|---|---|---|---|
| random ranking | 0.64, 0.062 | 0.64, 0.067 | 0.64, 0.081 | 0.64, 0.098 |
| study 1, 3 incorrect options | 0.59, 0.058 | 0.59, 0.062 | 0.59, 0.075 | 0.59, 0.091 |
| study 1, 3 options other than the top choice | 0.59, 0.058 | 0.59, 0.062 | 0.59, 0.074 | 0.59, 0.091 |

Study 1's questions by whether the top choice was right (normal approximation):

| tau over | right | wrong |
|---|---|---|
| all 4 options | 0.37, 0.039 (n = 350) | 0.41, 0.114 (n = 50) |
| 3 incorrect options | 0.60, 0.063 (n = 350) | 0.49, 0.135 (n = 50) |
| 3 options other than the top choice | 0.60, 0.063 (n = 350) | 0.47, 0.130 (n = 50) |

## 4. Accuracy gate (95% Wilson interval above 0.25)

At n = 400 the smallest number correct that passes is 117 (29.25%).

| true accuracy | 0.25 | 0.26 | 0.28 | 0.3 | 0.32 | 0.35 | 0.4 |
|---|---|---|---|---|---|---|---|
| chance to pass | 3.0% | 7.8% | 30.6% | 64.6% | 89.2% | 99.4% | 100.0% |

## 5. Noise in P (closed form, an illustration)

Expected tau between E and P, by the split-half tau of P:

| latent tau | 0.3 | 0.4 | 0.5 | 0.65 | 0.8 |
|---|---|---|---|---|---|
| 0.5909 | 0.363 | 0.421 | 0.470 | 0.530 | 0.570 |
| 0.3 | 0.198 | 0.226 | 0.249 | 0.275 | 0.292 |

Monte Carlo check at a split-half tau of 0.50 and the first latent value: 0.4722 simulated, 0.4701 by the formula (standard error 0.0009).

## 6. Number of prompts averaged in E (exploratory, study 1's data, 1.5B model, n = 400)

| E averaged over | tau(E, P) | 95% from | to |
|---|---|---|---|
| base order (2 prompts) | 0.563 | 0.524 | 0.600 |
| reversed order (2 prompts) | 0.583 | 0.546 | 0.619 |
| both orders (4 prompts, study 1's E) | 0.591 | 0.554 | 0.627 |
| 4 prompts minus mean of the two 2-prompt values | 0.018 | 0.002 | 0.034 |
