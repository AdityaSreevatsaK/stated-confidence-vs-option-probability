# Analysis plan: track6-confidence, study 2

Status: frozen only when plan.frozen.json beside this file holds its sha256. Written 2026-12-26; reviewed the same day (../../reviews/track6-confidence-plan-study2.md), and the
review's five edits and the lead's three cuts were made before any full-run output existed.

## 1. What was known when this was written
- All results of study 1, among them, for Qwen2.5-1.5B on 400 ARC questions with the option list: tau(E, own P) 0.591, tau(E, P of the 0.5B model) 0.479.
- The blinded pilot of study 2 (pilot-results.md): control gaps, flagged wordings, letter shares, accuracy and times. **No agreement between E and P has been
  computed for the arm without the option list, or for MMLU, on any data.**
- Three other model families were piloted and removed by rules set before the pilot. The paper reports all five pilot results: the readout passed its control in one
  of five models. Nothing here is claimed beyond Qwen2.5-1.5B.

## 2. Question
In study 1 both prompts showed the four options, so the agreement could come from comparing the options on the page twice. For Qwen2.5-1.5B-Instruct, does the
within-question agreement between stated confidence and option probability hold when the confidence prompt does not show the option list, on new ARC questions and
on a second dataset, MMLU?

- **H1 (ARC)** and **H2 (MMLU)**: the mean within-question Kendall tau-b between E from the no-list arm and P is above 0.10.
- **Limit of the design:** P always comes from a prompt with the option list, because letters need options. The no-list arm removes the list from one side only.

## 3. Models and data
| Model | Role | Prompts |
|---|---|---|
| Qwen2.5-1.5B-Instruct, 989aa798 | the only model whose stated confidence is interpreted | all |
| Qwen2.5-0.5B-Instruct, 7ae55760 | supplies only its P, as "the other model's P" | the 8 answer prompts only; its stated confidence is not collected |

fp32, no sampling, GitHub `ubuntu-24.04` runners, as in study 1.

- **ARC: 400 new questions**, 200 Easy + 200 Challenge from the test split: places 201 to 400 of the same seeded shuffles that gave study 1 its places 1 to 200.
  Checked: no question is shared with study 1 or a pilot. Study 1's own 400 are not used again, because their P and their list-arm results are known. New questions
  also make the list arm a fresh repetition of study 1. The cost is about two more hours of machine time.
- **MMLU: 400 questions** from the test split (cais/mmlu, c30699e8, MIT), a seeded simple random sample of the 13,178 eligible ones, not balanced by subject.
  Study 1's exclusions apply: 688 refer to other options, 9 have options with the same text and 167 are repeats. One more is added: a question whose text is also in ARC is skipped
  and the next in the shuffle is taken (this affects 1 of the first 400). No pilot question is in the sample.

## 4. Prompts and signals
Prompts are those of study 1 and pilot-design.md, unchanged. Per question for the 1.5B model:

| Prompts | Number | Used for |
|---|---|---|
| Answer, 4 cyclic + the same 4 reversed orders | 8 | P; the reversed set only for the split-half check |
| Confidence, `nolist`: 4 options x 2 wordings | 8 | E without the list (primary) |
| Confidence, `main`: 4 options x 2 list orders x 2 wordings | 16 | E with the list |
| `hidden`, `told`, `told_nolist`: 4 options x 2 wordings each | 24 | answer-text baseline and the two controls |

- **P**: letter probability, normalised over A to D, mean over the 4 cyclic orders. **E**: expected digit (0 to 9), mean over the prompts of the arm.
- **E_hidden** uses study 1's `hidden` prompt: "Question: [not shown]", one proposed answer, the wording. It shows neither the question nor an option list, so it is the `nolist`
  prompt without the question and already matches the no-list arm (2 prompts per option in both). No other version is collected.
- **0.5B model:** only the 8 answer prompts, so it has P and the letter values, and no E.
- Tie limits, undefined tau and greedy digit: as in study 1's plan, section 4.

## 5. Primary analysis
- Two tests, one per dataset: mean over questions of tau(E_nolist, P). Percentile bootstrap over questions, 10,000 draws. **Bonferroni for 2 tests: 97.5% intervals.**
- Decision per dataset, as in study 1: **supported** if the interval is above 0.10; **negligible** if inside -0.10 to 0.10; **negative** if below -0.10; otherwise
  **inconclusive**. The two decisions are reported separately, with no joint verdict. More than 20% undefined questions: no decision.
- The mean with undefined questions counted as 0 is always shown beside it. Everything outside this section is secondary: 95% intervals, no correction, no decision.

**Gates, per dataset, on the full-study data.** A gate that fails is reported and never repaired by changing a limit.
| Gate | Limit | If it fails |
|---|---|---|
| Control of the arm: E(correct) minus mean E(others) when the correct answer is stated (`told_nolist`; `told` for the list arm) | at least 3.0 digits, point estimate | that arm is not interpreted on that dataset |
| Digit probability, median | at least 0.5 in at least one wording | that arm is not interpreted |
| Letter probability, median | at least 0.5 | nothing that uses this P is interpreted |
| Letter share of the variance of log P, median, 4 cyclic orders | at most 0.50 | nothing that uses this P is interpreted |
| Accuracy, 95% Wilson interval | above 0.25 | negligible and inconclusive are not interpreted |
| Split-half tau of P, cyclic against reversed orders, 95% interval | above 0.30 | negligible and inconclusive are not interpreted |

E always averages both wordings, as in study 1; a flagged wording is shown with and without. (Flagged: its median digit probability is below 0.5 in that arm and dataset.)

The last two gates concern a null only: noise in P pulls tau towards 0 and does not create agreement. The 0.5B model's P has its own gate, per dataset: letter
probability, letter share and accuracy, with the limits above. If it fails, no comparison with that P is interpreted there. Its failed confidence control does not matter here,
because its confidence is not used.

## 6. What each result means
| ARC | MMLU | The paper says |
|---|---|---|
| supported | supported | For this model, showing the option list in the confidence prompt is not needed for the agreement, on either dataset |
| supported | other | The same for ARC only. For MMLU: the rule below for its label, and the limits of section 7 |
| other | supported | The same for MMLU only. For ARC, where study 1 found agreement with the list: the rule below for its label |
| neither supported | | For each dataset: the rule below for its label |

For a dataset that is not "supported": **negligible** (all gates passed): "without the list the agreement was below 0.10". **Inconclusive**: "not shown; the estimate and
interval are given". **Negative**: stated as such. **Not interpreted or no decision**: "could not be tested", and no statement about the list. The abstract's sentence that the
list may produce the agreement is used only for negligible, inconclusive or negative, and only where the list arm on the same questions is itself above 0.10.

- **0.10 is a low bar next to 0.591.** So the abstract always gives the no-list tau beside the list tau on the same questions, and their paired difference.
- **How much remains.** Ratio R = mean tau(E_nolist, P) / mean of the two single-order list taus, with a 95% bootstrap interval over questions. Interval below 0.5: "most of the size
  depends on the list in the confidence prompt". Interval above 0.5: "most of the size remains without the list". Otherwise: "about half remains; the data do not say which side".
  R is given only if the list arm passes its gates and its 95% interval is above 0.10 on that dataset; if not, the paper says that the list arm did not repeat study 1 there and
  no ratio is given. The paired difference is always shown.
- **How this is computed.** "The list arm is itself above 0.10" means the same in both rules: its gates pass (the first four of section 5, with `told`), at most 20% of its questions are
  undefined, and the 95% interval of tau(E_list, P), all 4 prompts, is above 0.10. In R each mean is over its own defined questions, from the same bootstrap draw. R also needs
  an interpreted no-list arm that is not "negative": otherwise no ratio is given. A paired difference uses the questions where all its taus are defined. The sentence about the
  list reads "the list may produce the agreement".
- **When something is not interpreted.** The tables still show the numbers, marked with the failed gate. If accuracy or split-half blocks a null, that mark is on every no-list result
  that uses P. If a dataset has no decision because too many questions are undefined, its secondary results are shown with their numbers of questions. In all these cases the
  text says only "could not be tested" and why.
- **Reading rule for "supported"** (study 1): if the 95% interval of either 3-option tau (section 8.3) in the no-list arm, on the same dataset, is not above 0, the paper says that
  agreement was not shown beyond both readouts favouring one option.
- **Second reading rule for "supported":** if the 95% interval of tau(E_nolist, P) minus tau(E_hidden, P) on that dataset is not above 0, the paper says that agreement without
  the list was not shown beyond what the answer text alone gives. The abstract gives tau(E_hidden, P) beside every no-list tau.
- **What "supported" leaves open.** A "supported" result shows only that seeing the other options in the confidence prompt is not needed. It does not separate the model's own state
  from solving the question twice; the abstract therefore gives tau(E_nolist, P of the 0.5B model) beside the own value.
- Agreement is consistency between two readouts. It is not evidence of introspection or of correct confidence, whatever the label.

## 7. What a result on MMLU can mean at about 40% accuracy
The pilot accuracy was 40% (26% to 55%), so the model's top choice will be wrong on roughly 240 of 400 questions.
- **Tau does not use the correct answer.** It compares two readouts of the model's own ranking, so it is defined and readable when that ranking is wrong.
- **If supported:** the readouts agree on questions the model mostly gets wrong. Shared knowledge of the correct answer cannot explain that part, so the tau over the 3
  options other than the top choice, on questions with a wrong top choice (about 240, half-width 0.08), is reported beside it. It does **not** say that the
  stated confidence is useful: a model can be consistently wrong.
- **If negligible or inconclusive:** read only if every gate passes. Even then P may be noisier on harder questions, which lowers tau by itself (section 9), so the
  split-half tau of P is given in the same sentence.
- **ARC against MMLU is not tested.** They differ in subject, difficulty, question length and wording at once. Both values are shown, and no cause is named for a difference.
- The rules on the split-half tau and on accuracy hold for ARC too. If accuracy is not above chance, a null says nothing, and "supported" is worded as agreement between two readouts of a model that may be guessing.

## 8. Secondary analyses (per dataset)
1. **List arm:** tau(E_list, P), and the paired difference list minus no-list. The list arm averages 4 prompts and the no-list arm 2, so the difference is also given with the mean of
   the two single-order list taus (2 prompts each).
2. **Own or shared:** the levels tau(E, own P) and tau(E, P of the 0.5B model), and their paired difference, in the no-list arm only (study 1 has the list arm).
   Descriptive: a positive difference can also arise because the 0.5B model's P is noisier or less accurate, so the split-half tau of its P is given beside it.
3. **Beyond one favoured option:** tau over the 3 incorrect options; tau over the 3 options other than the top choice; both in both arms.
4. **By top choice, on MMLU only, in the no-list arm:** tau over all 4 options, and over the 3 options other than the top choice, where
   the top choice is right and where it is wrong. Where it is wrong: how often E(top choice) exceeds E(correct)
   (differences below the tie limit count as half).
5. **Answer text alone:** tau(E_hidden, P), and tau(E_nolist, P) minus it. Without the list, the plausibility of the answer text matters more than in study 1.
6. **Checks:** split-half tau of P (cyclic against reversed orders); in both arms, tau(E, P) with each wording alone, the greedy-digit tau with the share of undefined
   questions, and the median range of E; the tau between the two wordings of E_nolist.
7. **Questions that need their options:** the share of questions whose text contains "which of the following" or "which of these" (any case), and the no-list tau for the others.

Cut before the freeze (lead, 2026-12-26): 8.4 on ARC, the tau of option length, and own minus the 0.5B model's P in the list arm. Not planned
here: calibration, correlations across questions, adjusted slopes, subject groups. If they are ever run, they are labelled exploratory.

## 9. Sample size and power
**n = 400 per dataset**, fixed. Simulated with 2,000 studies per cell (simulation.md, code/simulate2.py) in three scenarios for how agreement varies between
questions: one built from study 1's real taus and two made up. The SD of tau is 0.49 to 0.65 at low means; its true value on MMLU and without the list is unknown.

| At n = 400 | Result over the three scenarios ("negligible": also the reviewer's wider population) |
|---|---|
| Half-width of the 97.5% interval | 0.06 to 0.07 |
| True mean needed for 80% power, one test | 0.18 to 0.20 |
| Both tests supported, if both true means are 0.20 / 0.25 | 66% to 87% / at least 98% |
| Wrong label at a true mean of exactly 0.10 | at most 1.5% for each label; about 3% for at least one false "supported" in the two tests |
| "Negligible", at a true mean of 0 | about 50% to 94% |
| True mean between 0.05 and 0.15 | inconclusive in 61% to 98% of studies |

- **Why not more or fewer:** 500 lowers the mean needed for 80% power by only about 0.01, and 300 raises it by 0.01 to 0.02. 400 equals study 1's size.
- **Secondary half-widths (95%):** list minus no-list about 0.06; own minus the 0.5B model's P 0.05; 3-option taus 0.06 on 400 questions, 0.08 on 240, 0.10 on 160.
  On ARC only about 50 top choices will be wrong (half-width 0.11 to 0.14), so ARC is not split by top choice.
- **Accuracy gate:** passing needs 117 of 400 correct. The chance is 99% at a true accuracy of 35%, 65% at 30% and 8% at 26%. The pilot's interval for MMLU
  does not exclude a failure.
- **Noise in P** (illustration, normal scores): at a split-half tau of 0.30, the gate's limit, a tau of 0.59 would show as 0.36 and one of 0.30 as 0.20. So the gate does
  not remove this effect. It only keeps out the worst cases.
- **Two prompts instead of four** cost 0.02 in study 1's list arm (exploratory), so averaging fewer prompts alone should not explain a much lower no-list tau.

## 10. Confounds and limits
- One model of one family. The 0.5B model comes from the same family, so "shared" may mean shared training data.
- ARC and MMLU may be in the training data. MMLU also has some wrong answer keys: they affect accuracy, the controls and section 8.4, but not the primary tau.
- Some questions cannot be judged without their options. This lowers the no-list tau and is one reading of a drop; the share of stems containing "which of the following/these" is
  reported, with the no-list tau for the others (descriptive).
- About one MMLU question in eight is from professional law, with long passages. The bootstrap treats questions as independent and ignores subjects.
- The wordings, tie limits, margin and the 3.0 limit were chosen with study 1 in view. None was changed after the pilot.

## 11. Run, completeness and deviations
- 1.5B: four jobs (2 datasets x 200 questions), about 1.9 to 2.1 hours each at the pilot's speed (33.7 and 38.0 s per question) and up to about 4.2 hours on the slowest
  processor seen in the smoke run (limit 5.3 hours). 0.5B: one short job. A job that reaches
  its time limit is continued by another one and skips finished questions. This is not a deviation. All prompts of one model for one question run in one job, on one machine.
  If a job is repeated from its first question instead (a technical failure, or the short 0.5B job), only the first complete repeat is analysed; the unfinished file is kept and named.
- The analysis runs once, on complete data, under the frozen plan, with one code version. If a run stops for good, the longest run of sampled questions from the first is used, if it has at least
  200, and this is reported as a deviation. The choice is made without looking at results. The two datasets do not depend on each other. With fewer than 200
  questions in a row, that dataset gets no decision. If the 0.5B job cannot be completed, comparisons with its P are dropped and this is reported.
  Nothing is estimated from a dataset with fewer than 200. The 0.5B rule is applied per dataset: the comparisons are dropped where the 0.5B model lacks any of the questions used, and
  kept otherwise; an unfinished 0.5B job is reported in both cases.
- **Done before the freeze, on made-up data or questions outside the sample:** the review; run2.py, data2.py and analyze2.py with their tests; a fresh reading of the code against this
  plan; a check with the real files that no question is shared with study 1 or a pilot; a smoke run on GitHub. status.md gives the run numbers.
- **Deadline (Amendment 21):** if this is not frozen by the evening of 2026-12-28, study 1's paper goes out without study 2 and names it as future work.
