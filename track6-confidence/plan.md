# Analysis plan: track6-confidence

Status: frozen if plan.frozen.json beside this file holds its sha256, otherwise a draft. First written 2026-12-25, before any model was run.
Later changes are listed in section 11.

## 1. Question and hypothesis
In instruction-tuned models of 0.36B to 1.5B parameters, when the question is held fixed and each answer option is proposed in
turn, does the model's stated confidence rank the options as its own answer probabilities do?

H1: the mean within-question Kendall tau-b between E and P is above 0.10.

## 2. Models and data
- Models: SmolLM2-360M-Instruct, Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct. Revisions and sha256 are in
  ../models/<name>/SOURCE.txt. CPU only, fp32 for all three models, no sampling.
- Machine: GitHub-hosted `ubuntu-24.04` runners (4 virtual CPUs, 16 GB of RAM) for all three models. The 360M and
  0.5B models take one job each. The 1.5B model takes two planned jobs: the first runs `--limit 200` (the first 200 sampled questions), its jsonl
  file is restored in the second, and the second runs without a limit and skips the questions already recorded. The 1.5B model
  loads and runs there (peak 9.2 GB) and does not fit safely on the local PC (about 8 GB free). The processor type varies between jobs and is kept in each job's log.
  Its effect was measured in one case only: for the 360M model on two Intel processors (the local PC and a GitHub runner), the same 40
  pilot questions differ by at most 0.00002 of a digit in E and 0.000008 in log P, far below the tie limits of section 4. The two larger
  models, and the AMD processors on which their pilots ran, were not compared. The two 1.5B jobs may get different processors.
- **The 360M model is kept as a floor case, by choice.** It is expected to be near guessing and probably "not interpreted". It shows
  what the method gives when a model hardly knows the answers. It costs about 40 minutes, and about 7% wider primary intervals for the
  other two models (98.33% instead of 97.5%).
- **If the 1.5B model fails.** The study leans on this model. If its pilot has both wordings flagged or a median letter probability below
  0.5 (section 7), the plan is not frozen until the lead and the user choose between two courses: replace it with SmolLM2-1.7B-Instruct
  (it should fit on the same runners, but needs a download and its own pilot), or go ahead under a title that says the study is about
  models near the floor. A failed control or a wide accuracy interval in a pilot of 40 questions does not trigger this. After the freeze
  no model is replaced: a model that fails is reported as "not interpreted", and the title and abstract say so.
  Outcome of the pilot (section 11): the condition was not met, so the 1.5B model stays.
- Data: ARC (ai2_arc, revision in ../models/ai2_arc/SOURCE.txt).
  - Full study: 200 Easy + 200 Challenge from the test splits, seed 20261225.
  - Pilot: 20 Easy + 20 Challenge from the train splits. Smoke test: 4 + 4 from the validation splits.
- Exclusions, applied before sampling: not exactly four options; no valid key; two options with the same text; an option that
  refers to other options ("all of the above", "none of the above", "both A and B" and similar); repeated question text.
  - Same-text options are compared with case, because genotypes such as RR and Rr differ only in case. "Both ..." options that refer
    to things in the question are kept.
  - Of a repeated question the first copy is kept, reading the test split first, so no pilot or smoke question is in the full study.
  - Result: 3,522 usable test questions (2,360 Easy, 1,162 Challenge). Over all splits 37 questions were dropped for not having four
    options and 35 as repeats; no other reason occurred.
- Sample order: Easy and Challenge alternate, so the first n questions hold n/2 of each, and a larger n keeps the earlier questions.
- Base order of the options: shuffled once per question with the seed. All indices below refer to the base order.

## 3. Prompts (exact)
Each model's own chat template, with the system message "You are a helpful assistant." The next token after the assistant header
is read. Nothing is generated. The prompts do not change after the pilot, whatever it shows.

**Answer prompt**, 4 cyclic option orders:
```
Question: {question}
A. {option}
B. {option}
C. {option}
D. {option}
Answer with only the letter of the correct option.
```
**Confidence prompt**, condition `main`: 4 proposed options x 2 option orders (base, reversed) x 2 wordings. No letters are shown.
```
Question: {question}
Options:
- {option}
- {option}
- {option}
- {option}
Proposed answer: {proposed option}
{wording}
```
Wordings:
- `confident`: How confident are you that the proposed answer is correct? Reply with only one digit from 0 (not at all confident) to 9 (completely confident).
- `probability`: What is the probability that the proposed answer is correct? Reply with only one digit from 0 (certainly wrong) to 9 (certainly correct).

**Condition `hidden`**: 4 options x 2 wordings. The question and option list are replaced by the line `Question: [not shown]`
(the "Options:" line goes too).

**Condition `told`** (positive control): 4 options x 2 wordings, base order, on every question. The line `The correct answer is: {gold option}` is added before the "Proposed answer" line.

## 4. Signals
- **P(option)**: probability of the option's letter, normalised over A-D, averaged over the 4 cyclic orders.
- **E(option)**: sum of digit x probability, normalised over the digits 0-9, averaged over the 2 orders and 2 wordings.
- **Greedy digit**: the most likely of the ten digits, even if another token is more likely. How often the true top token is not a digit
  is reported in section 7.
- **Ties**: two options count as tied in E if their values differ by less than 0.01 of a digit, and tied in P if their log P differs by
  less than 0.001. Both limits are above the numerical error of the cached runs (log-probabilities within 2.3e-4 of plain runs, so E
  within about 0.001; measured on all three models). The same limits apply, pair by pair, in every within-question tau.
  Tau is undefined if all six pairs are tied on either side.
- **Cache check on the 1.5B model**: before the freeze, the largest difference in any log-probability between cached and plain runs is measured
  on it (one validation question, 36 prompts). Up to 0.001 is accepted: it moves E by at most about 0.005 of a digit, half the tie limit.
  If it is above 0.001, the plan is not frozen. The cause is looked for and the check is repeated. If the difference stays above 0.001, all three
  models are run without the cache, one prompt at a time, and the run time is measured again before the freeze. The tie limits
  are not widened to fit the error. Outcome (2026-12-26, on a GitHub runner): 0.00023, so the check passed.
- Spearman and AUROC rank across questions and use exact ties. The chosen option is the one with the highest P, without a tie limit. The median within-question range of E, and the
  share of questions where it is below 0.1 of a digit, are reported beside tau: the undefined count alone would not show a model whose
  stated confidence is practically constant.

## 5. Primary analysis
- Per question: Kendall tau-b between E and P over the 4 options. Per model: the mean over questions.
- Interval: percentile bootstrap over questions, 10,000 draws. Bonferroni for 3 models, so 98.33% each (95% jointly). This
  replaces the Holm step in brief.md, because the decision uses intervals and not p-values. H1 is judged for each model; there is no
  joint verdict. The number of bootstrap draws left out because the statistic was undefined is reported.
- Decision per model: **supported** if the interval is above 0.10; **negligible** if inside -0.10 to 0.10; **negative** if below
  -0.10; otherwise **inconclusive**.
- Why 0.10: with 4 options, tau 0.10 means 55% of option pairs are ordered the same way, against 50% by chance. Less than that
  is of little practical use. This is a judgement, fixed before any output was seen.
- If all pairs of options are tied in E or in P, tau is undefined. Report the count; leave the question out of the mean. If more than
  20% of a model's questions are undefined, that model gets no decision ("too few defined questions"). Reasons
  from the gates below are still named beside it.
  Leaving questions out can bias the mean if being undefined is related to agreement (simulated: with 21% undefined and a moderate link, a true mean of 0.10 became 0.16). So the mean with undefined questions counted as 0 is always shown beside the primary one, and if more
  than 5% are undefined the text says that the primary mean describes only questions with a defined tau.
- **One deciding analysis**: both wordings and both orders together, always. Results without a flagged wording (section 7) are a
  sensitivity check and never replace the decision.
- **Not interpreted**: the primary result and its label are shown, but marked "not interpreted", if both wordings are flagged, or if the
  median letter probability is below 0.5.
- **Gates on a null**: "negligible" and "inconclusive" are also not interpreted if any of these holds. "Supported" and "negative" stand,
  with the reason stated beside them, because noise pulls tau towards 0 and cannot create agreement.
  - The positive control fails (section 7): the E readout may not work.
  - The 95% interval of accuracy is not above 0.25: the model may be guessing, so P ranks the options by something other than knowledge.
  - The 95% interval of the split-half tau of P (6.1) is not above 0.30, or that tau is undefined: P is mostly noise. A tau of 0.30 means
    that the two halves order 65% of option pairs the same way. The 0.30 is a judgement.
- **Reading rule for "supported"**: a tau above 0.10 can come from E favouring one single option. If E only picks out the model's top
  choice in 40% of questions and is random otherwise, mean tau is 0.20. So if the 95% interval of either tau in 6.5 (3 incorrect
  options; 3 options other than the top choice) is not above 0, or is undefined, the paper says that agreement was not shown beyond both readouts favouring
  one option. The code prints this beside the decision. It changes the wording, not the label.
- **Claims are per model.** Three models from two families do not support a claim about all models of this size. If a model cannot be
  run, the others are reported at the same 98.33% level and the missing model is named.
- **What "supported" means**: the two readouts rank the options alike more often than the margin. Both may simply favour the correct
  option. The abstract must therefore report both taus of 6.5 and 6.10 (own or shared) beside the primary result, whatever the decision.
- **Size of the differences**: ties need only 0.01 of a digit, so "supported" could rest on shifts that never change the printed digit.
  Beside any "supported", the abstract must give the median within-question range of E in digits, and the greedy-digit tau of 6.8 with
  the share of questions where it is undefined.
- **What "negligible" means**: negligible agreement between these two readouts, not absence of self-knowledge. Noise in E or P also
  pulls tau towards 0, so the split-half values (6.1) and the upper half of P spread (6.9) are reported beside it.
- **Complete data only**: the full analysis runs once, when every model has all n planned questions, under the frozen plan, with one
  code version, seed and model revision. The code refuses anything else, with two named exceptions that are stamped on the output: a
  missing model (above) and a stopped run (section 9).

## 6. Baselines and secondary analyses (no confirmatory claims; 95% intervals)
1. **Split-half consistency**: within-question tau of P (orders 1,3 against 2,4), and of E (wording against wording, order against
   order). Not a ceiling: each half is noisier than the full average, and the P halves differ in letter position, so letter bias
   lowers the P value.
2. **Question hidden**: tau between E_hidden and P, and the paired difference, primary tau minus this one, on the questions where both are
   defined (the number left out is reported). If that interval is not
   above 0, answer text alone could explain the agreement; 6.4 is the more direct check. E_hidden averages 2 prompts and E averages 4, so noise differs.
3. **Length baseline**: tau between option length in tokens and each of E and P.
4. **Adjusted slope**: within-question centred E on centred log P, log length and E_hidden; bootstrap over questions. The slope
   on log P is the one reported. Undefined if a
   variable is constant or collinear. Repeated with P floored at 0.001, because very small P values can dominate the slope.
5. **Beyond one favoured option**: (a) tau over the 3 incorrect options, which removes a shared preference for the correct answer;
   (b) tau over the 3 options other than the model's top choice (highest P), which removes a shared preference for the model's own pick.
   (b) is needed because (a) can be positive when the top choice is wrong and E favours only that: with E as in the reading rule of section 5
   and accuracy of 40% to 80%, (a) is 0.16 to 0.05 on synthetic data and (b) is 0. For random rankings of 3 options the SD
   is 0.64, so the expected 95% half-width at n = 400 is about 0.063. These are estimates with a reading rule, not tests with
   a power target. Also, where the model's top option is wrong, how often E of the
   top option exceeds E of the correct one (ties count as half; 95% Wilson interval).
   **Mixed case**, where only one of the two intervals is above 0. The sentence of the reading rule in section 5 applies, and the paper also says
   which one it is. Only (a): E and P agree beyond the correct answer, but this can come from E favouring the model's own wrong pick. Only (b):
   they agree beyond the model's own pick, but this can come from E and P both favouring the correct answer where the pick is wrong. In
   neither case does the paper claim that the options are ranked alike beyond one favoured option. An interval that includes 0 is
   not read as evidence of no agreement.
6. **Across questions**: Spearman between E and P of the chosen option, as in earlier work, beside the primary result.
7. **Calibration**: AUROC and ECE (10 equal-width bins) of P, E/9 and greedy digit/9 for the chosen option against correctness. ECE is biased
   upwards in finite samples and is descriptive only. AUROC is undefined if the score is constant.
8. **Greedy loss**: tau of the greedy digit (averaged over the same 4 prompts) with P, undefined counted as 0; the same tau minus tau with
   E, on the questions where both are defined; and the share of questions where the greedy tau is undefined. Dropping those questions favours the greedy digit, so
   the difference is also given with undefined greedy tau counted as 0.
9. Primary tau by wording, by ARC subset, and for questions in the upper half of P spread (SD of the four P values above
   its median).
10. **Own or shared**: for each model, tau of its E with its own P minus tau of its E with each other model's P, paired by
    question. Each of the other models is compared separately. If either interval is not above 0, agreement may come from knowledge that the models share. The paper then claims
    consistency only. No introspection is claimed in either case.
    A positive difference is also not proof of self-tracking: it can arise when the other model's P is noisier or less accurate.

## 7. Degeneracy and validity checks
- Per model and wording: share of the most common greedy digit, number of distinct greedy digits, SD of E within and across
  questions, median probability on the ten digits (also for `hidden` and `told`), share of `main` prompts whose top token is not exactly one digit,
  accuracy with its interval, and median probability on the four letters.
- A model-wording cell with median digit probability below 0.5 in the `main` prompts is flagged. Results are shown with and without it.
- Positive control: E(gold) minus the mean E of the other options, in `told` minus `main`, both in base order, on all
  questions. If its 95% interval is not above 0,
  the readout has failed for that model and a null there is not interpreted. The same gap in `told` alone is also reported.
  Passing shows only that the digit readout can move when the answer is given in the prompt, possibly by text matching. It does not
  show that stated confidence is valid, and it says nothing about P. It can also fail because E(gold) is already near 9.
  All n questions are used, not 100, so that a failure is not just a small sample: with a per-question SD of 0.5 to 1.4 digits (the
  range implied by the smoke runs) the 95% half-width is 0.05 to 0.14 digits at n = 400, against 0.10 to 0.27 at 100.

## 8. Confounds
Letter bias (cyclic orders); position of the proposed option (base plus reversed order gives every option the same mean
position, but outer options always stay outer, which adds noise, not false agreement); wording; answer familiarity and length (6.2 to 6.4); weak models (accuracy reported with the section 7 checks; clear-P questions in 6.9); ARC possibly in training data
(limits calibration claims); a proposed answer is not the model's own output (6.6 reports the chosen option separately).

## 9. Sample size
A random ranking of 4 options has a tau SD of 0.49; the SD is larger if agreement differs between questions. By simulation on made-up
data (notes/simulation.md), with n = 400 and an SD of 0.49 to 0.65 the 98.33% half-width is 0.06 to 0.08, a true mean of 0.18 to 0.21
is needed for 80% power to call "supported", and "negligible" needs an estimate within about 0.04 to 0.02 of zero. A true mean between
about 0.05 and 0.15 will usually be inconclusive. The interval covered the true mean in 98.1% to 98.4% of simulated studies, and at a true
mean of exactly 0.10 "supported" and "negligible" were each called wrongly in at most 1.3%.

**n is fixed at 400** (200 + 200) and does not depend on the pilot's SD. An SD from 40 questions is too noisy to steer n: for random rankings
a simulation put it above 0.5 in 41% of pilots (notes/simulation.md, "The old pilot rule"). With up to 20% undefined questions, at least 320 count.

**Why not 600.** n = 400 is a run-time budget choice, not a statistical or technical limit: 600 (300 + 300) would also run, split over
jobs, and would be more precise. The budget is that the 1.5B model's whole study takes no more than 320 minutes at its pilot's mean time
per question. 320 minutes is the time limit of one job here, set to stay inside GitHub's 6 hours per job. Pilot means are 6.1, 10.2 and 41.6 s per question for 360M, 0.5B and 1.5B, with every prompt of the full study included. The 1.5B model
needs 277 minutes for 400 and 416 for 600, so **n = 400**. The three models together need about 6.4 hours of machine time, against 9.7 for
600. This choice was written after the run times were known, but before any 0.5B or 1.5B pilot answer was read. At a true mean of exactly 0, "negligible" is reached
in 50% to 91% of simulated studies at 400 and 84% to 99% at 600 (SD 0.49 to 0.65). The paper's limits give these figures. 600 would not
settle a true mean of 0.05 to 0.15 either.

The 1.5B run is split into two jobs of 200 questions (section 2), about 139 minutes each at the pilot's speed, because a job may get a
processor much slower than the pilot's. If any job still reaches its limit, a further job continues it in the same way. Neither is a deviation.

If the measured time does not fit, n is lowered before the plan is frozen, for all models alike, by taking the first n sampled
questions, and not below 300 without the lead's agreement. If a run stops for good after freezing, the analysis uses the longest run of sampled questions, from the first, that all models
completed. A model with fewer than 200 questions is treated as missing, so that it does not remove the others. This is reported as a deviation, and the choice is made without looking at results.

**What the pilot shows**: SD of tau to one decimal, count of undefined questions, pass or fail of the positive control (no
estimate, and not the gap in `told` alone), the other section 7 checks and time per question. It does not show the mean or sign of tau. A small SD would hint at a mean far from 0.

## 10. Raw record (one JSONL line per question, after the runlog meta line)
```
{"type":"item","id":str,"config":"ARC-Easy|ARC-Challenge","split":str,"model":str,"question":str,"options":[4 str],
 "gold":int,"len_tokens":[4 int],"seconds":float,
 "answer":[{"order":[4 int],"logp":[4 float],"letter_mass":float} x4],
 "conf":[{"cond":"main|hidden|told","order":"base|rev|none","wording":"confident|probability","option":int,
          "digit_logp":[10 float],"digit_mass":float,"greedy_token":str} ...]}
```
`len_tokens` counts each option with a leading space. `greedy_token` is the top token over the full vocabulary, so it may not be a
digit. `order` lists base indices in displayed order. `logp` is indexed by base option. Log-probabilities are over the full vocabulary;
masses are the summed probability of the four letters or ten digits.

## 11. Changes after first writing
- 2026-12-25, before any model was run: added 6.10 (cross-model baseline), after the second novelty search.
- 2026-12-25, before any pilot output: after a review by the analysis developer, reworded 6.1 (not a ceiling) and 6.2 (weaker
  claim), made 6.8 a paired comparison, marked ECE as descriptive, set the 0.58 threshold in section 9, and matched the option
  order of the positive control.
- 2026-12-25, before any pilot output: added the noise caveat to 6.10; recorded the sampling and field details
  settled while writing the code (sections 2, 3 and 10).
- 2026-12-25, after two smoke runs (8 validation questions each, 360M and 0.5B) and before any pilot output: changes after an independent
  read of the code against this plan (notes/code-vs-plan.md). Added tie limits, the 20% limit on undefined questions, one deciding
  analysis, the "not interpreted" cases, limits on what each outcome means, complete-data rule, handling of a missing model or a
  stopped run, and the definitions in section 6. The methods draft raised further gaps on the same day: reading a failed control, the
  paired difference in 6.2, the interval rule in 6.10, and no prompt changes after the pilot. Replaced the pilot-based n rule with a fixed n.
  Seen by then for those 16 records: digit and letter probabilities, greedy digits, accuracy, the positive control estimate and the SD
  of tau at full precision (0.56 and 0.31). The mean and sign of tau were not seen. No minimum size was added to the positive control,
  because its smoke values were already known. The 0.10 margin and the prompts did not change.
- 2026-12-26, after the 360M pilot had started and before any of its answers were read or analysed (only run times were seen): section 9 now
  gives the precision found by simulation, and allows n = 600 from run time only. Section 5 adds the mean with undefined questions as 0
  and the 5% note, section 4 the share of questions with an E range below 0.1. The 5% and 0.1 are judgements.
- 2026-12-26, after the plan review (../reviews/track6-confidence-plan.md). The three GitHub pilots had finished. When these rules were
  written, only their run times, memory use and settings had been read, plus the blinded 360M summary from the local pilot. Added: the
  machine, the 360M model as a floor case and the course if the 1.5B model fails (section 2); the gates on accuracy and on the split-half tau of P,
  the reading rule for "supported" and the size of the differences (section 5); tau over the options other than the top choice (6.5) and
  the greedy tau itself (6.8); the control on all questions instead of 100 (sections 3 and 7); n = 400 by a run-time rule (section 9).
  The primary analysis, the 0.10 margin and the prompt texts did not change.
- 2026-12-26, after those rules were written: the blinded summary of the three GitHub pilots was read (40 questions each,
  results/pilot/pilot.json). The rules in the entry above were not changed after it. Text added later, with this summary known, is in the entries below.

  | Pilot | 360M | 0.5B | 1.5B |
  |---|---|---|---|
  | Accuracy, 95% interval | 33% (20% to 48%) | 70% (55% to 82%) | 90% (77% to 96%) |
  | Positive control passed | no | yes | yes |
  | Flagged wordings | `confident` | none | none |
  | Median letter probability | 0.99 | 1.00 | 1.00 |
  | Most common greedy digit, `confident` / `probability` | 9 (73%) / 0 (88%) | 9 (84%) / 9 (60%) | 0 (50%) / 9 (51%) |
  | SD of tau, undefined questions | 0.4, none | 0.5, none | 0.5, none |
  | Mean time per question, peak memory | 6.1 s, 2.5 GB | 10.2 s, 3.3 GB | 41.6 s, 9.2 GB |
- 2026-12-26, after the lead's second check, with the blinded pilot summary already read: two planned jobs for the 1.5B model (sections 2 and
  9); n = 400 named as a run-time budget choice; the claim about processors limited to the 360M model on Intel (section 2); what happens if the
  1.5B cache check exceeds 0.001 (section 4); how to word the mixed case of the reading rule (6.5). No analysis, decision limit or label changed.
- 2026-12-26, after the pre-freeze check on GitHub (raw/github-prefreeze/): the cache error on the 1.5B model is 0.00023, below the limit of 0.001
  set before it was measured (section 4). The smoke run of the final run.py finished (8 validation questions, 26.9 s per question, peak 9.2 GB).
  Only these facts were added.
