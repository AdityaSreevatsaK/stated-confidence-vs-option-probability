# Stated confidence and option probability within multiple-choice questions

Code, plans, records and results of the paper **"Stated Confidence and Option Probability Partly Agree Within Questions in Two Qwen2.5 Models"**.

Author: Aditya Sreevatsa K, Independent Author.

## 1. The study in short

A language model that answers a multiple-choice question gives two signals of confidence:

- **Option probability, P:** the probability that it gives to each option.
- **Stated confidence, E:** the digit from 0 to 9 that it gives when asked how confident it is in a proposed answer. E is the expected digit, calculated from the probabilities of the ten digits.

**The question:** do these two signals rank the four options of one question alike? Within a question, ease is the same for every option, so it cannot cause agreement.

The measure is Kendall's tau-b between E and P over the four options, averaged over the questions. It is 1 if both signals order the options alike, -1 if they order them in opposite ways, and on average 0 if there is no link. Each experiment has a plan that was frozen before its full run. Agreement is called "supported" if the whole interval of the mean tau is above 0.10.

The frozen plans name roles such as 'the lead', 'the analysis developer' and reviewers. These were AI assistants (Claude) working under the author's direction. The choice between two courses in section 2 of the first plan was the author's to make.

**First experiment: 400 ARC questions, three models.** Both prompts show the four options.

| Model | Mean tau (98.33% interval) | Decision |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.59 (0.55 to 0.63) | supported |
| Qwen2.5-0.5B-Instruct | 0.27 (0.22 to 0.33) | supported |
| SmolLM2-360M-Instruct | 0.01 (-0.05 to 0.07) | not interpreted: it failed the positive control and the split-half check of P (the decision rule alone gives "negligible") |

For SmolLM2-360M, exploratory analyses suggest that it answered mostly by position. Its tau says nothing about confidence.

With the most likely digit in place of E, tau was 0.59 (95% interval 0.55 to 0.62) for Qwen2.5-1.5B, but only 0.09 (0.05 to 0.13) for Qwen2.5-0.5B, which is not above the margin of 0.10. Undefined questions (1% and 26%) count as 0.

**Second experiment: Qwen2.5-1.5B, 400 new ARC questions and 400 MMLU questions.** The confidence prompt no longer shows the list of options.

| | ARC | MMLU |
|---|---|---|
| **Mean tau without the list** (97.5% interval) | 0.59 (0.54 to 0.63), supported | 0.44 (0.38 to 0.49), supported |
| With the list (95% intervals from here on) | 0.57 (0.54 to 0.61) | 0.49 (0.45 to 0.54) |
| With the list minus without | -0.01 (-0.04 to 0.02) | 0.06 (0.01 to 0.10) |
| The same difference with two prompts on each side | -0.034 (-0.063 to -0.006) | 0.011 (-0.029 to 0.051) |
| From the text of the answer alone | 0.12 (0.07 to 0.17) | 0.07 (0.01 to 0.12) |
| With the probabilities of Qwen2.5-0.5B | 0.46 (0.42 to 0.50) | 0.35 (0.30 to 0.40) |
| Among the three incorrect options | 0.39 (0.33 to 0.45) | 0.35 (0.30 to 0.41) |

Five models were piloted for the second experiment. Only Qwen2.5-1.5B passed the control, so only its stated confidence is interpreted.

**This is consistency between two readouts, not introspection.** The model may solve the question twice, and much of the agreement is also found with the probabilities of the other Qwen2.5 model.

## 2. Repeat the results

A normal PC is enough: no GPU, no model and no download of questions. Use Python 3.12, in this folder:

```
python -m pip install -r requirements.txt
python reproduce.py
```

A complete run took about one minute on a PC with 12 logical processors.

The command
1. checks the SHA-256 of all plans, scripts, records and saved results (`SHA256SUMS.txt`);
2. copies the scripts and records to a new folder `rerun/` and runs the unchanged scripts there, at most two at a time;
3. compares every number with the saved results, and every row with the tables of the paper;
4. prints "equal" or each difference.

It writes only into `rerun/` (choose another folder with `--out FOLDER`). The saved results are never changed. The last lines should be:

```
paper-tables/figure-1.pdf: byte for byte equal

RESULT: everything is EQUAL to the saved results
New results, tables and figures: (your folder)
```

`python reproduce.py --simulations` also repeats the two simulations of precision and power. With them, a run took about 8 minutes.

The saved results were made with Python 3.12.4 and the versions in `requirements.txt`, on Windows. Another processor, system or library version can change late decimals. The command then lists each difference with its size. Another version of matplotlib or fonttools also changes the bytes of the PDF file, but not what it shows.

**Pilot data:** no agreement between E and P is calculated from the pilot records here. Only `pilot_summary.py` reads them, and it calculates the checks of Table 6. Please keep to this rule: the pilot decided which models stayed, and that choice must not depend on the result.

## 3. Which table or figure comes from where

Table, figure and section numbers are those of the paper. Four files in `paper-tables/` keep names from an earlier numbering: `table-C6`, `table-C7`, `table-D8` and `table-D9` are Tables 6 to 9. In the paths, `T` is `track6-confidence`. All scripts named here are run by `reproduce.py`, except where the table says otherwise. `make_latex_tables.py` and `make_latex_tables2.py` round the saved numbers and write the tables.

| In the paper | Table file | Numbers | Script |
|---|---|---|---|
| Table 1: worked example | `paper-tables/table-1.tex` | `T/results/exploratory_review.json`, "worked example" | `T/code/exploratory_review.py` |
| Table 2: gates | (limits, no results) | the two `plan.md` | |
| Table 3: main results, first experiment | `paper-tables/table-3.tex` | `T/results/summary.json`; rows marked with a dagger (in the paper, with a raised "a"): `exploratory_review.json` | `T/code/analyze.py`, `exploratory_review.py` |
| Table 4: letter and position effects | `paper-tables/table-4.tex` | `T/results/exploratory_review.json`; planned row: `summary.json` | the same |
| Table 5: main results, second experiment | `paper-tables/table-5.tex` | `T/study2/results/summary2.json` | `T/study2/code/analyze2.py` |
| Table 6: pilot | `paper-tables/table-C6.tex` | `T/study2/pilot.json` | `T/study2/code/pilot_summary.py` |
| Table 7: gates, second experiment | `paper-tables/table-C7.tex` | `T/study2/results/summary2.json` | `T/study2/code/analyze2.py` |
| Table 8: further results, first experiment | `paper-tables/table-D8.tex` | `T/results/summary.json` | `T/code/analyze.py` |
| Table 9: further results, second experiment | `paper-tables/table-D9.tex` | `T/study2/results/summary2.json` | `T/study2/code/analyze2.py` |
| Figure 1: tau beside secondary values | `paper-tables/figure-1.pdf`, `.png` | `T/results/summary.json` | `T/code/figures.py` (file `fig2_comparisons`) |

Numbers that stand only in the text:

| In the paper | Source |
|---|---|
| Section 4.3: tau where the top choice is correct and left out | `T/results/exploratory.json` |
| Section 4.4: one prompt with the most likely digit | `T/results/exploratory.json` |
| Section 4.4: areas under the ROC curve | `T/results/summary.json`, "7 calibration" |
| Section 4.4: most likely digit, and its planned difference from E | `T/results/summary.json`, "8 greedy loss" |
| Section 5.2: most likely digit, undefined questions counted as 0 | lines `greedy_zero` in `rerun/independent_check2.txt`, from `T/study2/check/independent_check2.py` |
| Section 3.4, Section 7 and Appendix B: simulations of the first experiment | `T/results/simulation.json` and `T/notes/simulation.md`, from `T/code/simulate.py` (with `--simulations`) |
| Section 3.4: simulations of the second experiment | `T/study2/simulation.json` and `simulation.md`, from `T/study2/code/simulate2.py` (with `--simulations`) |
| Appendix B: numbers of eligible questions, subjects of MMLU | `sample_counts.py` |
| Appendix B: second calculation by separate scripts | `T/code/independent_check.py` (its output in `rerun/independent_check.txt` is for reading beside `summary.json`) and `independent_check2.py` (compares by itself) |
| Appendix B: largest difference between reused and plain computation | not repeated by the command: `T/code/test_run.py` measures it for SmolLM2-360M-Instruct and needs that model |

`T/results/tables.md` and `T/study2/results/tables2.md` list all planned results in plain text, also those that the paper does not print.

## 4. What is where

| Path | Content |
|---|---|
| `reproduce.py` | the one command of section 2 |
| `sample_counts.py` | counts of questions that Appendix B gives |
| `AGENTS.md` | short guide for changing this repository: what must stay as it is, and how to check a change |
| `SHA256SUMS.txt` | SHA-256 of all plans, scripts, records and saved results |
| `paper-tables/` | the result tables and the figure of the paper |
| `track6-confidence/plan.md`, `plan.frozen.json` | frozen plan of the first experiment, its SHA-256 and the time of the freeze |
| `track6-confidence/code/` | scripts of the first experiment |
| `track6-confidence/raw/` | records of its full runs, 4 files |
| `track6-confidence/results/` | saved results |
| `track6-confidence/notes/simulation.md` | simulation on made-up data |
| `track6-confidence/study2/` | the second experiment: `plan.md`, `plan.frozen.json`, `code/`, `results/`, `check/`, simulation |
| `track6-confidence/study2/pilot-design.md` | the rules of the pilot, written before it was run |
| `track6-confidence/study2/raw/github-full/` | records of its full runs, 6 files |
| `track6-confidence/study2/raw/github-pilot/` | records of its pilot, 10 files |
| `models/ai2_arc/`, `models/mmlu/` | the question files of ARC and MMLU. The analysis uses them to check that the records hold the planned questions |
| `models/*-Instruct/SOURCE.txt` | address, revision and SHA-256 of the model files. No weights are here |
| `shared/runlog.py` | writes the records of a run |

The folder names are those used during the study. The frozen scripts need them. The plans also name working files and folders that are not in this repository.

**Frozen code.** The first line of each full record file holds the SHA-256 of the code that made it (`data.py`, `prompts.py` and `run.py`, and for the second experiment also `data2.py` and `run2.py`). The saved results hold that of the analysis code. All these files are unchanged. The pilot of the second experiment used an earlier version of `data2.py` and `run2.py`, which is not here. The analysis refuses to start if a plan differs from its frozen SHA-256.

**A record.** Each file has one JSON object per line. The first line describes the run: model, revision, plan, code, versions and system. Each other line is one question:

| Field | Meaning |
|---|---|
| `id`, `config`, `split` | the question's identifier, its set (`ARC-Easy`, `ARC-Challenge` or `MMLU`) and split |
| `subject` | subject, MMLU only |
| `question`, `options`, `gold` | the text, the four options in base order, and the number (0 to 3) of the correct one |
| `len_tokens` | length of each option in tokens |
| `seconds` | run time |
| `answer` | one entry per answer prompt: `order` of the options, `logp` of the letter of each option (in base order), `letter_mass` (total probability of the four letters) |
| `conf` | one entry per confidence prompt: `cond` (`main`, `hidden`, `told`, `nolist` or `told_nolist`), `order`, `wording`, the proposed `option`, `digit_logp` of the digits 0 to 9, `digit_mass` (their total probability), `greedy_token` (the most likely token) |

## 5. New model runs (optional, hours)

Nothing above needs this. It makes new records with the models of the paper. The largest model needs about 10 GB of memory.

Work in a copy of this folder. Delete the `.jsonl` files in its `track6-confidence/raw/` first, because `run.py` skips questions that are already recorded there.

```
python -m pip install -r requirements-model-runs.txt
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/Qwen2.5-0.5B-Instruct
python track6-confidence/code/run.py --model Qwen2.5-0.5B-Instruct --kind full
```

`run.py` compares the weights with the SHA-256 in `SOURCE.txt` and stops if they differ. The other models:

| Model | Address on Hugging Face | Revision |
|---|---|---|
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| SmolLM2-360M-Instruct | `HuggingFaceTB/SmolLM2-360M-Instruct` | `a10cc1512eabd3dde888204e902eca88bddb4951` |

The second experiment, for `--data arc` and `--data mmlu`. New records go to `track6-confidence/study2/raw/`:

```
python track6-confidence/study2/code/run2.py --kind full --data arc --model Qwen2.5-1.5B-Instruct --part 1
python track6-confidence/study2/code/run2.py --kind full --data arc --model Qwen2.5-1.5B-Instruct --part 2
python track6-confidence/study2/code/run2.py --kind full --data arc --model Qwen2.5-0.5B-Instruct
```

The runs of the paper used GitHub-hosted virtual machines (4 virtual processors, 16 GB of memory, no GPU). Total time of the questions, from the records:

| Model | First experiment | Second experiment, ARC and MMLU | Peak memory |
|---|---|---|---|
| SmolLM2-360M | 46 minutes | not used | 2.5 GB |
| Qwen2.5-0.5B | 35 minutes | 13 and 18 minutes (answer prompts only) | 3.4 GB |
| Qwen2.5-1.5B | 113 minutes | 267 and 207 minutes | 9.2 GB |

Another processor can give slightly different probabilities.

`python track6-confidence/code/test_run.py` checks prompts, samples and the reuse of computation. It needs the files of SmolLM2-360M-Instruct. Some help texts show `python -m shared.heavyjob`. It only queued jobs on one PC and is not here: leave it out.

## 6. Limits

- The interpreted results come from two related models of one family in the first experiment, and from one of them in the second. They do not extend to larger models, to models trained for long reasoning, or to free-form answers. The other Qwen2.5 model used for comparison is of the same family, so shared agreement may reflect shared training data.
- Qwen2.5-1.5B was the only one of five piloted models that passed the control, and the control is related to the outcome. It is probably not a typical small model. The values of tau of the removed models are unknown, not low.
- Every confidence prompt except the baseline with the question hidden shows the question, so the model can solve it twice. The study does not test whether a model has access to its own state.
- E and P come from the first token of the reply. No text is generated.
- Agreement does not mean that the stated confidence is useful: a model can be consistently wrong.
- The margin of 0.10 and the limits of the checks are judgements. Some rules of the first plan were written after output from two short code checks and a blinded pilot summary had been seen, though not the mean or sign of tau.
- The secondary analyses are not corrected for multiplicity. Analyses marked "exploratory" were chosen after the planned results had been seen.
- ARC and MMLU are public and may be in the training data of the models. MMLU contains some wrong answer keys.

## 7. Not in this repository

- **Records of the pilot of the first experiment and of the short code checks.** The paper reports no result from them.
- **Tests on made-up data, run logs and working notes.**
- **Model weights.** Section 5 says where they are.

## 8. Licences and credits

| What | Licence |
|---|---|
| Code | MIT, see `LICENSE` |
| Records, saved results, tables and plans | CC BY-SA 4.0, see `LICENSE-DATA.md` |
| ARC questions (Clark et al., 2018) | CC BY-SA 4.0 |
| MMLU questions (Hendrycks et al., 2021) | MIT |
| Models | their own licences: Apache-2.0 (Qwen2.5, SmolLM2, OLMo 2), TII Falcon-LLM License 2.0 (Falcon3). No weights are here |

`LICENSE-DATA.md` names both datasets with their authors, sources and changes. The paper states which AI tools were used and for what.
