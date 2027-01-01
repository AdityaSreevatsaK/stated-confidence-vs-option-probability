# Guide for agents and contributors

## Purpose

Code, frozen plans, records and saved results of the paper "Stated Confidence and Option Probability Partly Agree Within Questions in Two Qwen2.5 Models". Both experiments are finished. This repository exists so that others can repeat them, so its evidence must stay as it is. Read `README.md` first: it explains the study, the record format and where each table comes from.

## Layout

| Path | Content |
|---|---|
| `reproduce.py` | repeats the analyses and compares them with the saved results |
| `sample_counts.py` | counts of eligible questions |
| `SHA256SUMS.txt` | SHA-256 of every plan, study script, record and saved result |
| `paper-tables/` | result tables and figure of the paper |
| `track6-confidence/` | first experiment: plan, `code/`, `raw/`, `results/` |
| `track6-confidence/study2/` | second experiment: plan, pilot design, `code/`, `check/`, `raw/`, `results/` |
| `models/` | question files of ARC and MMLU, and the sources of the models (no weights) |
| `shared/runlog.py` | writes the records of a run |

## Set-up

Python 3.12. No GPU, model or data download is needed to repeat the results.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

On Linux and macOS, use `.venv/bin/python`. The packages for new model runs are in `requirements-model-runs.txt`; use a separate environment for them.

## Commands

| Command | Use |
|---|---|
| `python reproduce.py` | the main check, about a minute; writes only to the new folder `rerun/` |
| `python reproduce.py --out FOLDER` | the same with another folder, which must not exist yet |
| `python reproduce.py --simulations` | also repeats the simulations, about 8 minutes |

New model runs are optional and take hours. Do them only in a copy of this folder (README, section 5).

## What must never change

- Every file listed in `SHA256SUMS.txt`: plans, scripts, records, saved results, question files and `paper-tables/`. This also holds for spelling, wording and comments.
- `SHA256SUMS.txt` itself. Do not write new hashes to make a check pass.
- Line endings. `.gitattributes` switches their conversion off, because files are identified by their SHA-256.

Do not run the scripts in `track6-confidence/` directly: they write beside the saved results. Use `reproduce.py`, which works on a copy.

**Pilot rule:** do not calculate any agreement between E and P from the records in `track6-confidence/study2/raw/github-pilot/`. Only `pilot_summary.py` reads them. README section 2 gives the reason.

## How to check a change

1. Commit it on a branch and make a clean clone in another folder.
2. Run `python reproduce.py` there. It must end with `RESULT: everything is EQUAL to the saved results`, with exit code 0.
3. `git status` must show no change to a tracked file.
4. If a number differs, do not edit the saved result or the comparison. Report the value, the system and the package versions.

Keep the wording of results as in the README: SmolLM2-360M is not interpreted, exploratory analyses only suggest why, findings marked "exploratory" stay marked, and agreement between the two signals is consistency, not introspection.

## Known limits

- The interpreted results come from two related models in the first experiment and one in the second. README section 6 lists the limits of the study.
- The saved results come from Windows, Python 3.12.4 and the pinned packages. Another system can change late decimals; another version of matplotlib or fonttools can change the bytes of the PDF figure.
- `reproduce.py` does not repeat the model runs or `test_run.py`, which needs a model.
- The files `table-C6`, `table-C7`, `table-D8` and `table-D9` in `paper-tables/` are Tables 6 to 9 of the paper. Their names stay, because `reproduce.py` and `SHA256SUMS.txt` use them.
- Some help texts name `python -m shared.heavyjob` and the folder `ai-studies/`. Neither is part of this repository.
