# Study 2: pilot design and removal rules

Written 2026-12-26, before any study 2 model was run. This is not the frozen plan of study 2: that comes after the pilot, a review and the lead's
go-ahead. The results of study 1 and its paper review (../../reviews/track6-confidence-paper.md, section 7) were known when this was written. Several
limits below were chosen with study 1's values in view. They are named where that is so.

## Models
| Model | Family | Licence | Size on disk | Role |
|---|---|---|---|---|
| SmolLM2-1.7B-Instruct, 31b70e2e | SmolLM2 | Apache-2.0 | 3.4 GB | new |
| OLMo-2-0425-1B-Instruct, 48d788ec (1.48B parameters) | OLMo 2 | Apache-2.0 | 3.0 GB | new |
| Falcon3-1B-Instruct, 28ba2251 (1.67B parameters) | Falcon 3 | TII Falcon-LLM License 2.0 (its use policy applies) | 3.3 GB | new |
| Qwen2.5-0.5B and 1.5B-Instruct, as in study 1 | Qwen2.5 | Apache-2.0 | 1.0, 3.1 GB | comparison |

All are ungated. In fp32 the weights need 6 to 7 GB, inside the runner's 16 GB. SmolLM2 is the family of study 1's failed 360M model: its larger model was
already named in study 1's plan, and its result here is a new test. Not chosen: Llama-3.2-1B and Gemma-3-1B (access on request), StableLM-2-Zephyr and
LFM2 (special licences), Granite-3.3-2B (about 10 GB in fp32 before any overhead), Granite-4.0-1B (another cache type, so another scoring code).

## Datasets
- **ARC**, as in study 1. The pilot uses the same 40 train questions as study 1's pilot.
- **MMLU** (cais/mmlu, revision c30699e8, MIT): four options, 57 subjects, so not only school science. Pilot: 40 validation questions, seeded random
  sample. Study 1's exclusion rules apply. The full study would use the test split, which the pilot code refuses to run.
- Not chosen: OpenBookQA (its card gives the licence as unknown), SciQ (non-commercial), QASC (8 options), CommonsenseQA (5 options).
- All five models are run on both datasets, so that family and dataset are not confounded.

## Changes from study 1
1. **Confidence without the option list, a planned arm** (`nolist`): the question, one proposed answer, the wording. The other options are not shown, so the
   model cannot compare them on the page. 4 options x 2 wordings. It will be a confirmatory arm of the plan beside the list arm, and it is the arm that
   answers the review's P1. It has its own control (`told_nolist`), where the correct answer is stated and still no list is shown.
2. **Second set of answer orders.** The 4 cyclic orders of study 1 plus the same 4 reversed. A letter preference inverts every split of the 4 cyclic orders into
   halves, because each option's letters in one half are those missing from the other. Each full set shows every option once under every letter, so the
   preference is the same for all options in both sets and largely cancels. P stays the mean over the 4 cyclic orders, as in study 1. The split-half check becomes the four cyclic
   orders against the four reversed ones.
3. **Letter share.** Per question, the 4 x 4 table (option by letter) of normalised log-probabilities is split into the share of variance
   explained by letter and by option.
4. **Minimum size of the control** (rule 1 below). Study 1 asked only for an interval above 0.

Everything else is as in study 1: other prompts, digit readout, fp32, seed, tie limits, margin of 0.10.

## Which pilot results remove a new model
Per model, 40 ARC + 40 MMLU questions. "Pooled" means over both datasets. Any one of these removes the model from the full study:
1. **Control too small:** pooled gap in `told` (E of the stated correct option minus the mean E of the others) below **3.0 digits**. Point estimate. Study 1
   gave 6.0 (1.5B), 1.1 (0.5B) and -0.1 (360M); the review proposed 3.
2. **No digits:** both wordings have a pooled median digit probability below 0.5 in the list arm.
3. **No letters:** pooled median letter probability below 0.5.
4. **Letter bias:** pooled median letter share above **0.50**. The review found 0.97 (360M), 0.23 (0.5B) and 0.01 (1.5B).
5. **Does not do the task:** accuracy on ARC below **40%** (fewer than 16 of 40; guessing is 25%). Accuracy on MMLU is reported and removes nothing.
6. **Cannot be run:** a letter or digit is not a single token, the cache check is above 0.001, it fails twice for technical reasons, or it needs more than 96 s per
   question (320 minutes for 200 questions).

- If only the `nolist` arm fails (pooled `told_nolist` gap below 3.0, or both its wordings flagged), the model stays and its `nolist` result is not interpreted.
- The two Qwen2.5 models are not removed by the pilot, because study 1's results made them the comparison. The same limits are applied and reported.
  By rule 1 the 0.5B model would probably be marked "control too small". In the full study it would then not be interpreted there.
- **No model is added to replace a removed one.** Every model piloted is named in the paper with the rule that removed it.
- With 40 or 80 questions these estimates are rough. A model near a limit can fall on either side by chance. The rules are applied as written.
- The limits do not change after the pilot. The full study applies its own gates again, on its own data.

## What will be claimed, by the number of non-Qwen families that pass
- **Two or three:** whether the within-question agreement repeats, per model and dataset, naming each family. Still no claim about all small models.
- **One:** a result for Qwen2.5 and that one family. The title and abstract name both and say how many families were tried and removed. No statement
  that the finding generalises.
- **None:** no claim beyond Qwen2.5. The report is that this readout did not pass its checks in any other family tried, which is a finding about the method and not about
  confidence in those models. Only the parts that need no second family go on: Qwen2.5 on MMLU and the arm without the option list.
- In every case: if agreement is found with the option list and not without it, the paper says that the list may produce it.

## Blinding
The pilot reports only the control, flagged wordings, letter and digit probabilities, letter share, accuracy and timing (code/pilot_summary.py). No agreement
between stated confidence and option probability is computed from pilot data, not its mean, sign or spread, in either arm.

## For the plan, after the pilot
Planned analyses to add (review, section 7): the level of tau(E, another model's P), not only the difference; tau over the three other options where the top choice is
correct (interval about +/-0.07 at n = 270). Also needed: multiplicity over models, datasets and two arms, and a power simulation.
