# Post-mortem and engineering notes

These notes come from a full review of the v1 code (tag `v1-colab`) during the v2 restructure. The GPU runs cannot be repeated cheaply. So each item says whether it affects how the existing v1 results should be read, and whether there is a cheap (CPU-only) way to check it.

## A. Points that affect how the v1 results should be read

### A1. Evaluation sample size

Each model was scored on 50 problems (`max_items: 50`). With a binomial proportion at n = 50:

| Reported accuracy | Problems | 95% Wilson interval |
|---|---|---|
| 0.06 (Qwen SFT V2) | 3/50 | 0.02 - 0.16 |
| 0.18 (Qwen base) | 9/50 | 0.10 - 0.31 |
| 0.30 (best Qwen GRPO) | 15/50 | 0.19 - 0.44 |
| 0.32 (DeepSeek-Math base) | 16/50 | 0.21 - 0.46 |
| 0.36 (best Qwen maj@8) | 18/50 | 0.24 - 0.50 |

The headline Qwen gain from 0.18 to 0.30 is 6 problems. On paired data the exact McNemar p-value is 0.03 if all 6 are pure gains (6–0 discordant pairs), 0.07 at 7–1 and 0.11 at 8–2. Whether the gain is significant therefore depends on per-problem results that v1 did not save. The maj@8 gain from 0.32 to 0.36 is 2 problems and is noise. The large effects are the robust ones: SFT V2 collapsing to 0–6%, and GRPO lifting every SFT V2 checkpoint (to 0.12–0.30).

Differences of a few problems between models are within noise. All models were scored on the *same* 50 problems, so a paired test (exact McNemar on per-problem right/wrong) is the right comparison and is much more sensitive than comparing two intervals. v1 saved only aggregate metrics. v2 also writes `evaluation_problems_<label>.jsonl` with per-problem predictions, and `evaluation/metrics.py` implements the test.

**Cheap check:** none for the existing reports. Any future evaluation should save per-problem output (v2 does) and use more problems; 200 or more gives roughly ±6 points.

### A2. Possible overlap between the evaluation set and SFT training data

Every v1 evaluation config reads the `test` split of `processed_splits/omr_aimo3/splits/100000`. That is the 100k dataset of the SFT V1 pipeline. According to the report, the V1 models trained on its train split, so they are evaluated on held-out problems. The SFT V2 models (exp1/exp3) trained on `splits/exp{1,3}/50000`, which was prepared separately, after quality filtering. Each prepared dataset is internally split by problem, but nothing guarantees that the 100000 test problems are absent from the exp1/exp3 *train* splits. Any overlapping problems would inflate the V2 SFT and GRPO scores. Since V2 SFT scored 0-6%, contamination clearly did not drive those numbers, but it could flatter the V2 → GRPO rows, which include the best Qwen result.

**Cheap check (CPU, minutes):**

```bash
python scripts/check_split_overlap.py \
  --eval  "$ROOT/processed_splits/omr_aimo3/splits/100000" \
  --train "$ROOT/processed_splits/omr_aimo3/splits/exp1/50000" "$ROOT/processed_splits/omr_aimo3/splits/exp3/50000"
```

The script reports the overlap within the first 50 problems, which are the ones actually scored. If it is non-zero, report it next to the results, or re-score on the clean subset (`--write-clean`).

### A3. The GRPO setup gave a weak learning signal

GRPO only learns from prompts whose completions receive *different* rewards: rewards are standardized within each group, so a group where every completion scores the same contributes zero gradient. Three v1 settings push towards identical rewards:

1. **`group_size: 2`.** Only two completions per prompt. The GRPO paper and TRL defaults use 8-16.
2. **The prompts were mined because the model fails them.** For many of them, both completions will be wrong.
3. **`max_completion_length: 256`.** SFT trained on solutions up to 2048 tokens and evaluation allows 512, so many RL completions were probably cut off before the `FINAL_ANSWER:` line. Both would then score -1.3.

Two consequences follow exactly at $`G=2`$ ([methodology §6.1](methodology.md#61-two-consequences-of-g--2)). First, whenever the two rewards differ, the normalized advantages are $`\pm1/\sqrt2`$, so the carefully weighted reward terms act only through their ordering. Second, the fraction of zero-variance groups is $`\sum_c q_c^2 \ge p^2+(1-p)^2`$, which is above 80% for a per-sample accuracy of $`p=0.1`$.

The training set was also small: at most 150 mined prompts (450 in the large run) for one epoch, at an effective batch size of 4.

The v2 CPU smoke test shows the failure mode directly: with a model that always fails, TRL logs `frac_reward_zero_std = 1.0` and `grad_norm = 0`.

**Cheap check:** if any GRPO output folder on Drive contains a `checkpoint-*/trainer_state.json`, its `log_history` shows `reward_std` (and, on newer TRL versions, `frac_reward_zero_std` and `completions/clipped_ratio`). **Next time:** 8+ generations, a completion length matched to the evaluation budget, and `frac_reward_zero_std` tracked as a health metric.

### A4. Generation budget versus the model type

Qwen3-8B is a hybrid "thinking" model. v1 prompted it with a raw text template, not its chat template, and allowed 512 new tokens. Its native reasoning traces are usually much longer, so zero-shot Qwen numbers are best read as "Qwen3-8B under this format and budget", not as the model's capability. The same caveat applies to the claim that SFT lowers base accuracy.

### A5. SFT truncation can drop the answer line

SFT examples were truncated at 2048 tokens (Qwen) or 1024 tokens (DeepSeek-Math) with plain right-truncation. For long solutions the `FINAL_ANSWER:` line, the most important part, is cut off. exp1 is mostly unaffected because its quality filter rewards solutions of 120-2200 characters. exp3 keeps long solutions. **Next time:** drop or shorten over-length examples instead of truncating them.

### A6. SFT V2 collapsed accuracy

The biggest effect in the results is not from RL. SFT V2 (quality-filtered data, completion-only loss, custom collator) cut Qwen from 0.18 to 0.06 pass@1 and DeepSeek-Math from 0.32 to 0.00. The numbers are identical for quality 1-3 and quality 1-10, which points at the recipe rather than data quality.

**Most likely cause: no end-of-sequence token.** The bug is confirmed in the code; its effect on the scores is inferred, since v1 kept no raw generations in the repo. V2 SFT tokenizes `prompt + reasoning + "\nFINAL_ANSWER: n"` with `add_special_tokens=False` and never appends EOS. The model is never shown where an answer *ends*. At evaluation, greedy decoding therefore keeps going past the answer, typically with another `Problem: ... FINAL_ANSWER: m` block, until it hits the 512-token limit. The evaluator takes the **last** `FINAL_ANSWER:` in the output, so it scores an answer to a problem the model made up. This fits the reported metrics: average format validity stayed high (0.92 pass@1, 0.94 per sample in the final presentation) while accuracy collapsed. The outputs were well-formed but answered the wrong question.

GRPO's correctness reward fixes this from the other side. The v1 reward read the **first** `FINAL_ANSWER:` (B2), and completions were capped at 256 tokens, so the policy was rewarded for putting a correct answer early. That fits GRPO recovering most of the loss.

Contributing factors:

- **Answer-line truncation (A5).** Over-length targets lose the `FINAL_ANSWER:` line entirely. The quality rating gives only 10 of 100 points for length, so even exp1 keeps long solutions.
- **Length mismatch.** OpenMathReasoning traces are long and evaluation allows 512 new tokens.

**Fixed in v2:** `sft.training.append_eos: true` (default) ends every untruncated example with EOS. Truncated examples get no EOS, so the model is not taught to stop mid-solution. Tested in `tests/test_sft_tokenize.py`. Set it to `false` to reproduce v1.

**Cheap check, no training needed:** if the v1 evaluation reports or per-sample logs on Drive contain raw generations, look at a few from `sft_*_exp1`. With this bug the text continues after the first `FINAL_ANSWER:` line.

### A7. The learning rate was selected on the test split

v1's Optuna script scored each trial with the evaluation stage, whose split defaults to `test` (`aimo3/scripts/evaluate.py`). The base `evaluate.yaml` the trials read was not saved, so the split cannot be confirmed, but unless it overrode the default, trials were scored on the first 100 test rows while the final results use the first 50 rows of the same split. In that case the 50 evaluation problems were part of the tuning objective. Only one hyperparameter carried over (the learning rate, $`1.80\times10^{-5}`$) and the search was small, so the bias is probably modest. Still, it is selection on the test set, and SFT results should be read as slightly optimistic. **Fixed in v2:** `tune_sft(..., split="val")` is the default.

### A8. "50 problems" means 50 rows

Evaluation takes the first 50 *rows* of the test split without deduplicating by problem. The split is problem-level, but a problem can have several solution rows, so the 50 rows may cover slightly fewer than 50 distinct problems. Duplicates count twice, which widens the true uncertainty a little beyond the Wilson intervals. **Cheap check:** count unique `problem` values in the first 50 rows of `splits/100000` test. **Next time:** deduplicate before taking the first $`n`$.

### A9. Provenance of the SFT V1 checkpoints

The report describes SFT V1 as 100k rows, no quality filter, split 80/10/10. The v1 configs (tag `v1-colab`) that produce `sft_*_exp2` point to experiment `exp2`, which `data.yaml` defines as 50k rows with quality ratings 1-5 and a 70/10/10/10 split. V1 mining also reads a `val2` split from `splits/100000`, which would not exist under an 80/10/10 split. The V1 checkpoints may come from an earlier code version (the `snapshot-2026-03-31` branch the report mentions). The README follows the report. **Cheap check:** the `run_metadata.json` saved next to each `sft_*_exp2` checkpoint on Drive records the data path and experiment.

## B. Code issues found and fixed in v2

| # | v1 behaviour | Effect | v2 |
|---|---|---|---|
| B1 | The README quickstart (`python -m aimo3.scripts.prepare --config ...`) did not work: no script had a `main`, and several referenced configs did not exist | Nobody could run the repo from the README | `olympiad-ai <stage> <run.yaml>` CLI, tested |
| B2 | Answer extraction was copied into 6 places. The GRPO reward used a *different* parser: first tag instead of last, any number of digits | The reward and the metric could disagree on what the answer was when a completion contained several tags | One parser (`answers.py`) shared by every stage, unit-tested |
| B3 | GRPO stripped the mined prompt, dropping the final `\n` after `Solution:` | RL prompts differed by one token from the SFT and evaluation prompts | `tests/test_prompts.py` pins all stages to the same bytes |
| B4 | Mining decoded prompt + completion | The last-integer fallback could pick up a number from the problem statement when the completion had none | Only the completion is decoded |
| B5 | Mining generated the k samples one at a time | About k× slower than needed | One `generate` call with `num_return_sequences=k` |
| B6 | `solve.py` truncated a generation at the first token with max probability < 0.1 | Could cut off the answer line | Removed |
| B7 | Evaluation always loaded with `ignore_mismatched_sizes=True` | Silently re-initializes any weights whose shapes differ | Retries with the flag only after a shape error, and logs a warning |
| B8 | 34 YAML files, about 90% identical, with hard-coded Colab paths and copy-pasted comments | Easy to run the wrong config. `grpo_qwen_exp1` was written by two different runs | `base.yaml` + 5 short run files, path templates, `${ENV:default}` roots |
| B9 | Notebooks: outputs stripped but Colab widget state kept (about 90% of the bytes), clone URL pointing at a fork | 1 MB of noise, notebooks not runnable from this repo | 4 clean notebooks, `nbstripout` pre-commit hook; originals at tag `v1-colab` |
| B10 | No tests, packaging or CI | Behaviour could change silently | `pyproject.toml`, unit tests, an opt-in end-to-end CPU smoke test, GitHub Actions |
| B11 | The mined `vote_counts` column was a dict with varying keys | Arrow struct schema problems | Stored as a JSON string |
| B12 | V2 SFT targets had no EOS token | The model never learned to stop after the answer. Most likely cause of the SFT V2 collapse (A6) | `append_eos: true`, tested |
| B13 | Optuna trials probably scored on the test split | Learning rate selected on the evaluation problems (A7) | Tunes on `val` by default |
| B14 | Mining prompted without the system prompt used in SFT and evaluation | Mined difficulty measured under a slightly different prompt | Documented; kept for v1 parity (`mine.use_system_prompt`) |

Changes B2–B4 and B12 alter behaviour relative to the v1 runs. They are bug fixes, but rerunning v2 will not reproduce v1 numbers bit-for-bit. Everything else (prompt bytes, quality rating, split membership, hyperparameters, paths) is pinned to v1 by regression tests in `tests/`.

## C. What we would do differently

1. **Decide the evaluation protocol first.** Fix the test set, its size and the statistical test before training anything, and keep it untouched.
2. **Run a pilot before a sweep.** One model, one data setting, carried all the way through SFT → GRPO with RL health metrics logged, then widen to the 2×2 grid.
3. **Use the model's native format.** Use chat templates and give a thinking model the token budget it needs. Or pick a non-thinking model if the budget is fixed.
4. **Write config conventions into code.** Output paths derived from (model, experiment) cannot collide. Hand-typed paths did.
