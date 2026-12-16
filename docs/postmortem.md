# Post-mortem and engineering notes

These notes come from a full review of the v1 code (tag `v1-colab`) during the v2 restructure. The GPU runs cannot be repeated cheaply. So each item says whether it affects how the existing v1 results should be read, and whether there is a cheap (CPU-only) way to check it.

## A. Points that affect how the v1 results should be read

### A1. Evaluation sample size

Each model was scored on 50 problems (`max_items: 50`). With a binomial proportion at n = 50:

| Observed accuracy | 95% Wilson interval |
|---|---|
| 4% (2/50) | 1.1% - 13.5% |
| 10% (5/50) | 4.3% - 21.4% |
| 20% (10/50) | 11.2% - 33.0% |

Differences of a few problems between models are within noise. All models were scored on the *same* 50 problems, so a paired test (exact McNemar on per-problem right/wrong) is the right comparison and is much more sensitive than comparing two intervals. v1 saved only aggregate metrics. v2 also writes `evaluation_problems_<label>.jsonl` with per-problem predictions, and `evaluation/metrics.py` implements the test.

**Cheap check:** none for the existing reports. Any future evaluation should save per-problem output (v2 does) and use more problems; 200 or more gives roughly ±6 points.

### A2. Possible overlap between the evaluation set and SFT training data

Every v1 evaluation config reads the `test` split of `processed_splits/omr_aimo3/splits/100000`, a dataset prepared earlier than (and separately from) the exp1/exp3 SFT data in `splits/exp{1,3}/50000`. Each prepared dataset is internally split by problem, but nothing guarantees that the 100000 test problems are absent from the exp1/exp3 *train* splits. Any overlapping problems would inflate the SFT (and GRPO) scores.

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

The training set was also small: at most 150 mined prompts (450 in the large run) for one epoch, at an effective batch size of 4.

The v2 CPU smoke test shows the failure mode directly: with a model that always fails, TRL logs `frac_reward_zero_std = 1.0` and `grad_norm = 0`.

**Cheap check:** if any GRPO output folder on Drive contains a `checkpoint-*/trainer_state.json`, its `log_history` shows `reward_std` (and, on newer TRL versions, `frac_reward_zero_std` and `completions/clipped_ratio`). **Next time:** 8+ generations, a completion length matched to the evaluation budget, and `frac_reward_zero_std` tracked as a health metric.

### A4. Generation budget versus the model type

Qwen3-8B is a hybrid "thinking" model. v1 prompted it with a raw text template, not its chat template, and allowed 512 new tokens. Its native reasoning traces are usually much longer, so zero-shot Qwen numbers are best read as "Qwen3-8B under this format and budget", not as the model's capability. The same caveat applies to the claim that SFT lowers base accuracy.

### A5. SFT truncation can drop the answer line

SFT examples were truncated at 2048 tokens (Qwen) or 1024 tokens (DeepSeek-Math) with plain right-truncation. For long solutions the `FINAL_ANSWER:` line, the most important part, is cut off. exp1 is mostly unaffected because its quality filter rewards solutions of 120-2200 characters. exp3 keeps long solutions. **Next time:** drop or shorten over-length examples instead of truncating them.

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
| B8 | 34 YAML files, about 90% identical, with hard-coded Colab paths and copy-pasted comments | Easy to run the wrong config. `grpo_qwen_exp1` was written by two different runs | `base.yaml` + 7 short run files, path templates, `${ENV:default}` roots |
| B9 | Notebooks: outputs stripped but Colab widget state kept (about 90% of the bytes), clone URL pointing at a fork | 1 MB of noise, notebooks not runnable from this repo | 4 clean notebooks plus `scripts/clean_notebooks.py`; history in `notebooks/archive/` |
| B10 | No tests, packaging, CI or `.gitignore` (the README said there was one), `.DS_Store` committed | | `pyproject.toml`, 70 unit tests, an opt-in end-to-end CPU smoke test, GitHub Actions |
| B11 | `helpers.get_repo_root()` returned `aimo3/`, not the repository root | Misleading name | Removed; configs resolve paths relative to the file |
| B12 | The mined `vote_counts` column was a dict with varying keys | Arrow struct schema problems | Stored as a JSON string |

Changes B2-B4 alter behaviour relative to the v1 runs. They are bug fixes, but rerunning v2 will not reproduce v1 numbers bit-for-bit. Everything else (prompt bytes, quality rating, split membership, hyperparameters, paths) is pinned to v1 by regression tests in `tests/`.

## C. What I would do differently

1. **Decide the evaluation protocol first.** Fix the test set, its size and the statistical test before training anything, and keep it untouched.
2. **Run a pilot before a sweep.** One model, one data setting, carried all the way through SFT → GRPO with RL health metrics logged, then widen to the 2×2 grid.
3. **Use the model's native format.** Use chat templates and give a thinking model the token budget it needs. Or pick a non-thinking model if the budget is fixed.
4. **Write config conventions into code.** Output paths derived from (model, experiment) cannot collide. Hand-typed paths did.
