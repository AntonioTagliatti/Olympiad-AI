# Experiment log

Where each reported number comes from. Results themselves are in [`results/reported_results.csv`](../results/reported_results.csv) and the README; this page maps them to the original (v1) runs, preserved at git tag `v1-colab`. Checkpoints and raw reports live on the project's Google Drive under `Math Olympiad Competition/Experimentation/` (`models/`, `rl_train/`, `runs/`). All evaluations use the same 50 rows of the `test` split of `splits/100000`.

## Runs

| Report label | v1 configs / notebook | Data | Mining pool | v2 run file |
|---|---|---|---|---|
| Early prototype (not in results) | `notebooks/archive/v2_prototype_deepseekmath_sft.ipynb` | 1,000 filtered rows, random 90/5/5 split | – | – |
| Base (zero-shot) | `notebooks/archive/baseline_models_eval.ipynb` | – | – | any run, `--model base` |
| SFT V1, SFT V1 → GRPO | `sft_{model}.yaml`, `mine_{model}.yaml`, `grpo_{model}.yaml` (experiment `exp2`) | 100k rows, no quality filter (per the report; see [A9](postmortem.md#a9-provenance-of-the-sft-v1-checkpoints)) | 250 (`splits/100000` val2) | – |
| SFT V2 (1–3) → GRPO | `*_exp1.yaml` | 50k rows, quality 1–3, 70/10/10/10 problem-level split | 150 (val2) | `configs/runs/{qwen,deepseekmath}_exp1.yaml` |
| SFT V2 (1–10) → GRPO | `*_exp3.yaml` | 50k rows, quality 1–10 | 150 (val2) | `configs/runs/{qwen,deepseekmath}_exp3.yaml` |
| SFT V2 (1–3) → GRPO, 450 mined | `large_mine_qwen_v2.yaml`, `large_grpo_gwen_v2.yaml` | as exp1 | 450 (val2) | `configs/runs/qwen_exp1_large.yaml` |

The early prototype (QLoRA SFT of DeepSeek-Math on 1,000 rows) reached 100% format validity but only 4% pass@1, which motivated adding RL. DeepSeek-Math with 450 mined problems was not run. Run order on Colab: prepare exp1/exp2/exp3 → SFT (DeepSeek-Math exp1, exp3, Qwen exp1, exp3) → mine → GRPO → evaluate.

## Notes for reading the v1 reports

1. **Evaluation set.** Every v1 evaluation read the `test` split of `splits/100000`, not each experiment's own split. All models are compared on the same problems, but that split was sampled separately from the exp1/exp3 SFT data and may overlap it ([A2](postmortem.md#a2-possible-overlap-between-the-evaluation-set-and-sft-training-data)); `scripts/check_split_overlap.py` checks this. v2 evaluates on each experiment's own test split; set `evaluate.dataset_path` to reproduce the v1 setting.
2. **`models/grpo_qwen_exp1` was written by two runs.** The 150- and 450-problem Qwen GRPO runs both saved to that folder. Each was evaluated before the other overwrote it, so the reported numbers are distinct, but the checkpoint now on Drive is whichever ran last (its `grpo_config_used.yaml` → `paths.rl_train_path` says which). v2 gives the large run its own folder.

## v1 → v2 mapping

| v1 | v2 |
|---|---|
| `sft_qwen.yaml` + `run_sft_once(..., "exp1")` | `olympiad-ai sft configs/runs/qwen_exp1.yaml` |
| `mine_qwen_exp1.yaml` | `olympiad-ai mine` (same run file) |
| `grpo_qwen_exp1.yaml` | `olympiad-ai grpo` (same run file) |
| `evaluate_{sft,grpo}_qwen_exp1.yaml` | `olympiad-ai evaluate --model {sft,grpo}` (same run file) |
| `Baseline_Models_Eval.ipynb` (now `notebooks/archive/baseline_models_eval.ipynb`) | `olympiad-ai evaluate <run> --model base` |
| `data.yaml` | `configs/data.yaml` |
| `scripts/optuna_tune_sft.py` | `olympiad_ai.training.tune.tune_sft` (tunes on `val`) |
