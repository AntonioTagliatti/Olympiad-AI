# Experiment log

This log is rebuilt from the v1 Colab notebooks and the configs archived in `configs/archive/v1-colab/`. Checkpoints and reports live on Google Drive under `MyDrive/Math Olympiad Competition/Experimentation/` (`models/`, `rl_train/`, `runs/`).

Results are from the final project report (DS 5500, Dec 2026: Tables 4-5 and Figure 3). All evaluations use the same 50 test problems. `scripts/collect_results.py` regenerates the tables, with Wilson intervals, from the Drive `runs/` folder if the raw reports are needed.

## Phase 0: prototypes (V1 / V2)

| Run | Model | Data | Eval | pass@1 | maj@8 |
|---|---|---|---|---|---|
| V2 prototype (`notebooks/archive/v2_prototype_deepseekmath_sft.ipynb`) | DeepSeek-Math-7B + QLoRA SFT, lr 5e-5, 1 epoch | 1,000 filtered rows, 90/5/5 random split | 50 val / 50 test | 4% / 4% | 8% / 6% |

Format validity was 100%. SFT taught the model the output format, but accuracy barely moved, and that motivated V3 (GRPO).

## Phase 1: zero-shot baselines

`notebooks/archive/baseline_models_eval.ipynb`: the base Qwen3-8B and DeepSeek-Math-7B on the `test` split of `splits/100000`, 50 problems, pass@1 and maj@8.

| Model | pass@1 | maj@8 |
|---|---|---|
| Qwen3-8B | 0.18 | 0.32 |
| DeepSeek-Math-7B | 0.32 | 0.30 |

## Phase 2: SFT V1 pipeline (old `exp2` configs) and the no-SFT ablation

Configs: `sft.yaml` / `sft_{model}.yaml` (exp2), `mine_{model}.yaml`, `grpo_{model}.yaml`, `*_baseline_*.yaml`.

| Run | Start | Mining data | RL prompts | Drive output |
|---|---|---|---|---|
| SFT exp2 | base | | | `models/sft_{model}_exp2` |
| SFT -> GRPO exp2 | `sft_{model}_exp2` | `splits/100000` val2, 250 problems | `rl_train/mined_{model}_exp2_v1` | `models/grpo_{model}_exp2` |
| GRPO only (ablation) | base model | `splits/100000` val2, 250 problems, mined with the base model | `rl_train/mined_baseline_{model}_exp2_v1` | `models/grpo_baseline_{model}_exp2` |

The report calls these runs **SFT V1**: the 100k dataset with no quality filter. They are the "SFT V1" and "SFT V1 + GRPO (≈250 mined)" columns.

| Model | SFT V1 pass@1 | SFT V1 maj@8 | SFT V1 → GRPO pass@1 | SFT V1 → GRPO maj@8 |
|---|---|---|---|---|
| Qwen3-8B | 0.18 | 0.16 | 0.30 | 0.32 |
| DeepSeek-Math-7B | 0.12 | 0.20 | 0.18 | 0.18 |

The GRPO-from-base ablation (`*_baseline_*`) does not appear in the report. `notebooks/archive/baseline_grpo_pipeline.ipynb` evaluated it on 200 problems instead of 50. Its results are on Drive only.
`all_evaluation.ipynb` (v1) refers to these checkpoints as `baseline_sft_*_exp2` and `baseline_grpo_*_exp2`. Check which folder names actually exist on Drive.

## Phase 3: main runs (exp1 vs exp3)

All runs use N = 50,000 rows, seed 42, a 70/10/10/10 problem-level split, SFT -> mine (150 `val2` problems, k = 8) -> GRPO -> evaluate. The v2 equivalents are `configs/runs/{model}_{exp}.yaml`.

| Run | SFT seq len | Mined | SFT pass@1 | SFT maj@8 | GRPO pass@1 | GRPO maj@8 |
|---|---|---|---|---|---|---|
| qwen_exp1 | 2048 | ≈150 | 0.06 | 0.10 | 0.26 | 0.34 |
| qwen_exp3 | 2048 | ≈150 | 0.06 | 0.10 | 0.18 | 0.26 |
| deepseekmath_exp1 | 1024 | ≈150 | 0.00 | 0.04 | 0.12 | 0.26 |
| deepseekmath_exp3 | 1024 | ≈150 | 0.00 | 0.10 | 0.12 | 0.20 |
| qwen_exp1_large | 2048 | ≈450 | (same SFT as qwen_exp1) | | 0.30 | 0.36 |

Not run: DeepSeek-Math with 450 mined problems. The report labels the large run "GRPO (1-3v2)". The SFT V2 collapse is analysed in [postmortem A6](postmortem.md#a6-sft-v2-collapsed-accuracy). The likely cause is a missing EOS token in the SFT targets.

Averages from the final presentation, across runs: format_valid_rate 0.92 (greedy), per-sample format validity 0.94, per-problem any-valid 0.99, vote agreement 0.47.

Run order on Colab (from the v1 notebooks): `main_pipeline` (prepare exp1/exp2/exp3, then SFT DSM exp1, DSM exp3, Qwen exp1, Qwen exp3), then `mine_execution_*_v2`, `grpo_execution_*_v2` and `evaluation_grpo_*_v2`.

## Things to know when reading the v1 reports

1. **Evaluation set.** Every v1 `evaluate_*.yaml` reads the `test` split of `processed_splits/omr_aimo3/splits/100000`, not `splits/exp{1,3}/50000`. All models are therefore compared on the *same* 50 problems, which makes the comparisons fair. But that split was sampled separately from the exp1/exp3 SFT data, so it can overlap with SFT training problems. Run `scripts/check_split_overlap.py` (see `notebooks/03_colab_pipeline.ipynb`). v2 evaluates on each experiment's own test split by default; set `evaluate.dataset_path` to reproduce the v1 setting.
2. **`grpo_qwen_exp1` was written twice.** `large_grpo_gwen_v2.yaml` (450 mined prompts) and `grpo_qwen_exp1.yaml` (150) both write to `models/grpo_qwen_exp1`. The checkpoint on Drive is whichever ran last. `grpo_execution_qwen_v2.ipynb` runs the large config, but no saved notebook shows when the 150-prompt exp1 GRPO ran. Check the folder's `grpo_config_used.yaml` → `paths.rl_train_path` to see which one is there. The report gives separate results for the two runs (0.26/0.34 and 0.30/0.36), so each was evaluated before the other overwrote the folder. Only the checkpoint now on Drive is ambiguous. `evaluate_grpo_qwen_large_v2.yaml` and `evaluate_grpo_qwen_exp1.yaml` evaluate the same folder.
3. **Copy-pasted headers.** Several v1 configs carry the comment "for Qwen exp1" while configuring DeepSeek or exp3 runs. The values are correct; only the comments are wrong.
4. **SFT config in evaluation.** v1 evaluation configs all point `sft_config_path` at `sft.yaml` (Qwen, exp2). The script then infers model and experiment from the checkpoint folder name, so the report metadata is correct for `sft_*_expN` and `grpo_*_expN` folders.

## v1 → v2 config mapping

| v1 | v2 |
|---|---|
| `sft_qwen.yaml` + `run_sft_once(..., "exp1")` | `configs/runs/qwen_exp1.yaml` → `olympiad-ai sft` |
| `mine_qwen_exp1.yaml` | same run file → `olympiad-ai mine` |
| `grpo_qwen_exp1.yaml` | same run file → `olympiad-ai grpo` |
| `evaluate_{sft,grpo}_qwen_exp1.yaml` | same run file → `olympiad-ai evaluate --model {sft,grpo}` |
| `large_mine_qwen_v2.yaml`, `large_grpo_gwen_v2.yaml` | `configs/runs/qwen_exp1_large.yaml` (now with its own output folder) |
| `mine_baseline_*.yaml`, `grpo_baseline_*.yaml` (exp2) | `configs/runs/*_exp1_nosft.yaml` (exp1; override `run.experiment` for exp2) |
| `Baseline_Models_Eval.ipynb` | `olympiad-ai evaluate <run> --model base` |
| `data.yaml` | `configs/data.yaml` |
