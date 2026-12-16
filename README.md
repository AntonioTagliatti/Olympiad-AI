# Olympiad-AI

[![tests](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml)

This project fine-tunes open 7-8B LLMs (**Qwen3-8B** and **DeepSeek-Math-7B-Instruct**) to solve olympiad-style math problems with integer answers, in the format of the [AI Mathematical Olympiad (AIMO) Progress Prize](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3). The pipeline has two stages: supervised fine-tuning (QLoRA), then reinforcement learning with verifiable rewards (GRPO) on problems mined from the model's own failures.

*Antonio Tagliatti & Lauren Proctor, DS 5500 Capstone, Northeastern University (Khoury College), 2026. Antonio built the failure-mining and GRPO stages, ran the hyperparameter tuning and experiment management, and did the v2 restructure of this repository. Lauren built data preprocessing, splitting, the SFT pipelines and evaluation. Training ran on Colab A100/H100 GPUs.*

## Results

Accuracy on the same 50 held-out test problems for every model. Numbers are from the final project report (Tables 4-5).

| Qwen3-8B | pass@1 | maj@8 |
|---|---|---|
| Base model, zero-shot | 0.18 | 0.32 |
| SFT V1 (unfiltered data) | 0.18 | 0.16 |
| SFT V1 → GRPO (≈250 mined problems) | **0.30** | 0.32 |
| SFT V2, quality 1-3 / 1-10 | 0.06 / 0.06 | 0.10 / 0.10 |
| SFT V2 → GRPO, quality 1-3 (≈150 mined) | 0.26 | 0.34 |
| SFT V2 → GRPO, quality 1-10 (≈150 mined) | 0.18 | 0.26 |
| SFT V2 → GRPO, quality 1-3 (≈450 mined) | **0.30** | **0.36** |

| DeepSeek-Math-7B-Instruct | pass@1 | maj@8 |
|---|---|---|
| Base model, zero-shot | **0.32** | **0.30** |
| SFT V1 | 0.12 | 0.20 |
| SFT V1 → GRPO (≈250 mined) | 0.18 | 0.18 |
| SFT V2, quality 1-3 / 1-10 | 0.00 / 0.00 | 0.04 / 0.10 |
| SFT V2 → GRPO, quality 1-3 | 0.12 | 0.26 |
| SFT V2 → GRPO, quality 1-10 | 0.12 | 0.20 |

**What the results show**

- **GRPO consistently improved on SFT.** In all 6 SFT → GRPO pairs, GRPO raised pass@1 or maj@8. Mined-failure RL repaired what SFT broke.
- **SFT alone never beat the base model.** The quality-filtered SFT V2 runs collapsed to 0-6% pass@1, so most of the GRPO gain over SFT is recovery. The code review traced this to a missing end-of-sequence token in the SFT targets ([post-mortem A6](docs/postmortem.md#a6-sft-v2-collapsed-accuracy)).
- **Qwen gained, DeepSeek-Math did not.** The best Qwen run went from 0.18 to 0.30 pass@1 (9 to 15 of 50 problems). DeepSeek-Math, which is already math-specialised, never recovered its zero-shot 0.32.
- **More mined data helped.** For Qwen V2 quality 1-3, 450 mined problems beat 150 problems (0.30 / 0.36 against 0.26 / 0.34).

**How much to trust it.** At n = 50, one problem is worth 2 points, and the 95% Wilson interval around 0.30 is 0.19-0.44. The Qwen gain from 0.18 to 0.30 is statistically significant only if the GRPO model kept every problem the base model solved (paired McNemar p = 0.03 for 6-0, but 0.11 for 8-2). v1 saved only aggregate scores, so this cannot be checked. v2 saves per-problem predictions so it can be next time. The [post-mortem](docs/postmortem.md) covers this and the other caveats.

## Pipeline

```mermaid
flowchart LR
    A[OpenMathReasoning<br/>3.2M CoT solutions] --> B[prepare<br/>filter, quality rating,<br/>problem-level split]
    B -->|train / val| C[SFT<br/>QLoRA 4-bit]
    B -->|val2| D
    C --> D[mine<br/>k=8 samples,<br/>keep failures]
    D --> E[GRPO<br/>verifiable rewards]
    C --> F[evaluate<br/>pass@1, maj@8]
    E --> F
    B -->|test| F
```

| # | Stage | Code | What it does |
|---|---|---|---|
| 1 | **prepare** | [`data/prepare.py`](src/olympiad_ai/data/prepare.py) | Keeps rows whose gold answer is one integer in [0, 99999]. Scores every solution with a [heuristic quality rating](src/olympiad_ai/data/quality.py), then splits **by unique problem** into train / val / val2 / test, so no problem shows up in more than one split. |
| 2 | **SFT** | [`training/sft.py`](src/olympiad_ai/training/sft.py) | QLoRA (4-bit NF4 base, LoRA r=16 on all projections). Loss is computed on the completion only. The learning rate came from an [Optuna search](src/olympiad_ai/training/tune.py). |
| 3 | **mine** | [`evaluation/mine.py`](src/olympiad_ai/evaluation/mine.py) | Samples 8 solutions per `val2` problem and keeps the ones the model gets wrong, answers inconsistently, or formats badly. This puts the RL budget where there is signal to learn from. |
| 4 | **GRPO** | [`training/grpo.py`](src/olympiad_ai/training/grpo.py) | TRL GRPO with [rule-based rewards](src/olympiad_ai/training/rewards.py): correct +1 / wrong 0 / no answer -1, plus ±0.2 for the `FINAL_ANSWER:` format and ±0.1 for an answer in range. A KL penalty (β = 0.04) keeps the policy close to the SFT model. |
| 5 | **evaluate** | [`evaluation/evaluate.py`](src/olympiad_ai/evaluation/evaluate.py) | Greedy pass@1 and maj@8 (T = 0.7, top-p = 0.95), plus format validity and vote agreement. Saves per-problem predictions so models can be compared with a paired test. |
| 6 | **solve** | [`solve.py`](src/olympiad_ai/solve.py) | Competition-style inference: majority vote, one integer per problem. |

Every stage uses one prompt template ([`prompts.py`](src/olympiad_ai/prompts.py)) and one answer parser ([`answers.py`](src/olympiad_ai/answers.py)). The reward the model trains on and the metric it is scored on therefore agree on what "the answer" is. Tests check this.

### Experiments

| Axis | Values |
|---|---|
| Base model | Qwen3-8B (general reasoning), DeepSeek-Math-7B-Instruct (math-specialised) |
| SFT V2 data quality | **exp1**: quality rating 1-3 (cleanest), **exp3**: all ratings 1-10. 50k rows each. |
| SFT pipeline | **V1**: 100k-row split, no quality filter (Drive folders `*_exp2`). **V2**: 50k rows, quality-filtered, completion-only loss |
| RL data size | ≈250 (V1), ≈150 or ≈450 (`qwen_exp1_large`) mined prompts |
| Starting point for RL | SFT checkpoint. A GRPO-from-base ablation (`*_nosft`) was configured but not reported |

Each combination is one short YAML file in [`configs/runs/`](configs/runs). See [`docs/experiments.md`](docs/experiments.md) for the full run log.

## Quickstart

```bash
git clone https://github.com/AntonioTagliatti/Olympiad-AI.git && cd Olympiad-AI
pip install -e ".[dev]"            # pure-Python parts + tests (no GPU needed)
pytest                             # 73 unit tests

pip install -e ".[train]"          # GPU stack
export OLYMPIAD_ROOT=/path/to/storage OLYMPIAD_DATASET=/path/to/OpenMathReasoning_cot
python scripts/download_dataset.py "$OLYMPIAD_DATASET"

olympiad-ai prepare  configs/data.yaml --experiments exp1
olympiad-ai sft      configs/runs/qwen_exp1.yaml
olympiad-ai evaluate configs/runs/qwen_exp1.yaml --model sft
olympiad-ai mine     configs/runs/qwen_exp1.yaml
olympiad-ai grpo     configs/runs/qwen_exp1.yaml
olympiad-ai evaluate configs/runs/qwen_exp1.yaml --model grpo
```

On Colab, open [`notebooks/03_colab_pipeline.ipynb`](notebooks/03_colab_pipeline.ipynb). `olympiad-ai show <run>` prints the resolved config and every input and output path. `OLYMPIAD_SMOKE=1 pytest tests/test_smoke_pipeline.py` runs all stages end to end on CPU with a tiny random model, in about a minute.

## Repository layout

```
src/olympiad_ai/
  answers.py        answer extraction, normalization, majority vote
  prompts.py        the single prompt template
  config.py         YAML loading: `extends`, ${ENV:default}, path templates
  modeling.py       tokenizer / model / QLoRA / LoRA loading
  data/             filtering, quality rating, problem-level splits
  training/         sft.py, grpo.py, rewards.py, tune.py (Optuna)
  evaluation/       evaluate.py, mine.py, metrics.py (Wilson CI, McNemar)
  solve.py, cli.py
configs/
  base.yaml         shared defaults (reproduces the v1 runs)
  data.yaml         dataset filter, models, experiments
  runs/             one file per experiment, overrides only
  archive/v1-colab/ the exact configs used for the original runs
scripts/            collect_results, check_split_overlap, download_dataset, clean_notebooks
notebooks/          01 EDA, 02 SFT format, 03 Colab runner, 04 demo; archive/
docs/               experiments.md, methodology.md, postmortem.md
tests/
```

## Limitations and next steps

The full write-up is in [`docs/postmortem.md`](docs/postmortem.md).

- **Small evaluation sets.** Each model was scored on 50 problems because of GPU budget. Intervals overlap for most pairwise comparisons. v2 saves per-problem predictions so models can be compared with a paired McNemar test.
- **SFT V2 hurt both models badly** (0-6% pass@1), and the quality filter made no difference. The review found the likely cause: training targets had no end-of-sequence token. The model never learned to stop after `FINAL_ANSWER:`, kept generating, and was scored on the last answer it invented. Fixed in v2 (`append_eos`). See [post-mortem A6](docs/postmortem.md#a6-sft-v2-collapsed-accuracy).
- **Possible evaluation overlap for V2.** Every model was scored on the test split of the V1 100k dataset. The V2 models trained on a separately prepared 50k split, so some test problems may have been in their training data. [`scripts/check_split_overlap.py`](scripts/check_split_overlap.py) measures this on CPU.
- **Weak GRPO signal.** With 2 completions per prompt, prompts chosen because the model fails them, and a 256-token completion limit, many groups probably got identical rewards, which gives zero gradient. Next step: 8-16 generations, longer completions, and logging `frac_reward_zero_std`.
- **Generation budget.** Qwen3-8B is a "thinking" model and was evaluated with a raw prompt and 512 new tokens. That likely understates its base accuracy.

The original Colab-era code that produced the checkpoints is preserved at tag [`v1-colab`](https://github.com/AntonioTagliatti/Olympiad-AI/tree/v1-colab).

## Project timeline

<img width="785" alt="Project timeline" src="https://github.com/user-attachments/assets/32c498d9-7fe0-4eb8-8df2-17dae0ee8e61" />

## License

MIT
