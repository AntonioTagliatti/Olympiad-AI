# Olympiad-AI

[![tests](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml)

This project fine-tunes open 7-8B LLMs (**Qwen3-8B** and **DeepSeek-Math-7B-Instruct**) to solve olympiad-style math problems with integer answers, in the format of the [AI Mathematical Olympiad (AIMO) Progress Prize](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3). The pipeline has two stages: supervised fine-tuning (QLoRA), then reinforcement learning with verifiable rewards (GRPO) on problems mined from the model's own failures.

*Antonio Tagliatti & Lauren Proctor. Training ran on Colab A100/H100 GPUs.*

## Results

> **TODO (Antonio):** fill this in with `python scripts/collect_results.py <Drive>/Experimentation/runs`, which writes `results/RESULTS.md`, then paste the main rows here.

| Model | Data | Base (zero-shot) | + SFT | + SFT + GRPO | GRPO only (no SFT) |
|---|---|---|---|---|---|
| Qwen3-8B | exp1 (quality 1-3) | | | | |
| Qwen3-8B | exp3 (unfiltered) | | | | |
| DeepSeek-Math-7B | exp1 | | | | |
| DeepSeek-Math-7B | exp3 | | | | |

*maj@8 accuracy on 50 held-out problems, with 95% Wilson intervals. At n = 50 one problem is worth 2 points, so intervals are about ±10 points wide.*

**Main observation.** SFT on OpenMathReasoning solutions *lowered* accuracy compared with the base models. GRPO starting from the SFT checkpoint recovered that loss and ended above the base model. An early prototype explains why RL was added: DeepSeek-Math-7B after SFT on 1,000 examples scored **4% pass@1 and 6-8% maj@8**, even though it produced a well-formed answer **100%** of the time. SFT taught the model the output format but not how to solve the problems.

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
| SFT data quality | **exp1**: quality rating 1-3 (cleanest), **exp3**: no filter. 50k rows each. |
| Starting point for RL | SFT checkpoint (main) vs. base model (ablation) |
| RL data size | 150 mined prompts vs. 450 (`qwen_exp1_large`) |

Each combination is one short YAML file in [`configs/runs/`](configs/runs). See [`docs/experiments.md`](docs/experiments.md) for the full run log.

## Quickstart

```bash
git clone https://github.com/AntonioTagliatti/Olympiad-AI.git && cd Olympiad-AI
pip install -e ".[dev]"            # pure-Python parts + tests (no GPU needed)
pytest                             # 70 unit tests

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
- **Possible evaluation overlap.** The v1 evaluations used the test split of an earlier prepared dataset (`splits/100000`) rather than each experiment's own test split. [`scripts/check_split_overlap.py`](scripts/check_split_overlap.py) measures any overlap with the SFT training data on CPU.
- **Weak GRPO signal.** With 2 completions per prompt, prompts chosen because the model fails them, and a 256-token completion limit, many groups probably got identical rewards, which gives zero gradient. Next step: 8-16 generations, longer completions, and logging `frac_reward_zero_std`.
- **Generation budget.** Qwen3-8B is a "thinking" model and was evaluated with a raw prompt and 512 new tokens. That likely understates its base accuracy.

The original Colab-era code that produced the checkpoints is preserved at tag [`v1-colab`](https://github.com/AntonioTagliatti/Olympiad-AI/tree/v1-colab).

## Project timeline

<img width="785" alt="Project timeline" src="https://github.com/user-attachments/assets/32c498d9-7fe0-4eb8-8df2-17dae0ee8e61" />

## License

MIT
