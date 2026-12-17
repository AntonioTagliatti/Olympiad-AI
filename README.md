# Olympiad-AI: SFT and RLVR for Olympiad-Style Math with Open 7–8B LLMs

[![tests](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/main.pdf)

**Lauren Proctor, Antonio Tagliatti**, Northeastern University (Khoury College), 2026

> **Audited and revised, December 2026.** The code was reviewed after the project ended and refactored into a tested package; findings that affect the results are in the [post-hoc analysis](docs/postmortem.md). Reported numbers come from the original runs, whose code is preserved at tag [`v1-colab`](https://github.com/AntonioTagliatti/Olympiad-AI/tree/v1-colab).

We post-train **Qwen3-8B** and **DeepSeek-Math-7B-Instruct** to solve olympiad problems with integer answers ([AIMO](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) format). The pipeline has four stages:

1. QLoRA supervised fine-tuning on quality-filtered [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) traces.
2. **Failure mining**: sample 8 solutions per held-out problem and keep the problems the model gets wrong or answers inconsistently.
3. **GRPO with verifiable rewards** on the mined problems.
4. Evaluation of pass@1 and maj@8 with confidence intervals.

Training ran on single Colab A100/H100 GPUs.

<p align="center"><img src="docs/figures/results.png" width="100%" alt="pass@1 and maj@8 with 95% Wilson intervals for every configuration"></p>

## Key findings

1. **GRPO on mined failures recovered what SFT lost.** GRPO raised pass@1 over its SFT starting point in all 6 SFT → GRPO pairs (maj@8 in 5 of 6); Qwen SFT V2 → GRPO went from 0.06 to 0.30. For the quality 1–3 runs the recovery holds under an exact McNemar test ($`p \le 0.021`$ in every scenario consistent with the counts).
2. **SFT alone never beat the base model.** The quality-filtered SFT V2 recipe collapsed both models to 0–6% pass@1. The most likely cause, found in the code review, is a missing end-of-sequence token in the SFT targets: the model never learned to stop after `FINAL_ANSWER:`, and the evaluator scored the *last* answer it produced ([A6](docs/postmortem.md#a6-sft-v2-collapsed-accuracy)). Fixed in v2.
3. **Generalist vs. specialist.** Qwen3-8B went from 0.18 to 0.30 pass@1 at best; DeepSeek-Math never regained its zero-shot 0.32. A larger mining pool (450 vs. 150 problems) trended better but by only 1–2 problems.
4. **The GRPO setup was signal-starved.** With group size $`G=2`$ the advantage is $`\pm 1/\sqrt2`$ whenever the two rewards differ, and at per-sample accuracy $`p = 0.1`$ over 80% of groups carry zero gradient ([derivation](docs/methodology.md#61-two-consequences-of-g--2)).

**Caveats.** All models were scored on the same 50 test problems, so one problem is 2 points. The Qwen base → best gain (0.18 → 0.30) is not necessarily significant: McNemar gives $`p=0.03`$ at 6–0 discordant pairs but $`0.11`$ at 8–2, and v1 kept only aggregate scores. The SFT learning rate was probably tuned on test rows ([A7](docs/postmortem.md#a7-the-learning-rate-was-selected-on-the-test-split)); v2 tunes on `val` and saves per-problem predictions.

## Results

Accuracy on 50 held-out test problems with 95% Wilson intervals. Source: [`results/reported_results.csv`](results/reported_results.csv). Regenerate this table and the figure with `python scripts/plot_results.py`.

| Qwen3-8B | pass@1 | maj@8 |
|---|---|---|
| Base (zero-shot) | 0.18 [0.10, 0.31] | 0.32 [0.21, 0.46] |
| SFT V1 | 0.18 [0.10, 0.31] | 0.16 [0.08, 0.29] |
| SFT V1 → GRPO (250 mined) | **0.30** [0.19, 0.44] | 0.32 [0.21, 0.46] |
| SFT V2, quality 1–3 | 0.06 [0.02, 0.16] | 0.10 [0.04, 0.21] |
| SFT V2, quality 1–10 | 0.06 [0.02, 0.16] | 0.10 [0.04, 0.21] |
| SFT V2 (1–3) → GRPO (150 mined) | 0.26 [0.16, 0.40] | 0.34 [0.22, 0.48] |
| SFT V2 (1–10) → GRPO (150 mined) | 0.18 [0.10, 0.31] | 0.26 [0.16, 0.40] |
| SFT V2 (1–3) → GRPO (450 mined) | **0.30** [0.19, 0.44] | **0.36** [0.24, 0.50] |

| DeepSeek-Math-7B-Instruct | pass@1 | maj@8 |
|---|---|---|
| Base (zero-shot) | **0.32** [0.21, 0.46] | **0.30** [0.19, 0.44] |
| SFT V1 | 0.12 [0.06, 0.24] | 0.20 [0.11, 0.33] |
| SFT V1 → GRPO (250 mined) | 0.18 [0.10, 0.31] | 0.18 [0.10, 0.31] |
| SFT V2, quality 1–3 | 0.00 [0.00, 0.07] | 0.04 [0.01, 0.13] |
| SFT V2, quality 1–10 | 0.00 [0.00, 0.07] | 0.10 [0.04, 0.21] |
| SFT V2 (1–3) → GRPO (150 mined) | 0.12 [0.06, 0.24] | 0.26 [0.16, 0.40] |
| SFT V2 (1–10) → GRPO (150 mined) | 0.12 [0.06, 0.24] | 0.20 [0.11, 0.33] |

**SFT V1**: 100k rows, no quality filter, as described in the report; the v1 configs disagree ([A9](docs/postmortem.md#a9-provenance-of-the-sft-v1-checkpoints)). **SFT V2**: 50k rows filtered by a heuristic quality rating ([§2.1](docs/methodology.md#21-heuristic-quality-score)), completion-only loss.

## Method

```mermaid
flowchart LR
    A[OpenMathReasoning<br/>3.2M CoT traces] --> B[prepare<br/>filter · quality score ·<br/>problem-level split]
    B -->|train / val| C[SFT<br/>QLoRA, NF4, r=16]
    B -->|val2| D
    C --> D[mine<br/>k=8 samples,<br/>keep failures]
    D --> E[GRPO<br/>verifiable rewards,<br/>KL β=0.04]
    B -->|test| F[evaluate<br/>pass@1 · maj@8 · CIs]
    C --> F
    E --> F
```

SFT uses QLoRA (NF4, LoRA $`r=16`$) with a completion-only loss; mining keeps validation problems the SFT model gets wrong or answers inconsistently over 8 samples; GRPO uses a graded verifiable reward (correct / wrong / no answer, plus format terms) with KL $`\beta=0.04`$. All stages share one prompt template and one answer parser, so the RL reward and the evaluation metric agree on what "the answer" is. Equations and hyperparameters: **[docs/methodology.md](docs/methodology.md)**. Full write-up: **[paper/main.pdf](paper/main.pdf)**.

## Reproducing

```bash
git clone https://github.com/AntonioTagliatti/Olympiad-AI.git && cd Olympiad-AI
pip install -e ".[dev]"              # CPU: package, tests, linters
make test                            # unit tests (prompt bytes, splits and quality score pinned to v1)

pip install -e ".[train]"            # training stack
make smoke                           # whole pipeline on a tiny random model, CPU, about 1 min
export OLYMPIAD_ROOT=/path/to/storage OLYMPIAD_DATASET=/path/to/OpenMathReasoning_cot
python scripts/download_dataset.py "$OLYMPIAD_DATASET"

olympiad-ai prepare  configs/data.yaml --experiments exp1
olympiad-ai sft      configs/runs/qwen_exp1.yaml
olympiad-ai mine     configs/runs/qwen_exp1.yaml
olympiad-ai grpo     configs/runs/qwen_exp1.yaml
olympiad-ai evaluate configs/runs/qwen_exp1.yaml --model grpo   # or base | sft
olympiad-ai show     configs/runs/qwen_exp1.yaml                # resolved config and all paths
```

Each experiment is a short YAML file in [`configs/runs/`](configs/runs) that extends [`configs/base.yaml`](configs/base.yaml). On Colab, use [`notebooks/03_colab_pipeline.ipynb`](notebooks/03_colab_pipeline.ipynb). The exact code and configs behind the reported numbers are preserved at tag [`v1-colab`](https://github.com/AntonioTagliatti/Olympiad-AI/tree/v1-colab). The v1 → v2 mapping is in [`docs/experiments.md`](docs/experiments.md).

## Repository layout

```
src/olympiad_ai/    package: data/, training/ (sft, grpo, rewards, tune), evaluation/, answers.py, prompts.py, cli.py
configs/            base.yaml, data.yaml, runs/*.yaml (one per experiment)
scripts/            plot_results, collect_results, check_split_overlap, download_dataset
results/            reported_results.csv
docs/               methodology.md, experiments.md, postmortem.md
paper/              LaTeX source and PDF
notebooks/          EDA, SFT format preview, Colab runner, inference demo; archive/ (original eval notebooks)
tests/
```

## Contributions

Both authors built the SFT V1/V2 pipelines. **Lauren Proctor** built data preprocessing and splitting, the evaluation scripts, and the results analysis. **Antonio Tagliatti** built the failure-mining and GRPO stages, ran the hyperparameter tuning and experiment management, maintained the repository, and did the post-hoc code review and v2 restructure.

## Citation

```bibtex
@misc{proctor2026olympiadai,
  title  = {Olympiad-AI: Supervised Fine-Tuning and Reinforcement Learning with Verifiable Rewards for Olympiad-Style Mathematics},
  author = {Proctor, Lauren and Tagliatti, Antonio},
  year   = {2026},
  note   = {DS 5500 Capstone, Northeastern University},
  url    = {https://github.com/AntonioTagliatti/Olympiad-AI}
}
```

## License

[MIT](LICENSE)
