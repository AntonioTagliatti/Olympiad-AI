# Olympiad-AI: SFT and RLVR for Olympiad-Style Math with Open 7–8B LLMs

[![tests](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/AntonioTagliatti/Olympiad-AI/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/main.pdf)

**Lauren Proctor, Antonio Tagliatti**, Northeastern University (Khoury College), 2026

> **Audited and revised, December 2026.** After the project ended, the codebase was audited line by line and refactored into a tested package. The audit found several bugs that affect how the original results should be read; they are fixed in the code and documented in the [post-hoc analysis](docs/postmortem.md). Reported numbers come from the original runs. The code that produced them is preserved at tag [`v1-colab`](https://github.com/AntonioTagliatti/Olympiad-AI/tree/v1-colab).

We post-train **Qwen3-8B** and **DeepSeek-Math-7B-Instruct** to solve olympiad problems with integer answers ([AIMO](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) format). The pipeline has four stages:

1. QLoRA supervised fine-tuning on quality-filtered [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) traces.
2. **Failure mining**: sample 8 solutions per held-out problem and keep the problems the model gets wrong or answers inconsistently.
3. **GRPO with verifiable rewards** on the mined problems.
4. Evaluation of pass@1 and maj@8 with confidence intervals.

Training ran on single Colab A100/H100 GPUs.

<p align="center"><img src="docs/figures/results.png" width="100%" alt="pass@1 and maj@8 with 95% Wilson intervals for every configuration"></p>

## Key findings

1. **RL on mined failures recovered what SFT broke.** GRPO raised pass@1 over its SFT starting point in all 6 SFT → GRPO pairs, and maj@8 in 5 of 6. The largest jump was Qwen SFT V2 → GRPO, from 0.06 to 0.30 pass@1. For the quality 1–3 runs this recovery is robust to the small sample: exact McNemar $`p \le 0.021`$ in every scenario consistent with the reported counts.
2. **SFT alone never beat the base model.** The quality-filtered SFT V2 recipe collapsed both models to 0–6% pass@1, regardless of quality band. A post-hoc code review traced this to **a missing end-of-sequence token** in the SFT targets. The model never learned to stop after `FINAL_ANSWER:`, so it kept generating, and the evaluator scored the *last* answer it invented. This is fixed in v2 ([analysis](docs/postmortem.md#a6-sft-v2-collapsed-accuracy)).
3. **Generalist vs. specialist.** Qwen3-8B improved from 0.18 to **0.30** pass@1 (best run, 450 mined problems). DeepSeek-Math, which was already math-specialised, never regained its zero-shot 0.32.
4. **More mined data trended better.** With the same SFT checkpoint, a 450-problem mining pool beat a 150-problem pool, 0.30 / 0.36 against 0.26 / 0.34. That is only 2 and 1 problems, so it is not statistically distinguishable.
5. **Our GRPO configuration was signal-starved, and we can quantify it.** With group size $`G=2`$, the group-normalized advantage is $`\pm 1/\sqrt2`$ whenever the two rewards differ, so the reward magnitudes only matter through their ordering. If the per-sample accuracy is $`p`$, a fraction $`\ge p^2+(1-p)^2`$ of groups give zero policy gradient. On mined problems that is above 80% at $`p = 0.1`$ ([derivation](docs/methodology.md#61-two-consequences-of-g--2)).

**Statistical caveats.** Every model was scored on the same 50 test rows, so one problem is worth 2 points. The large effects (the SFT V2 collapse and the GRPO recovery) survive paired testing. The Qwen gain from base 0.18 to best 0.30 does not necessarily survive: under an exact McNemar test, $`p=0.03`$ at 6–0 discordant pairs but $`0.11`$ at 8–2, and v1 stored aggregates only. The SFT learning rate was also tuned on rows that overlap the test set ([A7](docs/postmortem.md#a7-the-learning-rate-was-selected-on-the-test-split)). v2 tunes on `val` and saves per-problem predictions.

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

**SFT V1**: 100k rows, no quality filter, as described in the report; the archived configs disagree ([A9](docs/postmortem.md#a9-provenance-of-the-sft-v1-checkpoints)). **SFT V2**: 50k rows filtered by a heuristic quality rating ([§2.1](docs/methodology.md#21-heuristic-quality-score)), completion-only loss. Across runs, greedy format validity averaged 0.92 and maj@8 vote agreement averaged 0.47.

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

| Stage | Definition | Code |
|---|---|---|
| Quality score | $`S = 45\cdot\mathbf{1}[\text{aligned}] + 20\max(0, 1-\frac{c}{3}) + 15\min(1, \frac{\kappa}{2}) + 10\cdot\mathbf{1}[\text{length ok}] + 10\max(0, 1-\frac{\rho}{0.35})`$, rating $`= \mathrm{clip}(11-\mathrm{round}(S/10), 1, 10)`$ | [`data/quality.py`](src/olympiad_ai/data/quality.py) |
| Split | By unique problem (seed 42), so no problem appears in two splits | [`data/filters.py`](src/olympiad_ai/data/filters.py) |
| SFT | Completion-only NLL, QLoRA (NF4 base, LoRA $`r=16`$, $`\alpha=32`$, all projections), $`\eta=1.8\times10^{-5}`$ from Optuna | [`training/sft.py`](src/olympiad_ai/training/sft.py) |
| Mining | Keep $`x`$ if majority wrong ∨ agreement < 0.5 ∨ validity < 0.5 ∨ no valid answer, over $`k=8`$ samples | [`evaluation/mine.py`](src/olympiad_ai/evaluation/mine.py) |
| Reward | $`R = \lbrace +1, 0, -1\rbrace_{\text{correct / wrong / none}} \pm 0.2_{\text{format}} \pm 0.1_{\text{range}}`$ | [`training/rewards.py`](src/olympiad_ai/training/rewards.py) |
| GRPO | Group-normalized advantage, KL $`\beta=0.04`$, $`G=2`$, 256 completion tokens, $`\eta=5\times10^{-6}`$ | [`training/grpo.py`](src/olympiad_ai/training/grpo.py) |
| Evaluation | Greedy pass@1; maj@8 at $`T=0.7`$; Wilson CIs; exact McNemar for paired comparisons | [`evaluation/`](src/olympiad_ai/evaluation) |

Full equations and hyperparameters are in **[docs/methodology.md](docs/methodology.md)**, and the paper is at **[paper/main.pdf](paper/main.pdf)**. Every stage shares one prompt template and one answer parser, so the RL reward and the evaluation metric agree on what "the answer" is. Tests enforce this.

## Post-hoc analysis

The GPU runs cannot be repeated cheaply, so after the project we reviewed the original code line by line. [`docs/postmortem.md`](docs/postmortem.md) classifies each finding by whether it changes how the results should be read, and gives a CPU-only check for each where possible. Highlights:

| Finding | Effect on results | Status |
|---|---|---|
| SFT targets had no EOS; the evaluator scores the *last* `FINAL_ANSWER` | Most likely cause of the SFT V2 collapse | Fixed (`append_eos`), tested |
| GRPO reward parsed the *first* answer tag, evaluation the *last* | The reward and the metric could disagree on what the answer was | One shared parser |
| $`G=2`$ group size, 256-token completions on mined (hard) prompts | Mostly zero-variance groups and a weak RL signal | Analysed; recommend $`G\ge8`$ |
| Evaluation set drawn from the V1 split | Possible train/test overlap for V2 models | CPU check: `scripts/check_split_overlap.py` |
| Optuna trials scored on the test split | Learning rate selected partly on the evaluation problems | v2 tunes on `val` |
| Qwen3 prompted without its chat template, 512-token budget | Zero-shot Qwen likely understated | Documented |

## Reproducing

```bash
git clone https://github.com/AntonioTagliatti/Olympiad-AI.git && cd Olympiad-AI
pip install -e ".[dev]"              # CPU: package, tests, linters
make test                            # 75 unit tests (prompt bytes, splits and quality score pinned to v1)
make smoke                           # whole pipeline end to end on a tiny random model, CPU, about 1 min

pip install -e ".[train]"            # GPU stack
export OLYMPIAD_ROOT=/path/to/storage OLYMPIAD_DATASET=/path/to/OpenMathReasoning_cot
python scripts/download_dataset.py "$OLYMPIAD_DATASET"

olympiad-ai prepare  configs/data.yaml --experiments exp1
olympiad-ai sft      configs/runs/qwen_exp1.yaml
olympiad-ai mine     configs/runs/qwen_exp1.yaml
olympiad-ai grpo     configs/runs/qwen_exp1.yaml
olympiad-ai evaluate configs/runs/qwen_exp1.yaml --model grpo   # or base | sft
olympiad-ai show     configs/runs/qwen_exp1.yaml                # resolved config and all paths
```

Each experiment is a short YAML file in [`configs/runs/`](configs/runs) that extends [`configs/base.yaml`](configs/base.yaml). On Colab, use [`notebooks/03_colab_pipeline.ipynb`](notebooks/03_colab_pipeline.ipynb). The exact code and configs behind the reported numbers are preserved at tag [`v1-colab`](https://github.com/AntonioTagliatti/Olympiad-AI/tree/v1-colab) and in [`configs/archive/v1-colab/`](configs/archive/v1-colab). The v1 → v2 mapping is in [`docs/experiments.md`](docs/experiments.md).

## Repository layout

```
src/olympiad_ai/
  answers.py        answer extraction, normalization, majority vote (shared by every stage)
  prompts.py        the single prompt template
  config.py         YAML loading: `extends`, ${ENV:default}, path templates
  modeling.py       tokenizer / model / QLoRA / LoRA loading
  data/             filtering, quality score, problem-level splits
  training/         sft.py, grpo.py, rewards.py, tune.py (Optuna)
  evaluation/       evaluate.py, mine.py, metrics.py (Wilson CI, exact McNemar)
  solve.py, cli.py
configs/            base.yaml, data.yaml, runs/*.yaml, archive/v1-colab/
scripts/            plot_results, collect_results, check_split_overlap, download_dataset
results/            reported_results.csv
docs/               methodology.md, experiments.md, postmortem.md, figures/
paper/              LaTeX source and PDF of the write-up
notebooks/          01 EDA, 02 SFT format, 03 Colab runner, 04 inference demo; archive/
tests/
```

## Contributions

**Lauren Proctor** built data preprocessing and splitting, the SFT V1/V2 pipelines, the evaluation scripts, and the results analysis. **Antonio Tagliatti** built the failure-mining and GRPO stages, ran the hyperparameter tuning and experiment management, maintained the repository, and did the post-hoc code review and v2 restructure.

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
