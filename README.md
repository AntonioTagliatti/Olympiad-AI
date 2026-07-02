## Olympiad-AI

A training pipeline that fine-tunes an LLM to solve olympiad-level math problems, combining Supervised Fine-Tuning (SFT) with reinforcement learning (GRPO).

**Key finding:** SFT alone degraded base model performance on held-out olympiad problems. Applying GRPO on top of the SFT checkpoint recovered and then improved accuracy beyond the base model — see `notebooks/training-eval/` for the evaluation notebooks that measure this.

## Timeline
<img width="785" height="289" alt="Project timeline" src="https://github.com/user-attachments/assets/32c498d9-7fe0-4eb8-8df2-17dae0ee8e61" />

## Pipeline

```
Raw Datasets
     │
     ▼
prepare.py
     │
     ▼
sft.py   →  Baseline (SFT) Model
     │
     ▼
evaluate.py (baseline metrics)
     │
     ▼
mine.py  →  RL training data
     │
     ▼
grpo.py  →  RL-improved Model
     │
     ▼
evaluate.py (compare vs. baseline)
     │
     ▼
solve.py →  Competition predictions
```

<img width="919" height="668" alt="Pipeline diagram" src="https://github.com/user-attachments/assets/d7628db9-bb8c-4d39-9c7e-b50c70b4fed1" />

### Pipeline stages in detail

1. **Raw dataset** — [NVIDIA OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) dataset.

2. **`prepare.py`** — Cleans the raw dataset (drops incomplete/invalid entries), normalizes answers to integer strings in `[0, 99999]`, and formats prompts so each example ends with `FINAL_ANSWER: (integer)`. Produces train / validation / eval / RL-mining splits.

3. **`sft.py`** — Supervised fine-tuning of `deepseek-ai/deepseek-math-7b-instruct` using 4-bit quantization + LoRA adapters. Teaches the model to reason step-by-step and emit a consistently formatted final answer.

4. **`evaluate.py` (baseline)** — Measures the SFT checkpoint on held-out problems: `pass@1`, `maj@N`, format validity, and agreement rate across samples.

5. **`mine.py`** — Runs the SFT model on held-out problems with multiple samples per problem, and mines the failure cases (wrong answers, inconsistent outputs, bad formatting) as RL training signal.

6. **`grpo.py`** — Group Relative Policy Optimization. Generates multiple candidate solutions per prompt and rewards correctness, valid formatting, and reasoning quality — letting the model explore reasoning paths rather than just imitate SFT data.

7. **`evaluate.py` (post-RL)** — Re-runs evaluation on the GRPO checkpoint and compares against the SFT baseline.

8. **`solve.py`** — Inference entry point for competition/evaluation: loads the final model, solves one problem at a time, and returns an integer prediction in `[0, 99999]`.

## Project structure

```
Olympiad-AI/
├── aimo3/                        # Core training package
│   ├── scripts/
│   │   ├── prepare.py
│   │   ├── sft.py
│   │   ├── mine.py / mine_baseline.py
│   │   ├── grpo.py / grpo_baseline.py
│   │   ├── evaluate.py
│   │   ├── solve.py
│   │   ├── optuna_tune_sft.py
│   │   └── helpers.py
│   ├── configs/                  # YAML configs per model/stage/experiment
│   │   └── old_configs/
│   └── extras/                   # Standalone Colab notebooks (baseline pipeline/eval)
│
├── notebooks/
│   ├── main_pipeline.ipynb       # End-to-end pipeline walkthrough — start here
│   ├── demo.ipynb
│   ├── eda/                      # Dataset exploration
│   ├── data-parsing/             # PDF/LaTeX olympiad problem parsing
│   └── training-eval/            # GRPO training + evaluation notebooks
│
├── requirements.txt
├── LICENSE
└── .gitignore
```

`data/` and `pdf_data/` (raw/processed datasets, checkpoints) are git-ignored — regenerate them by running `prepare.py`, or reach out for access to the processed splits.

## Quickstart

```bash
git clone https://github.com/AntonioTagliatti/Olympiad-AI.git
cd Olympiad-AI
pip install -r requirements.txt

python -m aimo3.scripts.prepare  --config aimo3/configs/data.yaml
python -m aimo3.scripts.sft      --config aimo3/configs/sft_qwen.yaml
python -m aimo3.scripts.evaluate --config aimo3/configs/evaluate_sft_qwen.yaml
python -m aimo3.scripts.mine     --config aimo3/configs/mine_qwen.yaml
python -m aimo3.scripts.grpo     --config aimo3/configs/grpo_qwen.yaml
python -m aimo3.scripts.evaluate --config aimo3/configs/evaluate_grpo_qwen.yaml
python -m aimo3.scripts.solve    --config aimo3/configs/solve.yaml
```

Swap `*_qwen*` configs for `*_deepseekmath*` to run the DeepSeek-Math variant instead.
