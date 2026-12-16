# Archived notebooks

Historical notebooks, kept for provenance. They are not maintained and import
the v1 `aimo3` package (git tag `v1-colab`).

| Notebook | What it was |
|---|---|
| `v2_prototype_deepseekmath_sft.ipynb` | Self-contained V2 prototype presented mid-project: QLoRA SFT of DeepSeek-Math-7B on 1,000 rows + majority-vote solver. Ends with its result screenshot (pass@1 4%, maj@8 6-8% on 50 problems), which motivated adding RL. |
| `baseline_models_eval.ipynb` | Zero-shot evaluation of the base Qwen3-8B and DeepSeek-Math-7B models. |
| `baseline_grpo_pipeline.ipynb` | The "no SFT" ablation: mine with the base model, then GRPO from the base model. |
| `pdf-parsing/` | Early attempt to build a dataset by scraping olympiad PDFs (SVSU Math Olympics, Evan Chen's notes) and converting them to LaTeX. Dropped in favour of the much larger NVIDIA OpenMathReasoning dataset ("Dropping of PDF parser" in the V2 presentation). `ec_pdf_parser` still references two undefined debug variables in its last cell. |
