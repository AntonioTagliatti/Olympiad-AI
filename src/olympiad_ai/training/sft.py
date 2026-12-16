"""Stage 2 - supervised fine-tuning with QLoRA.

Trains a LoRA adapter on a 4-bit quantized base model to reproduce
OpenMathReasoning solutions in the project's prompt format. The loss is
computed on the completion only (prompt tokens are masked with ``-100``).
"""

from __future__ import annotations

import logging
import os

import yaml

from ..config import RunConfig
from ..modeling import (
    align_pad_token,
    build_trl_config,
    load_model_for_training,
    load_tokenizer,
    lora_config,
    set_seeds,
)
from ..prompts import build_completion, build_prompt

log = logging.getLogger(__name__)
IGNORE_INDEX = -100


class PaddingCollator:
    """Pad pre-tokenized examples; labels are padded with ``-100``."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        import torch

        labels = [f.pop("labels") for f in features]
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        width = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([lab + [IGNORE_INDEX] * (width - len(lab)) for lab in labels], dtype=torch.long)
        return batch


def tokenize_batch(examples, system_prompt, tokenizer, max_length, completion_only_loss=True, append_eos=True):
    """Tokenize prompt+completion once and precompute (masked) labels.

    ``append_eos`` ends every untruncated example with the EOS token so the
    model learns to stop after ``FINAL_ANSWER: n``. v1 did not do this (see
    docs/postmortem.md, A6): its SFT models kept generating after the answer,
    and evaluation then scored the *last* ``FINAL_ANSWER`` they invented.
    Truncated examples get no EOS, so the model is never taught to stop
    mid-solution.
    """
    prompts, texts = [], []
    for problem, reasoning, answer in zip(
        examples["problem"], examples["generated_solution"], examples["expected_answer"]
    ):
        prompt = build_prompt(problem, system_prompt)
        prompts.append(prompt)
        texts.append(prompt + build_completion(reasoning, answer))

    full = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max_length)
    eos = getattr(tokenizer, "eos_token_id", None)
    if append_eos and eos is not None:
        for ids, mask in zip(full["input_ids"], full["attention_mask"]):
            if max_length is None or len(ids) < max_length:
                ids.append(eos)
                mask.append(1)
    prompt_ids = tokenizer(prompts, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]

    labels = []
    for ids, p_ids in zip(full["input_ids"], prompt_ids):
        lab = list(ids)
        if completion_only_loss:
            k = min(len(p_ids), len(lab))
            lab[:k] = [IGNORE_INDEX] * k
        labels.append(lab)
    return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "labels": labels}


def _filter_by_rating(ds, data_section: dict, name: str):
    lo, hi = data_section.get("quality_rating_min"), data_section.get("quality_rating_max")
    col = data_section.get("quality_rating_column", "reasoning_quality_rating")
    if (lo is None and hi is None) or col not in ds.column_names:
        return ds
    lo, hi = int(lo or 1), int(hi or 10)
    out = ds.filter(lambda r: lo <= int(r[col]) <= hi, desc=f"{name}: rating filter")
    log.info("%s: %d -> %d rows after rating filter [%d, %d]", name, len(ds), len(out), lo, hi)
    return out


def train_sft(cfg: RunConfig) -> str:
    """Run SFT for ``cfg`` and return the output directory."""
    from datasets import load_from_disk
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    sft = cfg.section("sft")
    train_cfg = sft.get("training", {})
    out_dir = cfg.path("sft_model")
    splits_path = cfg.path("splits")
    init_from = sft.get("starting_checkpoint") or cfg.base_model
    max_len = train_cfg.get("max_length", train_cfg.get("max_seq_length"))

    log.info("SFT %s | model=%s | data=%s | out=%s", cfg.name, init_from, splits_path, out_dir)
    set_seeds(cfg.seed)
    if train_cfg.get("tf32"):
        import torch

        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    splits = load_from_disk(splits_path)
    train_raw = _filter_by_rating(splits["train"], sft.get("data", {}), "train")
    val_raw = _filter_by_rating(splits["val"], sft.get("data", {}), "val")

    tok = load_tokenizer(init_from, padding_side="right")
    tok_kwargs = dict(
        system_prompt=cfg.system_prompt,
        tokenizer=tok,
        max_length=max_len,
        completion_only_loss=bool(train_cfg.get("completion_only_loss", True)),
        append_eos=bool(train_cfg.get("append_eos", True)),
    )
    train_ds = train_raw.map(tokenize_batch, batched=True, fn_kwargs=tok_kwargs, remove_columns=train_raw.column_names)
    val_ds = val_raw.map(tokenize_batch, batched=True, fn_kwargs=tok_kwargs, remove_columns=val_raw.column_names)

    model = load_model_for_training(init_from, sft.get("quantization", {}))
    align_pad_token(model, tok)

    trainer_keys = {
        "per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps",
        "num_train_epochs", "learning_rate", "warmup_steps", "logging_steps", "eval_steps", "save_steps",
        "save_total_limit", "save_strategy", "bf16", "report_to", "gradient_checkpointing", "packing", "optim",
        "max_steps", "weight_decay", "lr_scheduler_type", "metric_for_best_model", "greater_is_better",
        "load_best_model_at_end",
    }  # fmt: skip
    args = {k: v for k, v in train_cfg.items() if k in trainer_keys}
    args.update(output_dir=out_dir, max_length=max_len, seed=cfg.seed,
                eval_strategy=train_cfg.get("eval_strategy", train_cfg.get("evaluation_strategy", "no")))  # fmt: skip
    trainer_args = build_trl_config(
        SFTConfig, args, aliases={"max_length": "max_seq_length", "eval_strategy": "evaluation_strategy"}
    )

    callbacks = []
    if train_cfg.get("early_stopping_patience") is not None:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=train_cfg["early_stopping_patience"],
                early_stopping_threshold=train_cfg.get("early_stopping_threshold", 0.0),
            )
        )

    save_run_metadata(out_dir, cfg, stage="sft", extra={"init_from": init_from, "splits": splits_path})
    trainer = SFTTrainer(
        model=model,
        args=trainer_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        peft_config=lora_config(sft["lora"]),
        data_collator=PaddingCollator(tok),
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=sft.get("resume_from_checkpoint"))
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    log.info("Saved SFT adapter to %s", out_dir)
    return out_dir


def save_run_metadata(out_dir: str, cfg: RunConfig, stage: str, extra: dict) -> None:
    """Write the fully-resolved config next to the checkpoint for provenance."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{stage}_config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg.raw, f, sort_keys=False)
    with open(os.path.join(out_dir, "run_summary.yaml"), "w") as f:
        summary = {"stage": stage, "run": cfg.name, "model_key": cfg.model_key, "experiment": cfg.experiment,
                   "base_model": cfg.base_model, "output_dir": out_dir, **extra}  # fmt: skip
        yaml.safe_dump(summary, f, sort_keys=False)
