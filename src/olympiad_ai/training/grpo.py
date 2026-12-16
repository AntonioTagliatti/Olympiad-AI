"""Stage 5 - Group Relative Policy Optimization with verifiable rewards.

For each mined prompt the trainer samples ``group_size`` completions, scores
them with the rule-based rewards in ``rewards.py``, and pushes the policy
towards completions that beat their group's average, with a KL penalty
(``beta``) keeping it close to the starting checkpoint.

``grpo.start_from`` selects the starting point:

* ``sft``  - the SFT adapter from stage 2 (main pipeline)
* ``base`` - the untouched base model (the "RL without SFT" ablation)
"""

from __future__ import annotations

import logging
import os

from ..config import RunConfig
from ..modeling import build_trl_config, load_model_for_training, load_tokenizer, lora_config, set_seeds
from ..prompts import with_system_prompt
from .rewards import REWARD_FUNCTIONS
from .sft import save_run_metadata

log = logging.getLogger(__name__)


def _import_trl():
    try:
        from trl import GRPOConfig, GRPOTrainer
    except Exception as err:  # noqa: BLE001
        raise ImportError(
            "Could not import TRL's GRPO classes; this usually means incompatible "
            "trl/transformers/peft versions. See requirements-colab.txt for a known-good set."
        ) from err
    return GRPOConfig, GRPOTrainer


def load_rl_dataset(path: str, system_prompt: str):
    """Load a mined dataset and prepend the system prompt to each prompt."""
    from datasets import load_from_disk

    if not os.path.exists(path):
        raise FileNotFoundError(f"RL dataset not found: {path} (run `olympiad-ai mine` first)")
    ds = load_from_disk(path)
    if hasattr(ds, "keys") and "train" in ds:
        ds = ds["train"]
    missing = {"prompt", "expected_answer"} - set(ds.column_names)
    if missing:
        raise KeyError(f"RL dataset is missing columns {missing}")
    return ds.map(
        lambda ex: {
            "prompt": with_system_prompt(system_prompt, ex["prompt"]),
            "expected_answer": str(ex["expected_answer"]).strip(),
        },
        desc="Formatting RL prompts",
    )


def train_grpo(cfg: RunConfig) -> str:
    """Run GRPO for ``cfg`` and return the output directory."""
    GRPOConfig, GRPOTrainer = _import_trl()

    grpo = cfg.section("grpo")
    t = grpo.get("training", {})
    start = cfg.resolve_model(grpo.get("start_from", "sft"))
    data_path = cfg.path("mined")
    out_dir = cfg.path("grpo_model")
    log.info("GRPO %s | start=%s | data=%s | out=%s", cfg.name, start, data_path, out_dir)

    set_seeds(cfg.seed)
    train_ds = load_rl_dataset(data_path, cfg.system_prompt)
    tok = load_tokenizer(start, padding_side="left", fallback=cfg.base_model)
    model = load_model_for_training(start, grpo.get("quantization", {}))

    passthrough = {
        "learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps", "num_train_epochs",
        "max_prompt_length", "max_completion_length", "beta", "logging_steps", "save_steps", "save_total_limit",
        "bf16", "report_to", "optim", "max_steps", "warmup_steps", "lr_scheduler_type", "gradient_checkpointing",
        "weight_decay", "max_grad_norm", "scale_rewards", "loss_type", "temperature",
    }  # fmt: skip
    args = {k: v for k, v in t.items() if k in passthrough}
    args.update(output_dir=out_dir, num_generations=t["group_size"], seed=cfg.seed)
    trainer_args = build_trl_config(GRPOConfig, args)

    save_run_metadata(out_dir, cfg, stage="grpo", extra={"start_from": start, "rl_data": data_path})
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=list(REWARD_FUNCTIONS),
        args=trainer_args,
        train_dataset=train_ds,
        peft_config=lora_config(grpo["lora"]),
    )
    trainer.train()
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    log.info("Saved GRPO adapter to %s", out_dir)
    return out_dir
