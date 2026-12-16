"""Optuna search over SFT hyperparameters.

Each trial trains an SFT adapter and scores it with the evaluation stage on a
slice of the **val** split. The learning rate used in the final SFT runs
(1.80e-5) came from this search. v1 scored trials on the *test* split (the
evaluation default), overlapping the final 50 test problems; see
docs/postmortem.md, A7. Pass ``split="test"`` only to reproduce that.
"""

from __future__ import annotations

import copy
import json
import logging
import os

from ..config import RunConfig

log = logging.getLogger(__name__)

SEARCH_SPACE = {
    "learning_rate": ("float_log", 1e-5, 5e-5),
    "gradient_accumulation_steps": ("categorical", [4, 8, 16]),
    "max_seq_length": ("categorical", [1024, 1536, 2048]),
    "warmup_steps": ("categorical", [10, 50, 100]),
}


def _suggest(trial, name, spec):
    kind = spec[0]
    if kind == "float_log":
        return trial.suggest_float(name, spec[1], spec[2], log=True)
    return trial.suggest_categorical(name, spec[1])


def tune_sft(
    cfg: RunConfig, n_trials: int = 5, metric: str = "pass1", workdir: str | None = None, split: str = "val"
) -> dict:
    import optuna

    from ..evaluation.evaluate import run_evaluation
    from .sft import train_sft

    workdir = workdir or os.path.join(cfg.path("reports"), "optuna_sft")
    os.makedirs(workdir, exist_ok=True)

    def objective(trial):
        raw = copy.deepcopy(cfg.raw)
        trial_root = os.path.join(workdir, f"trial_{trial.number}")
        raw["run"]["name"] = f"{cfg.name}_trial{trial.number}"
        raw["paths"]["sft_model"] = os.path.join(trial_root, "model")
        raw["paths"]["reports"] = trial_root
        training = raw.setdefault("sft", {}).setdefault("training", {})
        for name, spec in SEARCH_SPACE.items():
            training[name] = _suggest(trial, name, spec)
        training["packing"] = False
        raw.setdefault("evaluate", {}).update(split=split, max_items=100, majn_max_items=50)

        trial_cfg = RunConfig(raw, source=f"{cfg.source}#trial{trial.number}")
        train_sft(trial_cfg)
        results = run_evaluation(trial_cfg, which="sft", label=f"trial{trial.number}")
        score = (
            results["pass1"]["pass@1"]
            if metric == "pass1"
            else next(v for k, v in results["majn"].items() if k.startswith("maj@"))
        )
        trial.set_user_attr("checkpoint", trial_cfg.path("sft_model"))
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best = {"trial": study.best_trial.number, "value": study.best_value, "metric": metric,
            "params": study.best_trial.params, "checkpoint": study.best_trial.user_attrs.get("checkpoint")}  # fmt: skip
    with open(os.path.join(workdir, "best_result.json"), "w") as f:
        json.dump(best, f, indent=2)
    log.info("Best trial: %s", best)
    return best
