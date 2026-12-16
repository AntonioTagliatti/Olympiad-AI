"""Stage 4 - mine hard problems to use as GRPO prompts.

The model (SFT checkpoint, or the base model for the no-SFT ablation) samples
``k`` solutions for each problem in a held-out split (``val2`` by default, so
RL prompts never overlap SFT training or the test set). A problem is kept for
RL when any enabled criterion fires:

* ``majority_wrong``       majority-vote answer != gold
* ``low_agreement``        winning answer has < threshold of the valid votes
* ``low_format_validity``  < threshold of samples produced a parseable answer
* ``no_valid_extraction``  no sample produced a parseable answer

The idea: RL signal is only informative where the model is not already
reliably right, so spend the (expensive) GRPO budget there.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter

from ..answers import Vote, majority_vote, normalize_answer
from ..config import RunConfig
from ..generation import generate
from ..modeling import load_model_for_inference, set_seeds
from ..prompts import problem_block, with_system_prompt
from .evaluate import load_split

log = logging.getLogger(__name__)

MINED_COLUMNS = ("prompt", "expected_answer", "problem", "majority_answer", "agreement",
                 "format_validity_rate", "n_valid_extractions", "vote_counts", "mine_reasons")  # fmt: skip


def mining_reasons(vote: Vote, gold: str, criteria: dict) -> list[str]:
    """Which failure criteria fire for this problem (empty list = model is fine)."""
    reasons = []
    if criteria.get("mine_if_majority_wrong", True) and vote.answer != gold:
        reasons.append("majority_wrong")
    if criteria.get("mine_if_low_agreement", True) and vote.agreement < float(
        criteria.get("low_agreement_threshold", 0.5)
    ):
        reasons.append("low_agreement")
    if criteria.get("mine_if_low_format_validity", True) and vote.format_valid_rate < float(
        criteria.get("low_format_validity_threshold", 0.5)
    ):
        reasons.append("low_format_validity")
    if criteria.get("mine_if_no_valid_extraction", True) and not vote.valid_answers:
        reasons.append("no_valid_extraction")
    return reasons


def mine_failures(cfg: RunConfig) -> str:
    """Run failure mining for ``cfg``; returns the saved dataset path."""
    from datasets import Dataset
    from tqdm import tqdm

    mine = cfg.section("mine")
    gen = mine.get("generation", {})
    criteria = mine.get("failure_criteria", {})
    model_path = cfg.resolve_model(mine.get("model", "sft"))
    out_path = cfg.path("mined")
    k = int(gen.get("k_solutions", 8))
    # v1 mined with the bare "Problem/Solution" prompt (no system prompt);
    # set mine.use_system_prompt: true to sample exactly as in evaluation.
    sys_prompt = cfg.system_prompt if mine.get("use_system_prompt", False) else ""

    set_seeds(cfg.seed)
    rows = load_split(mine.get("dataset_path") or cfg.path("splits"), mine.get("split", "val2"), mine.get("max_items"))
    tok, model = load_model_for_inference(model_path, tokenizer_fallback=cfg.base_model)
    log.info("Mining %d problems with %s (k=%d) -> %s", len(rows), model_path, k, out_path)

    mined, reasons_count, skipped = [], Counter(), 0
    for row in tqdm(rows, desc="Mining", unit="problem"):
        gold = normalize_answer(row.get("expected_answer"))
        if gold is None:
            skipped += 1
            continue
        block = problem_block(row.get("problem", ""))
        gens = generate(model, tok, with_system_prompt(sys_prompt, block), n=k,
                        max_new_tokens=int(gen.get("max_new_tokens", 512)),
                        temperature=float(gen.get("temperature", 0.7)), top_p=float(gen.get("top_p", 0.95)))  # fmt: skip
        vote = majority_vote(gens)
        reasons = mining_reasons(vote, gold, criteria)
        if not reasons:
            continue
        reasons_count.update(reasons)
        mined.append({
            "prompt": block,  # system prompt is added by the GRPO stage
            "expected_answer": gold,
            "problem": str(row.get("problem", "")),
            "majority_answer": vote.answer,
            "agreement": float(vote.agreement),
            "format_validity_rate": float(vote.format_valid_rate),
            "n_valid_extractions": len(vote.valid_answers),
            "vote_counts": json.dumps(dict(vote.counts)),
            "mine_reasons": reasons,
        })  # fmt: skip

    ds = Dataset.from_list(mined) if mined else Dataset.from_dict({c: [] for c in MINED_COLUMNS})
    os.makedirs(out_path, exist_ok=True)
    ds.save_to_disk(out_path)

    report = {
        "run": cfg.name, "model": model_path, "output_path": out_path, "k_solutions": k, "generation": gen,
        "failure_criteria": criteria,
        "stats": {"total_examples": len(rows), "mined_examples": len(mined),
                  "mined_rate": len(mined) / len(rows) if len(rows) else 0.0,
                  "skipped_invalid_gold": skipped, "reasons_count": dict(reasons_count)},
    }  # fmt: skip
    reports = cfg.path("reports")
    os.makedirs(reports, exist_ok=True)
    with open(os.path.join(reports, f"mining_report_{cfg.name}.json"), "w") as f:
        json.dump(report, f, indent=2)
    log.info("Mined %d / %d problems; reasons=%s", len(mined), len(rows), dict(reasons_count))
    return out_path
