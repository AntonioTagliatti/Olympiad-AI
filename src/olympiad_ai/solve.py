"""Stage 7 - competition-style inference: one integer answer per problem.

Samples ``n_samples`` solutions per problem, majority-votes the parsed answers
and writes ``{"problem_id", "predicted_answer", ...}`` lines to a JSONL file.
Falls back to ``0`` when no sample yields a valid answer (the competition
requires an answer for every problem).
"""

from __future__ import annotations

import json
import logging
import os

from .answers import majority_vote
from .config import RunConfig
from .generation import generate
from .modeling import load_model_for_inference, set_seeds
from .prompts import build_prompt

log = logging.getLogger(__name__)
FALLBACK_ANSWER = 0


def solve_problem(model, tok, problem: str, system_prompt: str, gen: dict) -> dict:
    gens = generate(model, tok, build_prompt(problem, system_prompt), n=int(gen.get("n_samples", 8)),
                    max_new_tokens=int(gen.get("max_new_tokens", 512)),
                    temperature=float(gen.get("temperature", 0.7)), top_p=float(gen.get("top_p", 0.95)))  # fmt: skip
    vote = majority_vote(gens)
    return {
        "predicted_answer": int(vote.answer) if vote.answer is not None else FALLBACK_ANSWER,
        "agreement": vote.agreement,
        "n_valid_extractions": len(vote.valid_answers),
    }


def solve(cfg: RunConfig, which: str = "grpo", dataset_path: str | None = None, output: str | None = None) -> str:
    from datasets import load_from_disk

    s = cfg.section("solve")
    gen = s.get("generation", {})
    ckpt = cfg.resolve_model(which)
    dataset_path = dataset_path or s.get("dataset_path") or cfg.path("splits")
    output = output or os.path.join(cfg.path("reports"), f"preds_{which}_{cfg.name}.jsonl")

    set_seeds(cfg.seed)
    ds = load_from_disk(dataset_path)
    if hasattr(ds, "keys"):
        ds = ds["test"] if "test" in ds else ds[list(ds.keys())[0]]
    tok, model = load_model_for_inference(ckpt, tokenizer_fallback=cfg.base_model)

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w") as f:
        for idx, row in enumerate(ds):
            pred = solve_problem(model, tok, row.get("problem", ""), cfg.system_prompt, gen)
            f.write(json.dumps({"problem_id": str(row.get("problem_id", idx)), **pred}) + "\n")
            if (idx + 1) % 10 == 0:
                log.info("Solved %d/%d", idx + 1, len(ds))
    log.info("Wrote predictions to %s", output)
    return output
