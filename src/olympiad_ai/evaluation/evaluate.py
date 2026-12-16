"""Stages 3 and 6 - evaluate a checkpoint on a held-out split.

Metrics
-------
* ``pass@1``      greedy decoding, one attempt per problem
* ``maj@N``       N samples (T=0.7, top-p=0.95), majority vote over parsed answers
* format validity, and the average agreement of the winning answer

The JSON report keeps the v1 schema (``pass1`` / ``majn`` blocks) so old and
new reports can be aggregated by ``scripts/collect_results.py``; v2 adds 95%
Wilson intervals and a per-problem JSONL file for paired comparisons.
"""

from __future__ import annotations

import json
import logging
import os

from ..answers import extract_answer, majority_vote, normalize_answer
from ..config import RunConfig
from ..generation import generate
from ..modeling import load_model_for_inference, set_seeds
from ..prompts import build_prompt
from .metrics import Accuracy

log = logging.getLogger(__name__)


def load_split(path: str, split: str, limit: int | None = None):
    from datasets import load_from_disk

    ds = load_from_disk(path)
    if hasattr(ds, "keys"):
        if split not in ds:
            raise ValueError(f"Split {split!r} not in {path} (have {list(ds.keys())})")
        ds = ds[split]
    if limit is not None:
        ds = ds.select(range(min(int(limit), len(ds))))
    return ds


def evaluate_model(model, tok, rows, system_prompt: str, ev: dict) -> tuple[dict, list[dict]]:
    """Score ``rows`` (dicts with ``problem`` and ``expected_answer``)."""
    from tqdm import tqdm

    n_samples = int(ev.get("majn_n_samples", 8))
    do_pass1, do_majn = ev.get("eval_pass1", True), ev.get("eval_majn", True)
    pass1_limit = ev.get("max_items", 100)
    majn_limit = ev.get("majn_max_items", 50)

    records = []
    p1_correct = p1_valid = p1_n = 0
    mj_correct = mj_any_valid = mj_n = 0
    valid_votes = total_votes = 0
    agreement_sum = 0.0

    for i, row in enumerate(tqdm(rows, desc="Evaluating", unit="problem")):
        gold = normalize_answer(row["expected_answer"])
        prompt = build_prompt(row["problem"], system_prompt)
        rec: dict = {"idx": i, "gold": gold}

        if do_pass1 and (pass1_limit is None or i < pass1_limit):
            text = generate(model, tok, prompt, greedy=True, max_new_tokens=ev.get("pass1_max_new_tokens", 512))[0]
            pred = extract_answer(text)
            rec.update(pass1_pred=pred, pass1_correct=pred is not None and pred == gold)
            p1_n += 1
            p1_valid += pred is not None
            p1_correct += rec["pass1_correct"]

        if do_majn and (majn_limit is None or i < majn_limit):
            gens = generate(
                model, tok, prompt, n=n_samples,
                max_new_tokens=ev.get("majn_max_new_tokens", 512),
                temperature=ev.get("majn_temperature", 0.7),
                top_p=ev.get("majn_top_p", 0.95),
            )  # fmt: skip
            vote = majority_vote(gens)
            rec.update(majn_pred=vote.answer, majn_correct=vote.answer is not None and vote.answer == gold,
                       votes=dict(vote.counts))  # fmt: skip
            mj_n += 1
            mj_correct += rec["majn_correct"]
            valid_votes += len(vote.valid_answers)
            total_votes += n_samples
            if vote.valid_answers:
                mj_any_valid += 1
                agreement_sum += vote.agreement
        records.append(rec)

    results: dict = {}
    if do_pass1:
        acc = Accuracy(p1_correct, p1_n)
        results["pass1"] = {"pass@1": acc.rate, "format_valid_rate": p1_valid / p1_n if p1_n else 0.0,
                            "n": p1_n, "ci95": list(acc.ci95)}  # fmt: skip
    if do_majn:
        acc = Accuracy(mj_correct, mj_n)
        results["majn"] = {
            f"maj@{n_samples}": acc.rate,
            "per_sample_format_valid_rate": valid_votes / total_votes if total_votes else 0.0,
            "per_problem_any_valid_rate": mj_any_valid / mj_n if mj_n else 0.0,
            "avg_agreement_rate": agreement_sum / mj_any_valid if mj_any_valid else 0.0,
            "n": mj_n,
            "ci95": list(acc.ci95),
        }
    return results, records


def run_evaluation(cfg: RunConfig, which: str = "sft", label: str | None = None) -> dict:
    """Evaluate ``which`` (``base`` / ``sft`` / ``grpo`` / a path) for run ``cfg``."""
    ev = cfg.section("evaluate")
    checkpoint = cfg.resolve_model(which)
    dataset_path = ev.get("dataset_path") or cfg.path("splits")
    split = ev.get("split", "test")
    label = label or f"{which}_{cfg.name}"

    set_seeds(cfg.seed)
    limit = max(int(ev.get("max_items") or 0), int(ev.get("majn_max_items") or 0)) or None
    rows = load_split(dataset_path, split, limit)
    tok, model = load_model_for_inference(checkpoint, tokenizer_fallback=cfg.base_model)

    log.info("Evaluating %s on %s[%s] (%d problems)", checkpoint, dataset_path, split, len(rows))
    results, records = evaluate_model(model, tok, rows, cfg.system_prompt, ev)
    results["metadata"] = {
        "label": label, "run": cfg.name, "model_key": cfg.model_key, "experiment": cfg.experiment,
        "stage": which, "checkpoint": checkpoint, "dataset_path": dataset_path, "split": split,
        "generation": {k: v for k, v in ev.items() if k.startswith(("pass1_", "majn_"))},
    }  # fmt: skip

    out_dir = cfg.path("reports")
    os.makedirs(out_dir, exist_ok=True)
    report = os.path.join(out_dir, f"evaluation_report_{label}.json")
    with open(report, "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, f"evaluation_problems_{label}.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    log.info("Saved %s", report)
    print(json.dumps({k: v for k, v in results.items() if k != "metadata"}, indent=2))
    return results
