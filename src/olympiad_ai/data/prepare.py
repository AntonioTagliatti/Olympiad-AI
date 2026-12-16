"""Stage 1 - build train/val/val2/test splits from NVIDIA OpenMathReasoning.

Pipeline (per experiment in ``configs/data.yaml``):

1. keep rows with ``problem_type == has_answer_extracted``, non-empty fields
   and a gold answer that is a single integer in ``[0, 99999]``
2. score every solution with the heuristic quality rating (``quality.py``)
3. shuffle with the experiment seed and keep ratings in the experiment's band
4. take the first ``N`` rows
5. split by unique problem (no problem appears in two splits)
6. save as a Hugging Face ``DatasetDict`` under
   ``<root>/processed_splits/omr_aimo3/splits/<experiment>/<N>``
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable

from .filters import drop_reason, keep_row, split_by_problem
from .quality import RATING_COLUMN, reasoning_quality_rating

log = logging.getLogger(__name__)


def splits_dir(root: str, experiment: str, n: int) -> str:
    # Must match paths.splits in configs/base.yaml.
    return os.path.join(root, "processed_splits", "omr_aimo3", "splits", experiment, str(n))


def load_filtered(data_cfg: dict):
    """Load the raw dataset, apply row filters and add the quality rating column."""
    from datasets import load_from_disk

    ds_cfg = data_cfg["dataset"]
    filt = ds_cfg["filtering"]
    raw = load_from_disk(ds_cfg["path"])
    log.info("Loaded %s rows; columns=%s", f"{len(raw):,}", raw.column_names)

    filtered = raw.filter(keep_row, fn_kwargs={"cfg": filt}, load_from_cache_file=False, desc="Filtering rows")
    log.info("After filters: %s rows", f"{len(filtered):,}")

    if filt.get("debug_print_dropped_samples"):
        _log_dropped(raw, filt)

    return filtered.map(lambda r: {RATING_COLUMN: reasoning_quality_rating(r)}, desc="Quality rating")


def _log_dropped(raw, filt: dict) -> None:
    limit = int(filt.get("debug_dropped_sample_limit", 10))
    scan = min(len(raw), int(filt.get("debug_dropped_scan_limit", 50_000)))
    col = filt.get("final_answer_column", "expected_answer")
    shown = 0
    for i in range(scan):
        reason = drop_reason(raw[i], filt)
        if reason:
            log.info("dropped idx=%d reason=%s answer=%r", i, reason, raw[i].get(col))
            shown += 1
            if shown >= limit:
                break


def prepare(data_cfg: dict, root: str, experiments: Iterable[str] | None = None) -> dict:
    """Build and save splits for the given experiments (default: all).

    The expensive load + filter + rating pass runs once and is shared.
    """
    from datasets import Dataset, DatasetDict

    all_exps = data_cfg["experiments"]
    names = list(experiments) if experiments else list(all_exps)
    unknown = sorted(set(names) - set(all_exps))
    if unknown:
        raise ValueError(f"Unknown experiments: {unknown}")

    rated = load_filtered(data_cfg)
    shuffled_by_seed: dict = {}
    outputs = {}

    for name in names:
        exp = all_exps[name]
        seed, n = exp["seed"], exp["N"]
        lo, hi = int(exp.get("quality_rating_min", 1)), int(exp.get("quality_rating_max", 10))
        if lo > hi:
            raise ValueError(f"{name}: quality rating range {lo} > {hi}")

        if seed not in shuffled_by_seed:
            shuffled_by_seed[seed] = rated.shuffle(seed=seed)
        pool = shuffled_by_seed[seed].filter(
            lambda r, lo=lo, hi=hi: lo <= int(r[RATING_COLUMN]) <= hi, desc=f"{name}: rating"
        )
        selection = pool.select(range(min(n, len(pool))))
        log.info("%s: %s rows with rating in [%d, %d]; using %s", name, f"{len(pool):,}", lo, hi, f"{len(selection):,}")

        parts = split_by_problem(selection, exp["splits"], seed)
        dd = DatasetDict({k: Dataset.from_list(v) for k, v in parts.items()})
        out = splits_dir(root, name, n)
        os.makedirs(out, exist_ok=True)
        dd.save_to_disk(out)
        log.info("%s: saved %s -> %s", name, {k: len(v) for k, v in dd.items()}, out)
        outputs[name] = dd
    return outputs


__all__ = ["prepare", "load_filtered", "splits_dir"]
