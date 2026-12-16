"""Row filters and problem-level splitting.

Pure Python so it can be unit-tested without downloading the dataset.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

# Keys in ``dataset.filtering`` (configs/data.yaml) that configure the filter
# itself. Every *other* key is an exact-match column constraint,
# e.g. ``problem_type: has_answer_extracted``.
CONTROL_KEYS = {
    "non_null_columns",
    "require_single_integer_final_answer",
    "final_answer_column",
    "final_answer_min",
    "final_answer_max",
    "debug_print_dropped_samples",
    "debug_dropped_sample_limit",
    "debug_dropped_scan_limit",
}

SPLIT_NAMES = ("train", "val", "val2", "test")


def parse_strict_integer(value: Any) -> int | None:
    """Parse a gold answer that must be exactly one integer token.

    ``"42"`` -> 42, ``42.0`` -> 42, ``"x = 42"`` / ``"3/4"`` / ``"1,000"`` -> None.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())
    return None


def drop_reason(row: dict, cfg: dict) -> str | None:
    """Why ``row`` fails the filter in ``cfg``, or ``None`` if it passes."""
    for key, expected in cfg.items():
        if key not in CONTROL_KEYS and row.get(key) != expected:
            return f"mismatch:{key}"

    for col in cfg.get("non_null_columns", []):
        val = row.get(col)
        if val is None:
            return f"null:{col}"
        if isinstance(val, str) and not val.strip():
            return f"blank:{col}"

    if cfg.get("require_single_integer_final_answer", True):
        col = cfg.get("final_answer_column", "expected_answer")
        parsed = parse_strict_integer(row.get(col))
        if parsed is None:
            return f"invalid_integer:{col}"
        if not cfg.get("final_answer_min", 0) <= parsed <= cfg.get("final_answer_max", 99_999):
            return f"out_of_range:{col}"
    return None


def keep_row(row: dict, cfg: dict) -> bool:
    return drop_reason(row, cfg) is None


def split_by_problem(rows: Iterable[dict], fractions: dict[str, float], seed: int) -> dict[str, list[dict]]:
    """Split rows into train/val/val2/test **by unique problem text**.

    OpenMathReasoning has several solutions per problem. Splitting rows at
    random would put the same problem in train and test; grouping by the
    stripped problem text prevents that leakage.

    ``val`` is used for SFT early stopping, ``val2`` is the pool that failure
    mining draws RL prompts from, and ``test`` is held out for evaluation.
    """
    fr = {name: float(fractions.get(name, 0.0)) for name in SPLIT_NAMES}
    total = sum(fr.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {total}")

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["problem"]).strip()].append(row)

    problems = list(groups)
    random.Random(seed).shuffle(problems)
    n = len(problems)

    bounds, start = {}, 0
    for name in SPLIT_NAMES[:-1]:
        end = start + int(fr[name] * n)
        bounds[name] = (start, end)
        start = end
    bounds["test"] = (start, n)  # remainder goes to test

    return {name: [row for p in problems[lo:hi] for row in groups[p]] for name, (lo, hi) in bounds.items()}
