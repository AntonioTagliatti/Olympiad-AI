import random
from collections import defaultdict

import pytest

from olympiad_ai.data.filters import drop_reason, keep_row, parse_strict_integer, split_by_problem

CFG = {
    "problem_type": "has_answer_extracted",
    "non_null_columns": ["expected_answer", "generated_solution", "problem"],
    "require_single_integer_final_answer": True,
    "final_answer_column": "expected_answer",
    "final_answer_min": 0,
    "final_answer_max": 99999,
}


def row(**kw):
    base = {"problem_type": "has_answer_extracted", "problem": "p", "generated_solution": "s", "expected_answer": "5"}
    return {**base, **kw}


@pytest.mark.parametrize(
    "value, expected",
    [("5", 5), (" -2 ", -2), (3.0, 3), (3.5, None), ("1,000", None), ("x=5", None), (True, None), (None, None)],
)
def test_parse_strict_integer(value, expected):
    assert parse_strict_integer(value) == expected


def test_drop_reasons():
    assert keep_row(row(), CFG)
    assert drop_reason(row(problem_type="has_answer_mined"), CFG) == "mismatch:problem_type"
    assert drop_reason(row(generated_solution="  "), CFG) == "blank:generated_solution"
    assert drop_reason(row(expected_answer="\\frac{1}{2}"), CFG) == "invalid_integer:expected_answer"
    assert drop_reason(row(expected_answer="100000"), CFG) == "out_of_range:expected_answer"


def _rows(n_problems=200, max_solutions=4, seed=1):
    rng = random.Random(seed)
    return [
        {"problem": f"problem {i}", "sol": j} for i in range(n_problems) for j in range(rng.randint(1, max_solutions))
    ]


FRACTIONS = {"train": 0.7, "val": 0.1, "val2": 0.1, "test": 0.1}


def test_split_has_no_problem_leakage():
    parts = split_by_problem(_rows(), FRACTIONS, seed=42)
    owners = defaultdict(set)
    for name, rows in parts.items():
        for r in rows:
            owners[r["problem"]].add(name)
    assert all(len(v) == 1 for v in owners.values())
    assert sum(len(v) for v in parts.values()) == len(_rows())


def test_split_sizes_and_determinism():
    a = split_by_problem(_rows(), FRACTIONS, seed=42)
    b = split_by_problem(_rows(), FRACTIONS, seed=42)
    assert a == b
    n_problems = {k: len({r["problem"] for r in v}) for k, v in a.items()}
    assert n_problems == {"train": 140, "val": 20, "val2": 20, "test": 20}


def test_split_matches_v1_algorithm():
    rows = _rows()
    groups = defaultdict(list)
    for r in rows:
        groups[r["problem"].strip()].append(r)
    problems = list(groups)
    random.Random(42).shuffle(problems)
    n = len(problems)
    t, v1 = int(0.7 * n), int(0.7 * n) + int(0.1 * n)
    v2 = v1 + int(0.1 * n)
    expected_test = [r for p in problems[v2:] for r in groups[p]]
    assert split_by_problem(rows, FRACTIONS, seed=42)["test"] == expected_test
    assert split_by_problem(rows, FRACTIONS, seed=42)["train"] == [r for p in problems[:t] for r in groups[p]]


def test_bad_fractions():
    with pytest.raises(ValueError):
        split_by_problem(_rows(), {"train": 0.9, "test": 0.2}, seed=0)
