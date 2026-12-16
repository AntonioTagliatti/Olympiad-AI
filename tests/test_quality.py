import random
import re

from olympiad_ai.data.quality import quality_signals, reasoning_quality_rating


def v1_rating(row):  # verbatim logic of aimo3/scripts/prepare.py
    solution = str(row.get("generated_solution", ""))
    answer = str(row.get("expected_answer", "")).strip()
    m = re.findall(r"\b(-?\d+)\b", solution)
    align_ok = 1.0 if m and m[-1] == answer else 0.0
    seen, contradictions = {}, 0
    for var, val in re.findall(r"\b([a-zA-Z])\s*=\s*(-?\d+)\b", solution):
        if var in seen and seen[var] != val:
            contradictions += 1
        seen[var] = val
    contradictions += sum(
        1 for c in ("actually", "wait", "i was wrong", "correction", "contradiction") if c in solution.lower()
    )
    tokens = max(1, len(solution.split()))
    clarity = (
        100.0
        * sum(solution.lower().count(c) for c in ("therefore", "thus", "hence", "so", "because", "then", "implies"))
        / tokens
    )
    length_ok = 1.0 if 120 <= len(solution) <= 2200 else 0.0
    toks = solution.lower().split()
    if len(toks) < 3:
        rep = 0.0
    else:
        ng = [" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)]
        rep = 1.0 - len(set(ng)) / len(ng)
    score = (
        45 * align_ok
        + 20 * max(0.0, 1 - contradictions / 3)
        + 15 * min(1.0, clarity / 2)
        + 10 * length_ok
        + 10 * max(0.0, 1 - rep / 0.35)
    )
    return int(max(1, min(10, 11 - round(score / 10.0))))


def test_good_solution_rates_well():
    sol = (
        "Let x be the number. Since 2x + 5 = 17, we get 2x = 12. Therefore x = 6, "
        "because dividing both sides by 2 is valid. Thus the answer is 6."
    )
    assert quality_signals(sol, "6").answer_aligned
    assert reasoning_quality_rating({"generated_solution": sol, "expected_answer": "6"}) <= 3


def test_bad_solution_rates_badly():
    sol = "wait wait actually x = 1 x = 2 x = 3 " * 5
    assert reasoning_quality_rating({"generated_solution": sol, "expected_answer": "9"}) >= 8


def test_matches_v1_on_random_text():
    rng = random.Random(0)
    words = ["so", "thus", "x", "=", "3", "4", "wait", "therefore", "the", "answer", "is", "12", "y", "because"]
    for _ in range(300):
        sol = " ".join(rng.choice(words) for _ in range(rng.randint(0, 400)))
        row = {"generated_solution": sol, "expected_answer": rng.choice(["3", "4", "12"])}
        assert reasoning_quality_rating(row) == v1_rating(row)
