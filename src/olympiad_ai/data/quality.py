"""Heuristic reasoning-quality rating for OpenMathReasoning solutions.

OpenMathReasoning ships several machine-generated solutions per problem, and
their quality varies a lot. Running an LLM judge over millions of rows was out
of budget, so each solution gets a cheap 0-100 score from five signals, which
is then bucketed into a 1-10 rating (**1 = best**, 10 = worst):

======================  ======  ============================================
Signal                  Weight  Definition
======================  ======  ============================================
answer alignment        45      last integer in the solution == gold answer
self-consistency        20      penalizes reassigned variables and
                                "wait / actually / I was wrong" cues
step clarity            15      density of connectives (therefore, thus, ...)
length control          10      120-2200 characters
low repetition          10      share of repeated word 3-grams
======================  ======  ============================================

The experiments in ``configs/data.yaml`` keep different rating bands
(exp1: 1-3, exp2: 1-5, exp3: 1-10) to test whether cleaner SFT data helps.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

RATING_COLUMN = "reasoning_quality_rating"

_LAST_INT_RE = re.compile(r"\b(-?\d+)\b")
_ASSIGN_RE = re.compile(r"\b([a-zA-Z])\s*=\s*(-?\d+)\b")
STEP_CUES = ("therefore", "thus", "hence", "so", "because", "then", "implies")
CORRECTION_CUES = ("actually", "wait", "i was wrong", "correction", "contradiction")


@dataclass(frozen=True)
class QualitySignals:
    answer_aligned: bool
    contradictions: int
    clarity: float  # connective cues per 100 tokens
    length_ok: bool
    repetition: float  # 0 = no repeated 3-grams

    @property
    def score(self) -> float:
        """0-100, higher is better."""
        return (
            45.0 * float(self.answer_aligned)
            + 20.0 * max(0.0, 1.0 - self.contradictions / 3.0)
            + 15.0 * min(1.0, self.clarity / 2.0)
            + 10.0 * float(self.length_ok)
            + 10.0 * max(0.0, 1.0 - self.repetition / 0.35)
        )

    @property
    def rating(self) -> int:
        """1-10 bucket, inverted so that 1 is best."""
        return int(max(1, min(10, 11 - round(self.score / 10.0))))


def repetition_ratio(text: str, n: int = 3) -> float:
    tokens = str(text).lower().split()
    if len(tokens) < n:
        return 0.0
    ngrams = [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return 1.0 - len(set(ngrams)) / len(ngrams)


def quality_signals(solution: str, expected_answer: object) -> QualitySignals:
    solution = str(solution or "")
    answer = str(expected_answer if expected_answer is not None else "").strip()
    lower = solution.lower()

    ints = _LAST_INT_RE.findall(solution)
    aligned = bool(ints) and ints[-1] == answer

    seen: dict[str, str] = {}
    contradictions = 0
    for var, val in _ASSIGN_RE.findall(solution):
        if var in seen and seen[var] != val:
            contradictions += 1
        seen[var] = val
    contradictions += sum(1 for cue in CORRECTION_CUES if cue in lower)

    n_tokens = max(1, len(solution.split()))
    clarity = 100.0 * sum(lower.count(cue) for cue in STEP_CUES) / n_tokens

    return QualitySignals(
        answer_aligned=aligned,
        contradictions=contradictions,
        clarity=clarity,
        length_ok=120 <= len(solution) <= 2200,
        repetition=repetition_ratio(solution),
    )


def reasoning_quality_rating(row: dict) -> int:
    """Rating (1 best - 10 worst) for a dataset row with
    ``generated_solution`` and ``expected_answer`` columns."""
    return quality_signals(row.get("generated_solution", ""), row.get("expected_answer", "")).rating
