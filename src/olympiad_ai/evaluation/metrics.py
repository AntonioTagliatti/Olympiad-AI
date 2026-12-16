"""Evaluation metrics and confidence intervals (pure Python).

Evaluations in this project ran on 50 problems per model because each
maj@8 pass costs ~400 long generations on a single GPU. At that size a
single problem moves accuracy by 2 percentage points, so every reported
accuracy should carry an interval. The Wilson score interval is used because
it behaves well near 0 and for small n, unlike the normal approximation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% (by default) Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for paired correct/incorrect outcomes.

    ``b`` = problems model A solved and B did not; ``c`` = the reverse.
    Use this to compare two models evaluated on the *same* problems.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


@dataclass
class Accuracy:
    correct: int
    n: int

    @property
    def rate(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def ci95(self) -> tuple[float, float]:
        return wilson_interval(self.correct, self.n)

    def to_dict(self) -> dict:
        lo, hi = self.ci95
        return {**asdict(self), "rate": self.rate, "ci95_low": lo, "ci95_high": hi}


def format_rate(rate: float | None, n: int | None = None) -> str:
    """``0.12, n=50`` -> ``"12.0% [5.6, 23.8]"``."""
    if rate is None:
        return "-"
    if not n:
        return f"{100 * rate:.1f}%"
    lo, hi = wilson_interval(round(rate * n), n)
    return f"{100 * rate:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
