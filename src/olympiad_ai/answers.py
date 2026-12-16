"""Answer extraction, normalization and voting.

Every stage of the pipeline (SFT data checks, failure mining, GRPO rewards,
evaluation and final solving) has to turn free-form model output into a single
competition answer: an integer in ``[0, 99999]``. Keeping that logic in one
module guarantees that the reward the model is trained on and the metric it is
scored on agree on what "the answer" is.

Pure Python, no ML dependencies, fully unit-tested.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

ANSWER_MIN = 0
ANSWER_MAX = 99_999

# "FINAL_ANSWER: 123" (the format every prompt asks for). 1-5 digits only, so
# out-of-range answers never match and fall through to the fallback.
FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER:\s*([0-9]{1,5})\b")
# Fallback: any standalone 1-5 digit integer.
LAST_INT_RE = re.compile(r"\b(\d{1,5})\b")
# Loose check used by the format reward: tag present with any integer.
FORMAT_RE = re.compile(r"FINAL_ANSWER\s*:\s*-?\d+")


def normalize_answer(value: object) -> str | None:
    """Return the canonical string form of an answer in ``[0, 99999]``, else ``None``.

    Strips whitespace and thousands separators, removes a leading ``+`` and
    leading zeros. Negative, non-integer and out-of-range values are rejected.

    >>> normalize_answer(" 1,024 ")
    '1024'
    >>> normalize_answer("-3") is None
    True
    """
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip()
    for ch in (" ", "\n", "\t", ","):
        s = s.replace(ch, "")
    if s.startswith("+"):
        s = s[1:]
    if not s or not s.isdigit():
        return None
    v = int(s)
    if not (ANSWER_MIN <= v <= ANSWER_MAX):
        return None
    return str(v)


def extract_tagged_answer(text: str) -> str | None:
    """Return the *last* ``FINAL_ANSWER: <n>`` value in ``text``, if any."""
    matches = FINAL_ANSWER_RE.findall(str(text))
    return matches[-1] if matches else None


def extract_last_integer(text: str) -> str | None:
    """Return the last standalone 1-5 digit integer in ``text``, if any."""
    matches = LAST_INT_RE.findall(str(text))
    return matches[-1] if matches else None


def extract_answer(text: str | None) -> str | None:
    """Extract and normalize the model's answer.

    Prefers the explicit ``FINAL_ANSWER:`` tag and falls back to the last
    integer in the text. Returns ``None`` when no valid answer can be found.
    """
    if text is None:
        return None
    raw = extract_tagged_answer(text)
    if raw is None:
        raw = extract_last_integer(text)
    return normalize_answer(raw)


def has_answer_tag(text: str | None) -> bool:
    """True if the text contains a ``FINAL_ANSWER: <integer>`` line."""
    return text is not None and FORMAT_RE.search(str(text)) is not None


@dataclass
class Vote:
    """Result of majority voting over several sampled solutions."""

    answer: str | None
    counts: Counter = field(default_factory=Counter)
    valid_answers: list[str] = field(default_factory=list)
    n_samples: int = 0

    @property
    def agreement(self) -> float:
        """Share of *valid* votes that went to the winning answer."""
        if not self.valid_answers or self.answer is None:
            return 0.0
        return self.counts[self.answer] / len(self.valid_answers)

    @property
    def format_valid_rate(self) -> float:
        """Share of *all* samples that produced a parseable answer."""
        return len(self.valid_answers) / self.n_samples if self.n_samples else 0.0


def majority_vote(generations: Iterable[str]) -> Vote:
    """Extract an answer from each generation and return the most common one.

    Ties are broken by first occurrence (``Counter.most_common`` semantics).
    """
    generations = list(generations)
    valid = [a for a in (extract_answer(g) for g in generations) if a is not None]
    counts = Counter(valid)
    best = counts.most_common(1)[0][0] if counts else None
    return Vote(answer=best, counts=counts, valid_answers=valid, n_samples=len(generations))
