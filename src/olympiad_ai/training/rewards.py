"""Verifiable reward functions for GRPO (RLVR).

Each function follows the TRL ``GRPOTrainer`` reward signature: it receives the
batch of completions plus dataset columns as keyword arguments and returns one
float per completion. TRL sums the rewards.

============================  ========  =======================
Reward                        Pass      Fail
============================  ========  =======================
``correctness``               +1.0      0.0 wrong / -1.0 no answer
``format``                    +0.2      -0.2 (no ``FINAL_ANSWER:`` tag)
``answer_in_range``           +0.1      -0.1 (no valid 0-99999 answer)
============================  ========  =======================

Total range: -1.3 (no parseable answer) to +1.3 (correct and well formatted).
"""

from __future__ import annotations

from ..answers import extract_answer, has_answer_tag, normalize_answer

CORRECT, WRONG, INVALID = 1.0, 0.0, -1.0
FORMAT_BONUS = 0.2
RANGE_BONUS = 0.1


def _text(completion) -> str:
    # Conversational datasets give [{"role": ..., "content": ...}] completions.
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[-1].get("content", ""))
    return str(completion)


def reward_correctness(completions, expected_answer, **kwargs) -> list[float]:
    """+1 if the extracted answer equals the gold answer, 0 if wrong, -1 if missing."""
    rewards = []
    for completion, gold in zip(completions, expected_answer):
        pred = extract_answer(_text(completion))
        gold = normalize_answer(gold)
        if pred is None:
            rewards.append(INVALID)
        elif gold is not None and pred == gold:
            rewards.append(CORRECT)
        else:
            rewards.append(WRONG)
    return rewards


def reward_format(completions, **kwargs) -> list[float]:
    """Small bonus for emitting the ``FINAL_ANSWER: <integer>`` line."""
    return [FORMAT_BONUS if has_answer_tag(_text(c)) else -FORMAT_BONUS for c in completions]


def reward_answer_in_range(completions, **kwargs) -> list[float]:
    """Small bonus when a valid competition answer (0-99999) can be extracted."""
    return [RANGE_BONUS if extract_answer(_text(c)) is not None else -RANGE_BONUS for c in completions]


REWARD_FUNCTIONS = (reward_correctness, reward_format, reward_answer_in_range)
