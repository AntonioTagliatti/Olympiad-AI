"""Prompt templates shared by every stage.

The model sees exactly one prompt layout in training, mining, RL and
evaluation::

    <system prompt>

    Problem:
    <problem>

    Solution:
    <reasoning>
    FINAL_ANSWER: <integer>

``tests/test_prompts.py`` checks that every stage produces the same prefix.
"""

from __future__ import annotations

DEFAULT_SYSTEM_PROMPT = (
    "You are a mathematical problem solver.\n"
    "Solve step-by-step.\n"
    "At the end, output a line exactly of the form:\n"
    "FINAL_ANSWER: <integer>\n"
    "Where <integer> is an integer between 0 and 99999.\n"
)


def problem_block(problem: str) -> str:
    """The problem part of a prompt, without the system prompt.

    Mined RL datasets store prompts in this form; the GRPO stage prepends the
    system prompt with :func:`with_system_prompt`.
    """
    return "Problem:\n" + str(problem).strip() + "\n\nSolution:\n"


def with_system_prompt(system_prompt: str, block: str) -> str:
    """Join a system prompt and a problem block.

    Neither part is stripped: the v1 checkpoints were trained on
    ``system_prompt + "\\n\\n" + block`` where the system prompt came from a
    YAML literal block (trailing newline included), so the exact bytes matter.
    """
    if not system_prompt:
        return str(block)
    return str(system_prompt) + "\n\n" + str(block)


def build_prompt(problem: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Full inference prompt: system prompt, problem, and the ``Solution:`` cue."""
    return with_system_prompt(system_prompt, problem_block(problem))


def build_completion(reasoning: str, answer: object) -> str:
    """SFT target: the reference reasoning followed by the tagged answer."""
    return str(reasoning).strip() + "\nFINAL_ANSWER: " + str(answer).strip()
