"""The trained v1 checkpoints expect an exact prompt layout. These tests pin
the shared templates to the strings the v1 scripts built."""

import yaml

from olympiad_ai.prompts import DEFAULT_SYSTEM_PROMPT, build_completion, build_prompt, problem_block, with_system_prompt

# System prompt as v1 loaded it from a YAML literal block (trailing newline).
V1_SYSTEM = yaml.safe_load(
    """system_prompt: |
  You are a mathematical problem solver.
  Solve step-by-step.
  At the end, output a line exactly of the form:
  FINAL_ANSWER: <integer>
  Where <integer> is an integer between 0 and 99999.
"""
)["system_prompt"]
PROBLEM = "  Find x if 2x + 5 = 17.  "


def v1_sft_text(system_prompt, problem, reasoning, answer):  # aimo3/scripts/sft.py
    return (
        system_prompt
        + "\n\nProblem:\n"
        + problem.strip()
        + "\n\nSolution:\n"
        + reasoning.strip()
        + "\nFINAL_ANSWER: "
        + str(answer).strip()
    )


def v1_eval_prompt(system_prompt, problem):  # aimo3/scripts/evaluate.py
    return system_prompt + "\n\nProblem:\n" + problem.strip() + "\n\nSolution:\n"


def test_default_system_prompt_matches_v1_yaml():
    assert DEFAULT_SYSTEM_PROMPT == V1_SYSTEM


def test_sft_text_matches_v1():
    ours = build_prompt(PROBLEM, V1_SYSTEM) + build_completion(" 2x = 12, x = 6 ", 6)
    assert ours == v1_sft_text(V1_SYSTEM, PROBLEM, " 2x = 12, x = 6 ", 6)


def test_eval_prompt_matches_v1():
    assert build_prompt(PROBLEM, V1_SYSTEM) == v1_eval_prompt(V1_SYSTEM, PROBLEM)


def test_grpo_prompt_equals_eval_prompt():
    # mined datasets store problem_block(); GRPO prepends the system prompt.
    # v1 stripped the mined prompt, dropping the final newline; v2 keeps the
    # GRPO prompt identical to the evaluation prompt.
    assert with_system_prompt(V1_SYSTEM, problem_block(PROBLEM)) == build_prompt(PROBLEM, V1_SYSTEM)


def test_empty_system_prompt():
    assert build_prompt("p", "") == "Problem:\np\n\nSolution:\n"
