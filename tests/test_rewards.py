from olympiad_ai.training.rewards import reward_answer_in_range, reward_correctness, reward_format


def test_correctness():
    comps = ["FINAL_ANSWER: 12", "FINAL_ANSWER: 13", "no answer"]
    assert reward_correctness(comps, ["12", "12", "12"]) == [1.0, 0.0, -1.0]


def test_correctness_normalizes_gold():
    assert reward_correctness(["FINAL_ANSWER: 7"], ["007"]) == [1.0]


def test_format_and_range():
    comps = ["FINAL_ANSWER: 12", "the answer is 12", "nothing"]
    assert reward_format(comps) == [0.2, -0.2, -0.2]
    assert reward_answer_in_range(comps) == [0.1, 0.1, -0.1]


def test_conversational_completions():
    comps = [[{"role": "assistant", "content": "FINAL_ANSWER: 3"}]]
    assert reward_correctness(comps, ["3"]) == [1.0]


def test_reward_bounds():
    best = sum(
        f(["FINAL_ANSWER: 1"], expected_answer=["1"])[0]
        for f in (reward_correctness, reward_format, reward_answer_in_range)
    )
    worst = sum(
        f(["..."], expected_answer=["1"])[0] for f in (reward_correctness, reward_format, reward_answer_in_range)
    )
    assert round(best, 6) == 1.3 and round(worst, 6) == -1.3
