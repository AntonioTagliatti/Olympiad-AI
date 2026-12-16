from olympiad_ai.answers import majority_vote
from olympiad_ai.evaluation.mine import mining_reasons

ALL = {"low_agreement_threshold": 0.5, "low_format_validity_threshold": 0.5}


def test_confident_and_right_is_not_mined():
    vote = majority_vote(["FINAL_ANSWER: 4"] * 8)
    assert mining_reasons(vote, "4", ALL) == []


def test_confident_but_wrong():
    vote = majority_vote(["FINAL_ANSWER: 5"] * 8)
    assert mining_reasons(vote, "4", ALL) == ["majority_wrong"]


def test_right_but_split_vote():
    vote = majority_vote(
        ["FINAL_ANSWER: 4"] * 3
        + ["FINAL_ANSWER: 1", "FINAL_ANSWER: 2", "FINAL_ANSWER: 3", "FINAL_ANSWER: 5", "FINAL_ANSWER: 6"]
    )
    assert mining_reasons(vote, "4", ALL) == ["low_agreement"]


def test_no_answers_at_all():
    vote = majority_vote(["hmm"] * 8)
    assert mining_reasons(vote, "4", ALL) == [
        "majority_wrong",
        "low_agreement",
        "low_format_validity",
        "no_valid_extraction",
    ]


def test_criteria_can_be_disabled():
    vote = majority_vote(["FINAL_ANSWER: 5"] * 8)
    assert mining_reasons(vote, "4", {"mine_if_majority_wrong": False}) == []
