import pytest

from olympiad_ai.answers import extract_answer, has_answer_tag, majority_vote, normalize_answer


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("42", "42"),
        (" 007 ", "7"),
        ("+5", "5"),
        ("1,024", "1024"),
        (99999, "99999"),
        (0, "0"),
        ("-3", None),
        ("100000", None),
        ("3.5", None),
        ("", None),
        (None, None),
        (True, None),
        ("x=4", None),
    ],
)
def test_normalize_answer(raw, expected):
    assert normalize_answer(raw) == expected


def test_tag_wins_over_later_integers():
    assert extract_answer("so the answer is 12.\nFINAL_ANSWER: 12\n(checked 3 times)") == "12"


def test_last_tag_wins():
    assert extract_answer("FINAL_ANSWER: 1\nwait, recompute\nFINAL_ANSWER: 2") == "2"


def test_fallback_last_integer():
    assert extract_answer("x = 3, y = 4, so x + y = 7") == "7"


def test_out_of_range_tag_falls_back():
    # 6-digit tag does not match the 1-5 digit pattern -> fallback; the
    # standalone 123456 is not a 1-5 digit token either -> uses 2.
    assert extract_answer("2 steps. FINAL_ANSWER: 123456") == "2"


def test_no_answer():
    assert extract_answer("I don't know") is None
    assert extract_answer(None) is None


def test_has_answer_tag():
    assert has_answer_tag("FINAL_ANSWER : 5")
    assert not has_answer_tag("answer: 5")


def test_majority_vote():
    v = majority_vote(["FINAL_ANSWER: 5", "FINAL_ANSWER: 5", "FINAL_ANSWER: 7", "no idea"])
    assert v.answer == "5"
    assert v.agreement == pytest.approx(2 / 3)
    assert v.format_valid_rate == pytest.approx(3 / 4)


def test_majority_vote_empty():
    v = majority_vote(["nothing", "here"])
    assert v.answer is None and v.agreement == 0.0 and v.format_valid_rate == 0.0
