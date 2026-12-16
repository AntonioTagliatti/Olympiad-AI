"""SFT tokenization: completion-only labels and the EOS fix (postmortem A6)."""

from olympiad_ai.training.sft import IGNORE_INDEX, tokenize_batch


class CharTokenizer:
    """One token per character; EOS id 0. Enough to test label construction."""

    eos_token_id = 0

    def __call__(self, texts, add_special_tokens=False, truncation=True, max_length=None):
        ids = [[ord(c) for c in t][: max_length if truncation and max_length else None] for t in texts]
        return {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}


BATCH = {"problem": ["1+1?"], "generated_solution": ["two"], "expected_answer": ["2"]}


def test_eos_appended_and_supervised():
    out = tokenize_batch(BATCH, "SYS", CharTokenizer(), max_length=1000)
    ids, labels = out["input_ids"][0], out["labels"][0]
    assert ids[-1] == 0 and labels[-1] == 0
    assert len(out["attention_mask"][0]) == len(ids)
    assert labels[0] == IGNORE_INDEX  # prompt masked


def test_v1_behaviour_without_eos():
    out = tokenize_batch(BATCH, "SYS", CharTokenizer(), max_length=1000, append_eos=False)
    assert out["input_ids"][0][-1] == ord("2")


def test_truncated_example_gets_no_eos():
    out = tokenize_batch(BATCH, "SYS", CharTokenizer(), max_length=10)
    assert len(out["input_ids"][0]) == 10 and 0 not in out["input_ids"][0]
