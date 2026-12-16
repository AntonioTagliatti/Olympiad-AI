"""End-to-end CPU smoke test of every stage with a tiny random Llama.

Opt-in (downloads a ~1 MB model and needs the [train] extras)::

    OLYMPIAD_SMOKE=1 pytest tests/test_smoke_pipeline.py
"""

import json
import os
import random
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.skipif(os.environ.get("OLYMPIAD_SMOKE") != "1", reason="set OLYMPIAD_SMOKE=1 to run")

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _write(path: Path, obj) -> Path:
    path.write_text(yaml.safe_dump(obj))
    return path


def test_full_pipeline(tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("trl")
    from olympiad_ai.cli import main

    rng = random.Random(0)
    rows = []
    for i in range(120):
        a, b = rng.randint(1, 50), rng.randint(1, 50)
        for _ in range(2):
            rows.append({"problem_type": "has_answer_extracted", "problem": f"Compute {a} + {b} (#{i}).",
                         "generated_solution": f"Since {a} + {b} = {a + b}, therefore the answer is {a + b}.",
                         "expected_answer": str(a + b)})  # fmt: skip
    datasets.Dataset.from_list(rows).save_to_disk(str(tmp_path / "raw"))

    root = tmp_path / "root"
    data_cfg = _write(tmp_path / "data.yaml", {
        "extends": str(CONFIGS / "data.yaml"),
        "dataset": {"path": str(tmp_path / "raw")},
        "output_root": str(root),
        "models": {"qwen": {"name": TINY}},
        "experiments": {"exp1": {"seed": 42, "N": 200, "quality_rating_min": 1, "quality_rating_max": 10,
                                 "splits": {"train": 0.6, "val": 0.1, "val2": 0.15, "test": 0.15}}},
    })  # fmt: skip
    run_cfg = _write(tmp_path / "run.yaml", {
        "extends": str(CONFIGS / "runs" / "qwen_exp1.yaml"),
        "paths": {"data_config": str(data_cfg), "root": str(root)},
        "sft": {"quantization": {"enabled": False},
                "training": {"max_seq_length": 128, "max_steps": 2, "eval_steps": 1, "save_steps": 1,
                             "bf16": False, "gradient_checkpointing": False}},
        "mine": {"max_items": 4, "generation": {"k_solutions": 2, "max_new_tokens": 8}},
        "grpo": {"training": {"max_steps": 1, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 1,
                              "max_completion_length": 8, "bf16": False, "gradient_checkpointing": False}},
        "evaluate": {"max_items": 2, "majn_max_items": 2, "majn_n_samples": 2,
                     "pass1_max_new_tokens": 8, "majn_max_new_tokens": 8},
        "solve": {"generation": {"n_samples": 2, "max_new_tokens": 8}},
    })  # fmt: skip

    assert main(["prepare", str(data_cfg)]) == 0
    for argv in (["sft"], ["evaluate", "--model", "sft"], ["mine"], ["grpo"], ["evaluate", "--model", "grpo"]):
        assert main([argv[0], str(run_cfg), *argv[1:]]) == 0

    reports = root / "runs" / "qwen_exp1"
    report = json.loads((reports / "evaluation_report_grpo_qwen_exp1.json").read_text())
    assert report["pass1"]["n"] == 2 and "ci95" in report["majn"]
    assert (root / "models" / "grpo_qwen_exp1" / "adapter_config.json").exists()
