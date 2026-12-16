from pathlib import Path

import pytest

from olympiad_ai.config import RunConfig, deep_merge, expand_env, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RUNS = sorted((CONFIGS / "runs").glob("*.yaml"))


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}, "l": [1]}, {"a": {"b": 3}, "l": [2]}) == {"a": {"b": 3, "c": 2}, "l": [2]}


def test_expand_env(monkeypatch):
    monkeypatch.setenv("FOO", "bar")
    assert expand_env({"x": "${FOO}/y", "z": ["${NOPE_NOT_SET:dflt}"]}) == {"x": "bar/y", "z": ["dflt"]}
    with pytest.raises(KeyError):
        expand_env("${NOPE_NOT_SET}")


@pytest.mark.parametrize("path", RUNS, ids=lambda p: p.stem)
def test_every_run_config_resolves(path, monkeypatch):
    monkeypatch.setenv("OLYMPIAD_ROOT", "/data")
    cfg = RunConfig.from_file(path)
    for key in ("splits", "sft_model", "mined", "grpo_model", "reports"):
        assert cfg.path(key).startswith("/data/")
    assert cfg.base_model in {"Qwen/Qwen3-8B", "deepseek-ai/deepseek-math-7b-instruct"}
    assert cfg.section("grpo")["training"]["group_size"] >= 2
    assert cfg.section("sft")["lora"]["r"] == 16


def test_v1_paths_are_reproduced(monkeypatch):
    monkeypatch.delenv("OLYMPIAD_ROOT", raising=False)
    cfg = RunConfig.from_file(CONFIGS / "runs" / "qwen_exp1.yaml")
    root = "/content/drive/MyDrive/Math Olympiad Competition/Experimentation"
    assert cfg.path("splits") == f"{root}/processed_splits/omr_aimo3/splits/exp1/50000"
    assert cfg.path("sft_model") == f"{root}/models/sft_qwen_exp1"
    assert cfg.path("mined") == f"{root}/rl_train/mined_qwen_exp1_50000"
    assert cfg.path("grpo_model") == f"{root}/models/grpo_qwen_exp1"


def test_overrides_chain():
    large = RunConfig.from_file(CONFIGS / "runs" / "qwen_exp1_large.yaml")
    assert large.section("mine")["max_items"] == 450
    assert large.path("mined").endswith("rl_train/mined_qwen_large")
    nosft = RunConfig.from_file(CONFIGS / "runs" / "deepseekmath_exp1_nosft.yaml")
    assert nosft.resolve_model(nosft.section("grpo")["start_from"]) == "deepseek-ai/deepseek-math-7b-instruct"
    assert nosft.section("sft")["training"]["max_seq_length"] == 1024


def test_data_config_loads():
    data = load_config(CONFIGS / "data.yaml")
    for exp in data["experiments"].values():
        assert abs(sum(exp["splits"].values()) - 1) < 1e-9
