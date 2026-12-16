from pathlib import Path

from olympiad_ai.cli import main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_show(capsys, monkeypatch):
    monkeypatch.setenv("OLYMPIAD_ROOT", "/data")
    assert main(["show", str(CONFIGS / "runs" / "qwen_exp3.yaml")]) == 0
    out = capsys.readouterr().out
    assert "sft_model: /data/models/sft_qwen_exp3" in out
