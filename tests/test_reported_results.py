"""The README tables and figure come from results/reported_results.csv; keep them consistent."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _plot_module():
    spec = importlib.util.spec_from_file_location("plot_results", ROOT / "scripts" / "plot_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_csv_loads_with_intervals():
    rows = _plot_module().load(ROOT / "results" / "reported_results.csv")
    assert len(rows) == 15
    for r in rows:
        for m in ("pass1", "maj8"):
            assert 0 <= r[f"{m}_lo"] <= float(r[m]) <= r[f"{m}_hi"] <= 1
            assert abs(float(r[m]) * 50 - round(float(r[m]) * 50)) < 1e-9  # whole problems out of 50


def test_readme_matches_csv():
    mod = _plot_module()
    readme = (ROOT / "README.md").read_text()
    for r in mod.load(ROOT / "results" / "reported_results.csv"):
        for m in ("pass1", "maj8"):
            assert f"[{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]" in readme
