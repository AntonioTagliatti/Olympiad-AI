"""Plot the reported results with 95% Wilson intervals.

    python scripts/plot_results.py [--csv results/reported_results.csv] [--out docs/figures]

Writes results.png and results.svg, and prints a Markdown table with
intervals (pass@1 and maj@8). Needs matplotlib (`pip install -e ".[plots]"`).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from olympiad_ai.evaluation.metrics import wilson_interval

MODEL_NAMES = {"qwen": "Qwen3-8B", "deepseekmath": "DeepSeek-Math-7B-Instruct"}


def label(row: dict) -> str:
    if row["stage"] == "base":
        return "Base (zero-shot)"
    parts = [f"SFT {row['sft']}"]
    if row["sft"] == "V2":
        parts[0] += f" [{row['quality_band']}]"
    if row["stage"] == "sft+grpo":
        parts.append(f"GRPO ({row['mined_problems']} mined)")
    return " → ".join(parts)


def load(path: Path) -> list[dict]:
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        n = int(r["n_eval"])
        for m in ("pass1", "maj8"):
            k = round(float(r[m]) * n)
            r[f"{m}_lo"], r[f"{m}_hi"] = wilson_interval(k, n)
        r["label"] = label(r)
    return rows


def markdown(rows: list[dict]) -> str:
    out = []
    for model in MODEL_NAMES:
        out += [
            f"**{MODEL_NAMES[model]}**",
            "",
            "| Configuration | pass@1 [95% CI] | maj@8 [95% CI] |",
            "|---|---|---|",
        ]
        for r in (r for r in rows if r["model"] == model):
            cells = [f"{float(r[m]):.2f} [{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]" for m in ("pass1", "maj8")]
            out.append(f"| {r['label']} | {cells[0]} | {cells[1]} |")
        out.append("")
    return "\n".join(out)


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    colors = {"base": "#6b7280", "sft": "#d97706", "sft+grpo": "#2563eb"}
    for ax, model in zip(axes, MODEL_NAMES):
        sub = [r for r in rows if r["model"] == model][::-1]
        for i, r in enumerate(sub):
            for m, dy, marker in (("pass1", 0.13, "o"), ("maj8", -0.13, "s")):
                v = float(r[m])
                ax.errorbar(
                    v,
                    i + dy,
                    xerr=[[v - r[m + "_lo"]], [r[m + "_hi"] - v]],
                    fmt=marker,
                    color=colors[r["stage"]],
                    ecolor=colors[r["stage"]],
                    alpha=1.0 if m == "pass1" else 0.55,
                    capsize=2.5,
                    markersize=5,
                    linewidth=1.2,
                )
        base = next(float(r["pass1"]) for r in sub if r["stage"] == "base")
        ax.axvline(base, color="#6b7280", linestyle=":", linewidth=1)
        ax.set_yticks(range(len(sub)), [r["label"] for r in sub], fontsize=8.5)
        ax.set_title(MODEL_NAMES[model], fontsize=11)
        ax.set_xlim(0, 0.6)
        ax.grid(axis="x", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("accuracy on 50 test problems (95% Wilson CI)")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color="black", label="pass@1 (greedy)"),
        plt.Line2D([], [], marker="s", linestyle="", color="black", alpha=0.55, label="maj@8"),
        *[
            plt.Line2D([], [], marker="o", linestyle="", color=c, label=s)
            for s, c in (("base", colors["base"]), ("SFT", colors["sft"]), ("SFT → GRPO", colors["sft+grpo"]))
        ],
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"results.{ext}", dpi=200, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=Path("results/reported_results.csv"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    rows = load(args.csv)
    print(markdown(rows))
    if not args.no_plot:
        plot(rows, args.out)


if __name__ == "__main__":
    main()
