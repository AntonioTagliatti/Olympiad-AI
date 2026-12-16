# Results

| File | Contents |
|---|---|
| `reported_results.csv` | Every configuration's pass@1 and maj@8 on the 50-problem test set, as reported in the final report (Tables 4–5). The README tables, the figure and `tests/test_reported_results.py` all read this file. |

```bash
python scripts/plot_results.py       # Markdown table with 95% Wilson CIs, plus docs/figures/results.{png,svg}
```

The raw per-run JSON reports (`evaluation_report_*.json`, `mining_report_*.json`) are on the project's Google Drive. To rebuild a summary from them:

```bash
python scripts/collect_results.py "<Drive>/Math Olympiad Competition/Experimentation/runs"   # writes summary.csv and RESULTS.md
```

New v2 evaluations also write `evaluation_problems_<label>.jsonl` (per-problem predictions), which the paired McNemar test needs.
