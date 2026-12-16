# Results

Generated, not hand-edited:

```bash
python scripts/collect_results.py "<Drive>/Math Olympiad Competition/Experimentation/runs"
```

writes `summary.csv` (one row per evaluation report) and `RESULTS.md`, a table with 95% Wilson intervals. Copy the raw `evaluation_report_*.json` and `mining_report_*.json` files into `results/raw/` as well, so the numbers can be traced back to their source.
