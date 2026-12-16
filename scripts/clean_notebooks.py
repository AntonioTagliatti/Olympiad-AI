"""Strip outputs, execution counts and Colab widget state from notebooks.

Colab stores every progress-bar widget in the notebook metadata; that was
~90% of the bytes of the v1 notebooks. Run before committing::

    python scripts/clean_notebooks.py notebooks/
"""

import json
import sys
from pathlib import Path

KEEP_METADATA = {"kernelspec", "language_info", "accelerator"}

for root in sys.argv[1:] or ["notebooks"]:
    for path in Path(root).rglob("*.ipynb"):
        nb = json.loads(path.read_text())
        before = path.stat().st_size
        nb["metadata"] = {k: v for k, v in nb.get("metadata", {}).items() if k in KEEP_METADATA}
        nb["metadata"].setdefault("colab", {"provenance": []})
        for cell in nb["cells"]:
            cell["metadata"] = {}
            if cell["cell_type"] == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print(f"{path}: {before:,} -> {path.stat().st_size:,} bytes")
