"""Download the NVIDIA OpenMathReasoning chain-of-thought split and save it to disk.

    python scripts/download_dataset.py "$OLYMPIAD_DATASET"

The ``cot`` split is several million rows (tens of GB); on Colab write it to Drive.
"""

import argparse

from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--split", default="cot")
args = ap.parse_args()

ds = load_dataset("nvidia/OpenMathReasoning", split=args.split)
print(ds)
ds.save_to_disk(args.out_dir)
print("Saved to", args.out_dir)
