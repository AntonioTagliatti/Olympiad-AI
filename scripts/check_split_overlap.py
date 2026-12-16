"""Check whether an evaluation split shares problems with a training split.

CPU-only, a few minutes on Colab's free tier. Why this exists: the v1
evaluation configs read the test split from ``splits/100000`` (an earlier
prepared dataset), while the exp1/exp3 SFT models trained on
``splits/exp1/50000`` / ``splits/exp3/50000``. Those were sampled separately,
so the old test set may contain problems the models saw during SFT. ::

    python scripts/check_split_overlap.py \
        --eval  "$ROOT/processed_splits/omr_aimo3/splits/100000" --eval-split test \
        --train "$ROOT/processed_splits/omr_aimo3/splits/exp1/50000" --train-split train

Prints the overlap and optionally writes the clean (non-overlapping) eval rows
to ``--write-clean`` so evaluations can be re-scored on them.
"""

from __future__ import annotations

import argparse
import json


def problems(path: str, split: str):
    from datasets import load_from_disk

    ds = load_from_disk(path)
    ds = ds[split] if hasattr(ds, "keys") else ds
    return ds, [str(p).strip() for p in ds["problem"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--train", required=True, nargs="+", help="one or more training split folders")
    ap.add_argument("--train-split", default="train")
    ap.add_argument(
        "--first-n", type=int, default=50, help="also report overlap for the first N eval rows (v1 used 50)"
    )
    ap.add_argument("--write-clean", help="save eval rows that do not appear in any training split")
    args = ap.parse_args()

    eval_ds, eval_problems = problems(args.eval, args.eval_split)
    train = set()
    for path in args.train:
        train.update(problems(path, args.train_split)[1])

    leaked = [i for i, p in enumerate(eval_problems) if p in train]
    head = [i for i in leaked if i < args.first_n]
    report = {
        "eval": f"{args.eval}[{args.eval_split}]",
        "train": [f"{t}[{args.train_split}]" for t in args.train],
        "eval_rows": len(eval_problems),
        "overlapping_rows": len(leaked),
        "overlap_rate": len(leaked) / len(eval_problems) if eval_problems else 0.0,
        f"overlap_in_first_{args.first_n}": len(head),
        f"overlapping_indices_in_first_{args.first_n}": head,
    }
    print(json.dumps(report, indent=2))

    if args.write_clean:
        keep = sorted(set(range(len(eval_problems))) - set(leaked))
        eval_ds.select(keep).save_to_disk(args.write_clean)
        print(f"Saved {len(keep)} clean rows to {args.write_clean}")


if __name__ == "__main__":
    main()
