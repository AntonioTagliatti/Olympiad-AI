"""Command-line entry point: ``olympiad-ai <stage> <config> [options]``.

Examples::

    olympiad-ai prepare  configs/data.yaml --experiments exp1 exp3
    olympiad-ai sft      configs/runs/qwen_exp1.yaml
    olympiad-ai evaluate configs/runs/qwen_exp1.yaml --model sft
    olympiad-ai mine     configs/runs/qwen_exp1.yaml
    olympiad-ai grpo     configs/runs/qwen_exp1.yaml
    olympiad-ai evaluate configs/runs/qwen_exp1.yaml --model grpo
    olympiad-ai solve    configs/runs/qwen_exp1.yaml --model grpo
    olympiad-ai show     configs/runs/qwen_exp1.yaml   # print resolved config + paths
"""

from __future__ import annotations

import argparse
import logging
import sys

import yaml

from .config import RunConfig, load_config

PATH_KEYS = ("splits", "sft_model", "mined", "grpo_model", "reports")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="olympiad-ai", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="stage", required=True)

    s = sub.add_parser("prepare", help="build train/val/val2/test splits")
    s.add_argument("config", help="configs/data.yaml")
    s.add_argument("--experiments", nargs="*", help="default: all experiments in the config")
    s.add_argument("--root", help="storage root (default: output_root in the config)")

    for name, helptext in [("sft", "supervised fine-tuning (QLoRA)"), ("mine", "mine hard problems for RL"),
                           ("grpo", "GRPO training"), ("show", "print the resolved config and paths")]:  # fmt: skip
        sub.add_parser(name, help=helptext).add_argument("config")

    s = sub.add_parser("evaluate", help="pass@1 / maj@N evaluation")
    s.add_argument("config")
    s.add_argument("--model", default="sft", help="base | sft | grpo | <checkpoint path>")
    s.add_argument("--label", help="report name suffix")

    s = sub.add_parser("solve", help="write competition-style predictions")
    s.add_argument("config")
    s.add_argument("--model", default="grpo")
    s.add_argument("--dataset")
    s.add_argument("--output")

    s = sub.add_parser("tune", help="Optuna search over SFT hyperparameters")
    s.add_argument("config")
    s.add_argument("--trials", type=int, default=5)
    s.add_argument("--metric", choices=["pass1", "majn"], default="pass1")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")  # fmt: skip

    if args.stage == "prepare":
        from .data.prepare import prepare

        data_cfg = load_config(args.config)
        prepare(data_cfg, root=args.root or data_cfg["output_root"], experiments=args.experiments)
        return 0

    cfg = RunConfig.from_file(args.config)
    if args.stage == "show":
        yaml.safe_dump(cfg.raw, sys.stdout, sort_keys=False)
        print("\n# resolved paths")
        for key in PATH_KEYS:
            try:
                print(f"{key}: {cfg.path(key)}")
            except KeyError:
                pass
        return 0
    if args.stage == "sft":
        from .training.sft import train_sft

        train_sft(cfg)
    elif args.stage == "mine":
        from .evaluation.mine import mine_failures

        mine_failures(cfg)
    elif args.stage == "grpo":
        from .training.grpo import train_grpo

        train_grpo(cfg)
    elif args.stage == "evaluate":
        from .evaluation.evaluate import run_evaluation

        run_evaluation(cfg, which=args.model, label=args.label)
    elif args.stage == "solve":
        from .solve import solve

        solve(cfg, which=args.model, dataset_path=args.dataset, output=args.output)
    elif args.stage == "tune":
        from .training.tune import tune_sft

        tune_sft(cfg, n_trials=args.trials, metric=args.metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
