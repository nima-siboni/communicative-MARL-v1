"""CLI: ``commarl train`` and ``commarl simulate``."""

from __future__ import annotations

import argparse
import sys

from commarl.config import TrainConfig
from commarl.simulate import PolicyMode, simulate
from commarl.train import train


def _add_train_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("train", help="Train both agents from scratch.")
    p.add_argument("--rounds", type=int, default=None, help="Override total_target_updates.")
    p.add_argument("--warmup", type=int, default=None, help="Override warmup_episodes.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--quiet", action="store_true")


def _add_simulate_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("simulate", help="Run a single episode (optionally rendered).")
    p.add_argument(
        "--mode",
        choices=[m.value for m in PolicyMode],
        default=PolicyMode.TRAINED.value,
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint tag (e.g. round number). Required for --mode trained.",
    )
    p.add_argument("--render", action="store_true")
    p.add_argument("--save-dir", type=str, default=None)


def _apply_overrides(cfg: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    from dataclasses import replace

    changes: dict[str, object] = {}
    if getattr(args, "rounds", None) is not None:
        changes["total_target_updates"] = args.rounds
    if getattr(args, "warmup", None) is not None:
        changes["warmup_episodes"] = args.warmup
    if getattr(args, "seed", None) is not None:
        changes["seed"] = args.seed
    return replace(cfg, **changes) if changes else cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="commarl")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_train_parser(sub)
    _add_simulate_parser(sub)
    args = parser.parse_args(argv)

    cfg = _apply_overrides(TrainConfig(), args)

    if args.command == "train":
        train(cfg, verbose=not args.quiet)
        return 0

    if args.command == "simulate":
        mode = PolicyMode(args.mode)
        checkpoint_tag: int | str | None = None
        if mode is PolicyMode.TRAINED:
            if args.checkpoint is None:
                parser.error("--checkpoint is required when --mode trained")
            try:
                checkpoint_tag = int(args.checkpoint)
            except ValueError:
                checkpoint_tag = args.checkpoint
        returns, steps = simulate(
            cfg,
            mode=mode,
            checkpoint_tag=checkpoint_tag,
            render=args.render,
            save_dir=args.save_dir,
        )
        print(f"steps={steps} returns={returns} total={sum(returns.values()):+.2f}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
