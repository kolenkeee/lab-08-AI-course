"""The command line: ``python -m shoplearn {train,evaluate,compare}``.

Every expected problem (a bad argument, a missing or damaged checkpoint, a resume whose
settings do not match) ends with a short message on standard error and a non-zero exit code,
never with a Python traceback, and never writes ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from shoplearn import report
from shoplearn.checkpoint import CheckpointError, load, save
from shoplearn.training import Settings, Trainer


class UsageError(Exception):
    """An argument that is wrong in a way argparse cannot see (it depends on the checkpoint)."""


def _int_at_least(minimum: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {value}")
        return value
    return parse


def _float_in(name: str, low: float, high: float, low_open: bool, allow_inf: bool = False):
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if math.isnan(value) or (math.isinf(value) and not allow_inf):
            raise argparse.ArgumentTypeError(f"{name} must be a finite number, got {text!r}")
        too_low = value <= low if low_open else value < low
        if too_low or value > high:
            left = "(" if low_open else "["
            raise argparse.ArgumentTypeError(f"{name} must be in {left}{low}, {high}], got {value}")
        return value
    return parse


def _half_life(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number (use inf for no decay)") from None
    if math.isnan(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"half-life must be > 0 (inf allowed), got {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn",
                                     description="Train, resume, evaluate and compare shop learners.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="{train,evaluate,compare}")

    train = sub.add_parser("train", help="train Q-learning and save a checkpoint (or resume one)")
    train.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    train.add_argument("--days", type=_int_at_least(1), required=True, help="days to train in this run, >= 1")
    train.add_argument("--seed", type=_int_at_least(0), required=True, help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, help="checkpoint file to write")
    train.add_argument("--resume", help="checkpoint to continue from")
    train.add_argument("--alpha", type=_float_in("alpha", 0.0, 1.0, low_open=True),
                       help="first step size, in (0, 1]; default 0.5")
    train.add_argument("--half-life", type=_half_life,
                       help="step-size half-life in visits, > 0 or inf; default 50")
    train.add_argument("--epsilon", type=_float_in("epsilon", 0.0, 1.0, low_open=False),
                       help="exploration, in [0, 1]; default 0.2")
    train.set_defaults(handler=cmd_train)

    evaluate = sub.add_parser("evaluate", help="print one JSON object: how good the saved policy is")
    evaluate.add_argument("file", metavar="FILE", help="checkpoint written by train")
    evaluate.set_defaults(handler=cmd_evaluate)

    compare = sub.add_parser("compare", help="run the three routes of Lab 07 and print one JSON object")
    compare.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    compare.add_argument("--days", type=_int_at_least(1), required=True, help="days for Q-learning, >= 1")
    compare.add_argument("--n-seeds", type=_int_at_least(2), required=True, help="seeds 0..K-1, K >= 2")
    compare.set_defaults(handler=cmd_compare)
    return parser


def cmd_train(args: argparse.Namespace) -> int:
    if args.resume is None:
        defaults = Settings(fee=args.fee, seed=args.seed)
        settings = Settings(
            fee=args.fee, seed=args.seed,
            alpha=defaults.alpha if args.alpha is None else args.alpha,
            half_life=defaults.half_life if args.half_life is None else args.half_life,
            epsilon=defaults.epsilon if args.epsilon is None else args.epsilon)
        trainer = Trainer.new(settings)
    else:
        trainer = load(args.resume)
        saved = trainer.settings
        given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
                 "half-life": args.half_life, "epsilon": args.epsilon}
        stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
                  "half-life": saved.half_life, "epsilon": saved.epsilon}
        wrong = [f"--{k} {given[k]} (checkpoint has {stored[k]})"
                 for k in given if given[k] is not None and given[k] != stored[k]]
        if wrong:
            raise UsageError("the resume does not match the checkpoint: " + "; ".join(wrong))
    started = time.perf_counter()
    trainer.train(args.days)
    seconds = time.perf_counter() - started
    save(trainer, args.out)
    print(f"trained {args.days} days in {seconds:.2f} s (total {trainer.days_trained}), "
          f"saved {args.out} ({Path(args.out).stat().st_size} bytes)", file=sys.stderr)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    print(json.dumps(report.evaluate(load(args.file))))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    print(json.dumps(report.compare(args.fee, args.days, args.n_seeds)))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)  # argparse itself exits with code 2 on a bad argument
    try:
        return args.handler(args)
    except (CheckpointError, UsageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc.strerror or exc}: {exc.filename or ''}".rstrip(": "), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted, nothing was written", file=sys.stderr)
        return 130
