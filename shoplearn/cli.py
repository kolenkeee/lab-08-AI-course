"""The command line: train, evaluate, compare."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m shoplearn",
                                     description="Train, resume, evaluate and compare shop learners.")
    parser.add_subparsers(dest="command", required=True, metavar="{train,evaluate,compare}")
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return 0
