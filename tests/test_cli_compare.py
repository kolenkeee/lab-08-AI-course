"""compare prints one JSON object with one entry per route, named as in Comparison.rows()."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True)


def test_compare_prints_the_three_routes():
    r = run("compare", "--fee", 200, "--days", 2000, "--n-seeds", 2)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert (out["fee"], out["days"], out["n_seeds"]) == (200, 2000, 2)
    names = [row["route"] for row in out["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for row in out["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= row.keys()
    assert out["routes"][1]["regret_mean"] == 0.0
    assert out["routes"][2]["runs"] == 2


@pytest.mark.parametrize("args,words", [
    (("--fee", 0, "--days", 100, "--n-seeds", 1), "--n-seeds"),
    (("--fee", -5, "--days", 100, "--n-seeds", 2), "--fee"),
    (("--fee", 0, "--days", 0, "--n-seeds", 2), "--days"),
    (("--fee", 0, "--days", 100), "--n-seeds"),
])
def test_compare_bad_arguments(args, words):
    r = run("compare", *args)
    assert r.returncode != 0 and words in r.stderr and "Traceback" not in r.stderr
