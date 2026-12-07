"""evaluate prints exactly one JSON object with the keys of the contract, and fails cleanly."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from lab08_core import ShopParams, run_value_iteration
from shoplearn import GAMMA
from shoplearn.checkpoint import load
from shoplearn.learners import bellman_backup

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True)


def test_evaluate_prints_one_json_object_with_the_contract_keys(tmp_path):
    ckpt = tmp_path / "a.ckpt"
    assert run("train", "--fee", 200, "--days", 3000, "--seed", 0, "--out", ckpt).returncode == 0
    r = run("evaluate", ckpt)
    assert r.returncode == 0, r.stderr
    report = json.loads(r.stdout)  # fails if stdout is not exactly one JSON value
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in report
    assert report["days_trained"] == 3000 and report["fee"] == 200 and report["seed"] == 0
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert abs(report["regret"] - (report["optimum"] - report["score"])) < 1e-9
    optimum = run_value_iteration(ShopParams(order_fixed_cost=200), GAMMA, bellman_backup).score
    assert report["optimum"] == optimum
    q = load(ckpt).q
    assert report["q_sha256"] == hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def test_evaluate_after_resume_reports_total_days(tmp_path):
    ckpt = tmp_path / "a.ckpt"
    run("train", "--fee", 0, "--days", 200, "--seed", 1, "--out", ckpt)
    run("train", "--fee", 0, "--days", 300, "--seed", 1, "--resume", ckpt, "--out", ckpt)
    assert json.loads(run("evaluate", ckpt).stdout)["days_trained"] == 500


def test_evaluate_missing_and_damaged_files(tmp_path):
    r = run("evaluate", tmp_path / "none.ckpt")
    assert r.returncode != 0 and "Traceback" not in r.stderr and r.stdout == ""
    (tmp_path / "bad.ckpt").write_text("{ not json")
    r = run("evaluate", tmp_path / "bad.ckpt")
    assert r.returncode != 0 and "damaged" in r.stderr and "Traceback" not in r.stderr
