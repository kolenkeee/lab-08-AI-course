"""The train command, run as a real process: resume equals one run, errors are short and safe."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn.checkpoint import load, q_sha256

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True)


def train(tmp, name, *extra):
    return run("train", *extra, "--out", tmp / name)


def test_train_then_resume_equals_one_run(tmp_path):
    assert train(tmp_path, "one.ckpt", "--fee", 200, "--days", 1500, "--seed", 3).returncode == 0
    assert train(tmp_path, "a.ckpt", "--fee", 200, "--days", 437, "--seed", 3).returncode == 0
    r = run("train", "--fee", 200, "--days", 1063, "--seed", 3,
            "--resume", tmp_path / "a.ckpt", "--out", tmp_path / "a.ckpt")
    assert r.returncode == 0, r.stderr
    one, two = load(tmp_path / "one.ckpt"), load(tmp_path / "a.ckpt")
    assert q_sha256(one.q) == q_sha256(two.q)
    assert two.days_trained == 1500


def test_three_sessions_with_custom_settings(tmp_path):
    s = ("--fee", 50, "--seed", 9, "--alpha", 0.3, "--half-life", "inf", "--epsilon", 0.1)
    assert train(tmp_path, "one.ckpt", "--days", 900, *s).returncode == 0
    assert train(tmp_path, "p.ckpt", "--days", 100, *s).returncode == 0
    for days in (300, 500):
        r = run("train", "--fee", 50, "--seed", 9, "--days", days,
                "--resume", tmp_path / "p.ckpt", "--out", tmp_path / "p.ckpt")
        assert r.returncode == 0, r.stderr
    assert np.array_equal(load(tmp_path / "one.ckpt").q, load(tmp_path / "p.ckpt").q)


def test_same_command_same_table(tmp_path):
    for name in ("x.ckpt", "y.ckpt"):
        assert train(tmp_path, name, "--fee", 100, "--days", 800, "--seed", 1).returncode == 0
    assert np.array_equal(load(tmp_path / "x.ckpt").q, load(tmp_path / "y.ckpt").q)


def assert_clean_failure(result, out: Path, words: str):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert words in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("args,words", [
    (("--fee", -1, "--days", 10, "--seed", 0), "--fee"),
    (("--fee", 0, "--days", 0, "--seed", 0), "--days"),
    (("--fee", 0, "--days", 10, "--seed", -3), "--seed"),
    (("--fee", 0, "--days", 10), "--seed"),
    (("--fee", "abc", "--days", 10, "--seed", 0), "--fee"),
    (("--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0), "alpha"),
    (("--fee", 0, "--days", 10, "--seed", 0, "--alpha", 1.5), "alpha"),
    (("--fee", 0, "--days", 10, "--seed", 0, "--epsilon", 2), "epsilon"),
    (("--fee", 0, "--days", 10, "--seed", 0, "--half-life", 0), "half-life"),
])
def test_bad_arguments(tmp_path, args, words):
    assert_clean_failure(train(tmp_path, "out.ckpt", *args), tmp_path / "out.ckpt", words)


def test_resume_from_missing_file(tmp_path):
    r = run("train", "--fee", 0, "--days", 5, "--seed", 0,
            "--resume", tmp_path / "none.ckpt", "--out", tmp_path / "out.ckpt")
    assert_clean_failure(r, tmp_path / "out.ckpt", "does not exist")


def test_resume_from_truncated_file(tmp_path):
    train(tmp_path, "a.ckpt", "--fee", 0, "--days", 50, "--seed", 0)
    text = (tmp_path / "a.ckpt").read_text()
    (tmp_path / "a.ckpt").write_text(text[:100])
    r = run("train", "--fee", 0, "--days", 5, "--seed", 0,
            "--resume", tmp_path / "a.ckpt", "--out", tmp_path / "out.ckpt")
    assert_clean_failure(r, tmp_path / "out.ckpt", "damaged")


def test_resume_from_unknown_version(tmp_path):
    train(tmp_path, "a.ckpt", "--fee", 0, "--days", 50, "--seed", 0)
    data = json.loads((tmp_path / "a.ckpt").read_text())
    data["version"] = 2
    (tmp_path / "a.ckpt").write_text(json.dumps(data))
    r = run("train", "--fee", 0, "--days", 5, "--seed", 0,
            "--resume", tmp_path / "a.ckpt", "--out", tmp_path / "out.ckpt")
    assert_clean_failure(r, tmp_path / "out.ckpt", "version")


@pytest.mark.parametrize("mismatch,words", [
    (("--fee", 100, "--seed", 0), "--fee"),
    (("--fee", 0, "--seed", 1), "--seed"),
    (("--fee", 0, "--seed", 0, "--alpha", 0.4), "--alpha"),
    (("--fee", 0, "--seed", 0, "--epsilon", 0.3), "--epsilon"),
    (("--fee", 0, "--seed", 0, "--half-life", 20), "--half-life"),
])
def test_resume_with_mismatching_settings(tmp_path, mismatch, words):
    train(tmp_path, "a.ckpt", "--fee", 0, "--days", 50, "--seed", 0)
    r = run("train", *mismatch, "--days", 5, "--resume", tmp_path / "a.ckpt", "--out", tmp_path / "out.ckpt")
    assert_clean_failure(r, tmp_path / "out.ckpt", words)


def test_resume_needs_fee_and_seed(tmp_path):
    train(tmp_path, "a.ckpt", "--fee", 0, "--days", 50, "--seed", 0)
    r = run("train", "--days", 5, "--resume", tmp_path / "a.ckpt", "--out", tmp_path / "out.ckpt")
    assert_clean_failure(r, tmp_path / "out.ckpt", "--fee")


def test_failed_resume_leaves_the_old_checkpoint_untouched(tmp_path):
    train(tmp_path, "a.ckpt", "--fee", 0, "--days", 50, "--seed", 0)
    before = (tmp_path / "a.ckpt").read_bytes()
    r = run("train", "--fee", 9, "--seed", 0, "--days", 5,
            "--resume", tmp_path / "a.ckpt", "--out", tmp_path / "a.ckpt")
    assert r.returncode != 0
    assert (tmp_path / "a.ckpt").read_bytes() == before


def test_out_in_a_missing_directory(tmp_path):
    out = tmp_path / "no-such-dir" / "a.ckpt"
    r = run("train", "--fee", 0, "--days", 5, "--seed", 0, "--out", out)
    assert r.returncode != 0 and "Traceback" not in r.stderr and not out.exists()


def test_resume_from_a_directory_instead_of_a_file(tmp_path):
    r = run("train", "--fee", 0, "--days", 5, "--seed", 0,
            "--resume", tmp_path, "--out", tmp_path / "out.ckpt")
    assert_clean_failure(r, tmp_path / "out.ckpt", "checkpoint")


def test_no_command_and_unknown_command():
    for args in ((), ("fly",)):
        r = run(*args)
        assert r.returncode != 0 and "Traceback" not in r.stderr and "usage" in r.stderr
