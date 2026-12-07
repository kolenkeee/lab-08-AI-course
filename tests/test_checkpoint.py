"""The part that remembers: save and load give back a trainer that continues bit for bit."""

import json

import numpy as np
import pytest

from shoplearn.checkpoint import CheckpointError, load, q_sha256, save
from shoplearn.training import Settings, Trainer


@pytest.mark.parametrize("first", [1, 99, 100, 101, 1500])
def test_save_load_resume_equals_training_once(tmp_path, first):
    settings = Settings(fee=200, seed=4)
    once = Trainer.new(settings)
    once.train(first + 700)

    part = Trainer.new(settings)
    part.train(first)
    save(part, tmp_path / "run.ckpt")
    resumed = load(tmp_path / "run.ckpt")
    resumed.train(700)

    assert np.array_equal(once.q, resumed.q)
    assert q_sha256(once.q) == q_sha256(resumed.q)
    assert resumed.days_trained == first + 700


def test_roundtrip_keeps_minus_inf_and_settings(tmp_path):
    t = Trainer.new(Settings(fee=50, seed=2, alpha=0.3, half_life=float("inf"), epsilon=0.1))
    t.train(321)
    save(t, tmp_path / "a.ckpt")
    back = load(tmp_path / "a.ckpt")
    assert back.settings == t.settings
    assert np.array_equal(back.q, t.q) and np.isneginf(back.q).sum() == np.isneginf(t.q).sum()
    assert np.array_equal(back.visits, t.visits)


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        load(tmp_path / "nothing.ckpt")


def test_truncated_file(tmp_path):
    t = Trainer.new(Settings(fee=0, seed=0))
    t.train(10)
    save(t, tmp_path / "a.ckpt")
    text = (tmp_path / "a.ckpt").read_text()
    (tmp_path / "a.ckpt").write_text(text[: len(text) // 2])
    with pytest.raises(CheckpointError, match="damaged"):
        load(tmp_path / "a.ckpt")


def test_edited_content_is_detected(tmp_path):
    t = Trainer.new(Settings(fee=0, seed=0))
    t.train(10)
    save(t, tmp_path / "a.ckpt")
    data = json.loads((tmp_path / "a.ckpt").read_text())
    data["body"]["days_trained"] = 9999
    (tmp_path / "a.ckpt").write_text(json.dumps(data))
    with pytest.raises(CheckpointError, match="damaged"):
        load(tmp_path / "a.ckpt")


def test_unknown_version(tmp_path):
    t = Trainer.new(Settings(fee=0, seed=0))
    save(t, tmp_path / "a.ckpt")
    data = json.loads((tmp_path / "a.ckpt").read_text())
    data["version"] = 99
    (tmp_path / "a.ckpt").write_text(json.dumps(data))
    with pytest.raises(CheckpointError, match="version"):
        load(tmp_path / "a.ckpt")


def test_not_a_checkpoint(tmp_path):
    (tmp_path / "a.ckpt").write_text('{"hello": 1}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        load(tmp_path / "a.ckpt")


def test_q_sha256_is_the_assignment_formula():
    import hashlib
    q = np.arange(121, dtype=float).reshape(11, 11)
    expected = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert q_sha256(q) == expected
