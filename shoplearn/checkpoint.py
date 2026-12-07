"""Save a Trainer to one JSON file and load it back, so that training can continue later.

The file holds everything the next day depends on: the table, the visit counts, the state of
both random generators, the stock on the shelf, the day inside the 100-day episode, and the
settings. Arrays are stored as base64 of their little-endian float64 bytes, so the table comes
back bit for bit (``-inf`` included). A SHA-256 of the content detects a damaged file.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv
from shoplearn.training import Settings, Trainer

FORMAT = "shoplearn-checkpoint"
VERSION = 1
SHAPE = (11, 11)


class CheckpointError(Exception):
    """A checkpoint that is missing, damaged, of an unknown version, or that does not match."""


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that the assignment asks ``evaluate`` to print."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def _encode(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f8").tobytes()).decode("ascii")


def _decode(text: str) -> np.ndarray:
    raw = base64.b64decode(text.encode("ascii"), validate=True)
    if len(raw) != SHAPE[0] * SHAPE[1] * 8:
        raise ValueError("an array has the wrong size")
    return np.frombuffer(raw, dtype="<f8").reshape(SHAPE).astype(np.float64)


def _digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def to_dict(trainer: Trainer) -> dict[str, Any]:
    s = trainer.settings
    body = {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": "inf" if s.half_life == float("inf") else s.half_life,
                     "epsilon": s.epsilon},
        "days_trained": trainer.days_trained,
        "state": trainer.state,
        "env": trainer.env.get_state(),
        "agent_rng": trainer.agent_rng.bit_generator.state,
        "q": _encode(trainer.q),
        "visits": _encode(trainer.visits),
    }
    return {"format": FORMAT, "version": VERSION, "sha256": _digest(body), "body": body}


def from_dict(data: Any) -> Trainer:
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    if data.get("version") != VERSION:
        raise CheckpointError(f"checkpoint format version {data.get('version')!r} is not supported "
                              f"(this program reads version {VERSION})")
    body = data.get("body")
    if not isinstance(body, dict) or data.get("sha256") != _digest(body):
        raise CheckpointError("the checkpoint is damaged (its content does not match its checksum)")
    try:
        raw = body["settings"]
        half_life = float("inf") if raw["half_life"] == "inf" else float(raw["half_life"])
        settings = Settings(fee=int(raw["fee"]), seed=int(raw["seed"]), alpha=float(raw["alpha"]),
                            half_life=half_life, epsilon=float(raw["epsilon"]))
        env = InventoryEnv(settings.params)
        env.set_state(body["env"])
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = body["agent_rng"]
        state, days = int(body["state"]), int(body["days_trained"])
        if not 0 <= state <= settings.params.capacity or days < 0:
            raise ValueError("stock or days out of range")
        return Trainer(settings, _decode(body["q"]), _decode(body["visits"]), env, agent_rng,
                       state, days)
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError(f"the checkpoint is damaged: {exc}") from exc


def save(trainer: Trainer, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint atomically: a crash never leaves a half-written file at ``path``."""
    path = Path(path)
    text = json.dumps(to_dict(trainer), indent=1)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> Trainer:
    """Read a checkpoint; any problem with the file becomes a CheckpointError with a short reason."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {path} does not exist") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise CheckpointError(f"checkpoint {path} is damaged (not complete JSON)") from None
    return from_dict(data)
