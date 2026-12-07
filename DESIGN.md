# Design notes

All numbers below were printed by this program on my laptop (Windows, Python 3.12).

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee, seed, α, half-life, ε | saved (`body.settings`) | they define the run; a resume must use the same ones and is refused if the command line says otherwise |
| Table `Q` (11 × 11, `-inf` where an order does not fit) | saved, as base64 of its little-endian float64 bytes | it is what was learned; text decimals could change the last bit, raw bytes cannot |
| Visit counts per (stock, order) | saved, same encoding | they set the step size `alpha / (1 + n / half_life)` of the next update |
| Demand generator (the shop's RNG) | saved (`env.get_state()`: its PCG64 state) | the next day's demand must be the one an uninterrupted run would draw |
| Day inside the 100-day episode | saved (`env.get_state()["day"]`) | it decides when the episode is cut and the shelf goes back to 5 units |
| Stock on the shelf this morning | saved (`state`) | the next choice and update start from it |
| Agent's exploration generator | saved (its PCG64 state) | the next ε-greedy draws must be the ones an uninterrupted run would make |
| Days trained over all sessions | saved | `evaluate` reports it |
| Format name, version, SHA-256 of the content | saved | to refuse other files, other versions and damaged files |
| Legal-order mask, shop parameters | recomputed from the fee | they follow from the fee and never change |
| Greedy policy, its score, the optimum, regret, `q_sha256` | recomputed by `evaluate` | they follow from `Q` and the fee; storing them would only add a way to disagree |

**Why not save only the fee, the seed and the number of days and replay them?** The program is deterministic,
so replaying would rebuild the same table. But the cost of a resume would then grow with everything learned
before: in my run, `train --days 100000` printed `trained 100000 days in 2.02 s`, and a resume for one more day
from that checkpoint printed `trained 1 days in 0.00 s`; with replay, every later session would first spend the
whole history again (and a real shop learner may run for millions of days). Replay would also break the moment
anything in the loop changes between sessions: a new version of the learner functions, of numpy's random
generators or of the shop would silently give a different "remembered" table. And the assignment asks that a
resume does not replay. The checkpoint is small: `saved ... (3422 bytes)` after 100,000 days, and it does not
grow with the days.

## 2. Tools and storage

- **Checkpoint format: JSON** with the arrays as base64 bytes and a SHA-256 of the content. Considered:
  numpy's `.npz`. JSON won because the generator states (`bit_generator.state`) and `env.get_state()` are
  already plain dicts that JSON writes as they are, the file stays readable for a person (settings, days,
  version can be checked in an editor), and the version field and checksum are easy to check before anything is
  used. Base64 of the raw bytes keeps `Q` bit for bit and handles `-inf`, which standard JSON cannot write. The
  file is written to a temporary file in the same folder and then moved over `--out` (`os.replace`), so a crash
  or an error never leaves a half-written checkpoint.
- **Command line library: `argparse`** (standard library). Considered: `click` / `typer`. `argparse` needs no
  extra dependency, gives sub-commands, `--help` and clean usage errors (exit code 2, no traceback), and its
  `type=` functions let each argument be checked against its allowed range with a message that names it.
- **Test tool: `pytest`.** Considered: `unittest`. `pytest` gives `tmp_path` for checkpoint files and
  `parametrize` for running the same resume test with many cut points (1, 99, 100, 101, …) and every bad
  argument. The command line is tested as real processes (`subprocess`), the way the checker will run it.
- **Dependency pinning: `requirements.txt` with exact `==` versions** (numpy 2.3.3, pytest 9.2.0, ruff 0.17.6
  and pytest's dependencies). Considered: `uv` with `uv.lock`. `pip` and `venv` come with Python, so a stranger needs nothing
  new; the pins were taken from `pip freeze` in a fresh environment, and CI installs exactly them.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`): on every push and pull request it sets up Python 3.12,
  installs `requirements.txt` and runs `ruff check .` (lint, pinned ruff 0.17.6), `python -m pytest -v` and
  `python -m shoplearn --help`. Considered: no CI
  and running the tests by hand; that would not show anyone that the pushed code works.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing or out-of-range argument (`--fee -1`, `--days 0`, `--alpha 0`, `--epsilon 2`, `--half-life 0`, `--n-seeds 1`, no `--seed`, `--fee abc`) | argparse prints usage and one line naming the argument; exit code 2; `--out` not written | `tests/test_cli_train.py::test_bad_arguments`, `tests/test_cli_compare.py::test_compare_bad_arguments` |
| Checkpoint missing | `error: checkpoint … does not exist`; exit 1 | `test_resume_from_missing_file`, `test_evaluate_missing_and_damaged_files`, `test_checkpoint.py::test_missing_file` |
| Checkpoint truncated or not JSON | `error: … is damaged (not complete JSON)`; exit 1 | `test_resume_from_truncated_file`, `test_checkpoint.py::test_truncated_file` |
| Checkpoint edited (content does not match its checksum) | `error: the checkpoint is damaged …`; exit 1 | `test_checkpoint.py::test_edited_content_is_detected` |
| Checkpoint of another format version | `error: checkpoint format version 2 is not supported …`; exit 1 | `test_resume_from_unknown_version`, `test_checkpoint.py::test_unknown_version` |
| Not a checkpoint at all, or a folder given as checkpoint | `error: not a shoplearn checkpoint` / `cannot read checkpoint …`; exit 1 | `test_checkpoint.py::test_not_a_checkpoint`, `test_resume_from_a_directory_instead_of_a_file` |
| Resume whose fee, seed, α, half-life or ε differs from the file | `error: the resume does not match the checkpoint: --fee 100 (checkpoint has 0)`; exit 1 | `test_resume_with_mismatching_settings`, `test_resume_needs_fee_and_seed` |
| `--out` in a folder that does not exist | `error: No such file or directory …`; exit 1, nothing written | `test_out_in_a_missing_directory` |
| Failed resume with `--out` equal to `--resume` | the old checkpoint is left byte for byte unchanged | `test_failed_resume_leaves_the_old_checkpoint_untouched` |
| No command or an unknown command | usage and an error line; exit 2 | `test_no_command_and_unknown_command` |

**A failure the program does not handle:** a checkpoint that someone edited *and* for which they recomputed
the SHA-256 (or one written by a buggy future version that still says version 1). The checksum only proves the
file is the one the program wrote, not that it was written by an honest, correct program. Handling it would take
a real signature (an HMAC with a secret key kept outside the file) and stronger checks of the content itself:
for example that `-inf` is exactly where orders do not fit and that visit counts are whole numbers that add up
to `days_trained`. Two other gaps: a full disk while writing (the temporary file then fails and `--out` stays as
it was, but the message is the operating system's) and two processes resuming the same file at once (the last
one to finish wins; a lock file would be needed).

## 4. AI-use declaration

This repository was built by me, Abzal Kaden, **together with Claude** (Anthropic), an AI coding agent in the
Claude desktop app, as the course's AI policy allows.

- **What I did:** I chose to do the lab with the agent, gave it the assignment, approved creating this public
  repository from the template under my GitHub account, made the decisions it asked me about, and I am
  responsible for what is submitted and for explaining every line of it.
- **What Claude produced:** all of the code in `shoplearn/` (`cli.py`, `learners.py` — the same three
  functions it wrote with me in Lab 07 —, `training.py`, `checkpoint.py`, `report.py`, `__main__.py`,
  `__init__.py`), all tests in `tests/`, the CI workflow, `requirements.txt`, `pyproject.toml`, `.gitattributes`,
  this `README.md` and this `DESIGN.md`. It also ran the tests and the example commands whose output is quoted
  here, made the commits one step at a time, and opened and merged pull request #1 (checkpoint and resume).
- **Not produced by us:** `lab08_core.py` (supplied by the instructor, unchanged) and the template's
  `.gitignore` (two lines added for checkpoints).
