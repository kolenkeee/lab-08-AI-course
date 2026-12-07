# shoplearn — a shop learner that remembers

[![tests](https://github.com/kolenkeee/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/kolenkeee/lab-08-AI-course/actions/workflows/tests.yml)

`shoplearn` is the Q-learning shop manager of Lab 07 as a command-line program. It learns an ordering
policy for the (synthetic) shop of `lab08_core.py`, **saves what it learned in a checkpoint**, and
**continues in a later session exactly where it stopped**: training 20,000 days and then 10,000 more gives the
same table, bit for bit, as training 30,000 days at once, and the earlier days are not replayed.

Lab 08 of the AI course at Narxoz University. The design choices are in [DESIGN.md](DESIGN.md).

## Install (Python 3.12)

From a fresh clone, in the repository root:

```bash
git clone https://github.com/kolenkeee/lab-08-AI-course
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins every package with `==` (numpy 2.3.3, pytest 9.2.0, ruff 0.17.6 and
pytest's own dependencies). The program itself needs only numpy; there is no API key, no GPU and no network access.

## Run the tests

```bash
python -m pytest
```

and the style check:

```bash
ruff check .
```

Both run on GitHub Actions on every push and pull request (`.github/workflows/tests.yml`, Python 3.12).

## Train, resume, evaluate

```bash
# 1. learn for 20,000 days and save the state
python -m shoplearn train --fee 200 --days 20000 --seed 0 --out shop.ckpt

# 2. a later session: continue for 10,000 more days from the saved state
python -m shoplearn train --fee 200 --days 10000 --seed 0 --resume shop.ckpt --out shop.ckpt

# 3. how good is the policy?
python -m shoplearn evaluate shop.ckpt
```

My run of these three commands printed (one JSON object on standard output):

```json
{"days_trained": 30000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "score": 6006.553309045128, "optimum": 6065.478214693594, "regret": 58.92490564846594,
 "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 "q_sha256": "40c5a27d43284888e0b138433eaa2f60412a0eae4fbf6f9b4899033f509540f0"}
```

Training 30,000 days in one run (`train --fee 200 --days 30000 --seed 0 --out once.ckpt`) gives the same
`q_sha256`. `policy` is the order for stock 0, 1, …, 10; `optimum` is value iteration's score; `regret` is
`optimum - score`, in tenge.

## Commands

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee per day with an order | integer ≥ 0 |
| `--days` | days to train in this run (for `compare`: days for Q-learning) | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | checkpoint to write (may be the same file as `--resume`) | a path |
| `--resume` | checkpoint to continue from | an existing checkpoint |
| `--alpha` | first step size, default 0.5 | (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, or `inf` |
| `--epsilon` | exploration, default 0.2 | [0, 1] |
| `--n-seeds` | `compare` runs seeds 0 … K−1 | integer ≥ 2 |

- With `--resume`, `--fee` and `--seed` are required and must match the checkpoint; `--alpha`,
  `--half-life` and `--epsilon` may be left out (the saved values apply) and must match if given.
- γ = 0.95 everywhere.
- `compare` runs the order-up-to sweep, value iteration and Q-learning of Lab 07 (`compare_strategies`) and
  prints one JSON object: `fee`, `days`, `n_seeds`, `optimum` and one entry per route with the fields of
  `Comparison.rows()` (`route`, `runs`, `regret_mean`, `score_sd`, …).

## When something is wrong

A bad or missing argument, a checkpoint that is missing, truncated, edited or of another format version, and a
resume whose settings do not match all end with a short message on standard error and a non-zero exit code
(1, or 2 for argument errors), with no Python traceback, and `--out` is not written. For example:

```
$ python -m shoplearn train --fee -1 --days 5 --seed 0 --out x.ckpt
python -m shoplearn train: error: argument --fee: must be an integer >= 0, got -1
```

## Layout

```
lab08_core.py            the shop, the three routes and the checks (supplied, unchanged)
shoplearn/
  __main__.py            python -m shoplearn
  cli.py                 the command line and the error handling
  learners.py            bellman_backup, epsilon_greedy, q_update (from Lab 07)
  training.py            Settings and Trainer: the run_q_learning loop, stoppable after any day
  checkpoint.py          save/load of a Trainer: versioned JSON with a checksum, atomic writes
  report.py              what evaluate and compare print
tests/                   pytest: learners, trainer, checkpoint, and the three commands as processes
.github/workflows/       CI: the tests on every push and pull request
requirements.txt         pinned dependencies
pyproject.toml           project metadata and the pytest configuration
```

Checkpoints (`*.ckpt`) are not committed (`.gitignore`).
