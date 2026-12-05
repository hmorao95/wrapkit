# Agent guide

Instructions for AI coding agents working in this repository.

## What this is

`wrapkit` is the shared infrastructure of the data-API wrappers in
`github.com/hmorao95` (logging and redaction, disk cache, retries and throttle,
tidy frames, incremental updates, file output, python-fire helpers). The
wrappers depend on it by git tag. The repository is public: it must only hold
generic code, never a key, token, endpoint secret or anything specific to one
data source.

Layout: `src/wrapkit/` (one module per area, see the README), `tests/`
(network-free pytest suite).

## Setup

```bash
uv sync
```

`.python-version` pins the local environment to Python 3.12, the supported
floor. CI runs the checks on 3.12 and 3.13, with `UV_PYTHON` set from the
matrix. Keep that variable. A `--python` flag on `uv sync` alone does not hold,
because the next `uv run` reads `.python-version` and rebuilds `.venv` on 3.12.

## Quality gate (must pass before every commit)

CI runs exactly these on Python 3.12 and 3.13:

```bash
uv run ruff check .
uv run ruff format --check .
uv run codespell src tests README.md CHANGELOG.md
uv run deptry src
uv run interrogate -c pyproject.toml src tests
uv run mypy
uv run ty check
uv run pytest            # coverage >= 95%
```

Do not weaken the gate to make it pass.

## Conventions

- Google-style docstrings with `Args:` / `Returns:` / `Raises:`; `mypy --strict`;
  `from __future__ import annotations`; exception messages go in a `msg`
  variable first.
- Behaviour is part of the contract: the wrappers' own test suites rely on it.
  Changing a default, a log line or an error message is a breaking change for
  them; note it in the changelog.
- Text the user sees in a wrapper (messages in Portuguese for ine-pt-api, for
  example) comes from the caller; wrapkit's own messages are English.
- Tests never hit the network.

## Git and releases

- Branch, open a PR, squash-merge once CI is green.
- **Commit as the repo owner.**
- Releasing: move `[Unreleased]` under `## [X.Y.Z] - <date>`, bump the version
  in `pyproject.toml` and `src/wrapkit/__init__.py`, `uv lock`, merge, then
  `git tag -a vX.Y.Z` and `gh release create vX.Y.Z`. Wrappers then bump their
  pin, one PR each.
- Publishing: a published GitHub release triggers
  `.github/workflows/publish.yml` (uv build + `uv publish` via PyPI Trusted
  Publishing, environment `pypi`, no token). It checks that the tag,
  `pyproject.toml` and `__version__` agree before uploading. wrapkit is on PyPI
  from 0.4.0; wrappers may depend on `wrapkit>=X.Y,<X.(Y+1)` instead of a git
  tag, which is what lets a wrapper itself go on PyPI.
