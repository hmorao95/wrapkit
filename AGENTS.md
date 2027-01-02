# Agent guide

Instructions for AI coding agents working in this repository.

## What this is

`wrapkit` is the shared infrastructure of the data-API wrappers in
`github.com/hmorao95` (logging and redaction, disk cache, retries and throttle,
tidy frames, incremental updates, file output, provenance records and
snapshots for reproducible data builds, python-fire helpers, SDMX
parsing, and request building and parsing for the .Stat Suite, OData, CKAN
and Opendatasoft platforms). The wrappers depend on its PyPI release by minor
range (`wrapkit>=0.11,<0.12`). The repository is public: it must only hold
generic code, never a key, token, endpoint secret or anything specific to one
data source.

Layout: `src/wrapkit/` (one module per area, see the README), `tests/`
(network-free pytest suite, one file per module), `docs/` (Sphinx site). The
docs pages include sections of `README.md` between `<!-- docs-...-start -->`
and `<!-- docs-...-end -->` markers, so edit that text in the README and keep
the markers. The README also describes the layout every wrapper follows; keep
it and the wrapper list current when a wrapper is added or changes shape.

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
uv run codespell src tests docs README.md CHANGELOG.md
uv run deptry src
uv run interrogate -c pyproject.toml src tests
uv run mypy
uv run ty check
uv run pytest            # coverage >= 95%
```

The Docs workflow builds the site with warnings as errors:

```bash
uv run --isolated --python 3.13 --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
```

It publishes to GitHub Pages on pushes to `main`. The `docs` group needs
Python 3.13 (`[tool.uv.dependency-groups]`), because Sphinx for 3.12 holds
docutils at a version with known vulnerabilities.

Do not weaken the gate to make it pass.

`uvx pre-commit run --all-files` runs the hooks in `.pre-commit-config.yaml`
(install them once with `uvx pre-commit install`). Besides ruff, codespell and
mypy they check `pyproject.toml` (validate-pyproject), that `uv.lock` matches
it (uv-lock), and the workflows (zizmor, actionlint, check-github-workflows).
mypy runs as `uv run mypy`, at the locked version; every other hook is pinned
to a commit SHA. Update them with `uvx pre-commit autoupdate --freeze`, then
set ruff and codespell back to the versions in `uv.lock` if it moved them past
those.

## Conventions

- Google-style docstrings with `Args:` / `Returns:` / `Raises:`; `mypy --strict`;
  `from __future__ import annotations`; exception messages go in a `msg`
  variable first.
- Behaviour is part of the contract: the wrappers' own test suites rely on it.
  Changing a default, a log line or an error message is a breaking change for
  them; note it in the changelog.
- The same holds for the reusable workflows the wrappers call,
  `.github/workflows/wrapper-ci.yml` and `wrapper-docs.yml`: their inputs and
  defaults are an interface (`tests/test_workflows.py` pins them), and they
  never take or read a secret.
- Text the user sees in a wrapper (messages in Portuguese for ine-pt-api, for
  example) comes from the caller; wrapkit's own messages are English.
- Tests never hit the network.

## Writing for human readers

- Code comments, docstrings, docs, changelog entries, commit messages and PR
  descriptions are read later by someone who was not in the session that
  wrote them. Write for that person.
- Describe the final code and what you verified, not what you tried. Start
  with the behaviour a user sees, or the problem being fixed, then the
  implementation. Name functions, files and parameters as they are spelled
  in the code.
- Leave out rejected approaches, intermediate edits, the tools and local
  commands you used, branch or draft status and the history of the session,
  unless the reader needs them to understand the change.
- A PR description says what changed and why. It does not list the checks CI
  runs; it does mention what a reviewer cannot see from CI, such as a run
  against a live API or a decision about a source's data terms.
- Keep existing comments that are still useful; change them only when the
  change makes them wrong.
- Before you finish, reread each text you changed as a reader who has none of
  the session's context.

## Code review

- Review thoroughly: report bugs, regressions, missing or weak tests, unclear
  code, needless complexity and anything that departs from this guide.
- Number the findings and order them from most to least severe. Give the file
  and line for each, and say whether it blocks the merge.
- Review the change itself: leave pre-existing problems in code it does not
  touch out of the review, and do not hold human authors to rules meant only
  for agents (committing as the repo owner, for example).

## Git and releases

- Branch, open a PR, squash-merge once CI is green.
- **Commit as the repo owner.**
- Releasing: move `[Unreleased]` under `## [X.Y.Z] - <date>`, bump the version
  in `pyproject.toml`, `src/wrapkit/__init__.py`, `CITATION.cff` (with its
  date) and the README citation, `uv lock`, merge, then
  `git tag -a vX.Y.Z` and `gh release create vX.Y.Z`. Wrappers then bump their
  pin, one PR each.
- Publishing: a published GitHub release triggers
  `.github/workflows/publish.yml`: a `build` job checks that the tag,
  `pyproject.toml` and `__version__` agree and builds with the locked `build`
  group (`uv build --no-build-isolation`), and a `pypi`
  job (environment `pypi`, the only one with `id-token: write`) uploads the
  built files with `uv publish` via PyPI Trusted Publishing, no token. Keep
  the build out of the job that can mint the upload token. The `pypi`
  environment requires the repo owner's approval: the `pypi` job waits until
  the owner approves the deployment in the Actions run, so ask them to, and
  nothing is on PyPI until then. `v*` tags are protected by a ruleset: once
  pushed, a release tag cannot be moved or deleted, so check the version
  before tagging. wrapkit is on PyPI
  from 0.4.0; wrappers may depend on `wrapkit>=X.Y,<X.(Y+1)` instead of a git
  tag, which is what lets a wrapper itself go on PyPI.
