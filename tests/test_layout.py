"""This module tests :mod:`wrapkit.layout`, on small fake repositories in ``tmp_path``."""

from __future__ import annotations  # For postponed evaluation of annotations

import ast  # For reading the checker's string constants and an import statement
import io  # For a stdout with the encoding of Windows
import json  # For reading the JSON output
import re  # For the :exclude-members: line and the badge link patterns
import runpy  # For running the module as ``python -m`` does
import shutil  # For finding git, and hiding it
import subprocess  # For running git init and add  # ruff: ignore[suspicious-subprocess-import] - runs git init and add in tmp_path
import sys  # For the argv of the ``python -m`` run
import textwrap  # For dedenting the configuration tables
import warnings  # For silencing the RuntimeWarning of the re-run module
from pathlib import Path  # For the fake repositories' paths
from typing import TYPE_CHECKING  # For the type-checking-only imports

import pytest  # For fixtures, parametrization and raises

import wrapkit  # For the running wrapkit's version
from wrapkit import client, layout  # For the client classes and the checker under test

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence  # For type hints

#: A 40-hex commit SHA for pinned actions and hooks.
SHA = "0123456789abcdef0123456789abcdef01234567"
REPO = "https://github.com/example/example-client"
_MAJOR, _MINOR = (int(part) for part in wrapkit.__version__.split(".")[:2])
#: The wrapkit range of the fake repository: the running wrapkit's minor.
RANGE = f">={_MAJOR}.{_MINOR},<{_MAJOR}.{_MINOR + 1}"
#: A range that leaves the running wrapkit out.
OLD_RANGE = ">=0.1,<0.2"
#: The running wrapkit's minor, from the running version on.
PATCH_RANGE = f">={wrapkit.__version__},<{_MAJOR}.{_MINOR + 1}"

_EXCLUDE = ",\n      ".join(client.SETTINGS_ATTRIBUTES)

#: A repository that passes every rule.
BASE: dict[str, str] = {
    "AGENTS.md": f"""\
# Agent guide

## What this is

`example-client` wraps a made-up API on top of wrapkit (`wrapkit{RANGE}`).

## Setup

Run `uv sync`.

## Quality gate (must pass before every commit)

```bash
uv run ruff check .
uv run ruff format --check .
uv run codespell src tests
uv run deptry src
uv run interrogate -c pyproject.toml src tests   # docstring coverage >= 90%
uv run mypy
uv run ty check
uv run pytest                                    # coverage >= 95%
```

## Conventions

Google docstrings.

## Writing for human readers

Plain words.

## Git and releases

Squash-merge.

## Code review

Number the findings.

## Tests

No network.
""",
    "CLAUDE.md": "@AGENTS.md\n",
    "LICENSE": "MIT License\n",
    "README.md": f"""\
# example-client

[![PyPI](https://img.shields.io/pypi/v/example-client.svg)](https://pypi.org/project/example-client/)
[![Downloads](https://static.pepy.tech/badge/example-client/month)](https://pepy.tech/projects/example-client)
[![GitHub release](https://img.shields.io/github/v/release/example/example-client)]({REPO}/releases)
[![CI]({REPO}/actions/workflows/ci.yml/badge.svg)]({REPO}/actions/workflows/ci.yml)
[![Docs]({REPO}/actions/workflows/docs.yml/badge.svg)]({REPO}/actions/workflows/docs.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-blue.svg)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/badge/ruff-blue.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue.svg)](https://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-green.svg)](https://github.com/pre-commit/pre-commit)
[![zizmor](https://img.shields.io/badge/zizmor-white.svg)](https://zizmor.sh/)
[![Keep a Changelog](https://img.shields.io/badge/changelog-orange.svg)](https://keepachangelog.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/license/mit)

A wrapper for a made-up API, built on wrapkit (`wrapkit{RANGE}`).

## Command line

`example-client --help`.

## Logging

On stderr.

### Request limits

One a second.

## Layout

<!-- docs-layout-start -->

```text
src/example/
  __init__.py      public API and __version__
  __main__.py      python -m example
  cli.py           the command line
  client.py        the client; the only module that sends requests
                   (helpers.py, parsing.py and the like hold the rest)
  exceptions.py    the errors
  <topic>.py       a placeholder, never compared
tests/
  conftest.py      fixtures
  test_cli.py      tests of cli.py
  test_client.py   tests of client.py
  test_exceptions.py  tests of exceptions.py
  test_live.py     live checks, deselected
  fixtures/        recorded answers
    nested.py      not compared

docs/              Sphinx site
```

<!-- docs-layout-end -->

## Development

Clone it.

## Citation

See CITATION.cff.

## Data and terms

Made up.
""",
    "CHANGELOG.md": f"""\
# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com).

## [Unreleased]

## [1.2.0] - 2026-12-01

### Added

- A [linked][docs] feature.

## [1.1.0] - 2026-11-01

### Fixed

- A bug.

[Unreleased]: {REPO}/compare/v1.2.0...HEAD
[1.2.0]: {REPO}/compare/v1.1.0...v1.2.0
[1.1.0]: {REPO}/releases/tag/v1.1.0
[docs]: https://example.org/docs
""",
    "CITATION.cff": """\
cff-version: 1.2.0
title: "example-client"
version: "1.2.0"
date-released: "2026-12-01"
""",
    ".pre-commit-config.yaml": f"""\
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: {SHA}  # frozen: v0.17.6
    hooks:
      - id: ruff-check
      - id: ruff-format
  - repo: https://github.com/codespell-project/codespell
    rev: {SHA}  # frozen: v2.4.3
    hooks:
      - id: codespell
  - repo: local
    hooks:
      - id: mypy
        entry: uv run mypy
  - repo: https://github.com/abravalheri/validate-pyproject
    rev: {SHA}  # frozen: v0.27
    hooks:
      - id: validate-pyproject
  - repo: https://github.com/astral-sh/uv-pre-commit
    rev: {SHA}  # frozen: 0.13.15
    hooks:
      - id: uv-lock
  - repo: https://github.com/zizmorcore/zizmor-pre-commit
    rev: {SHA}  # frozen: v1.33.1
    hooks:
      - id: zizmor
  - repo: https://github.com/rhysd/actionlint
    rev: "{SHA}"  # frozen: v1.7.12
    hooks:
      - id: actionlint
  - repo: https://github.com/python-jsonschema/check-jsonschema
    rev: {SHA}  # frozen: 0.40.0
    hooks:
      - id: check-github-workflows
""",
    ".editorconfig": "root = true\n",
    ".gitattributes": "* text=auto\n",
    ".gitignore": "# CLI output\noutputs/*\n!outputs/.gitkeep\n",
    ".python-version": "3.12\n",
    "uv.lock": f"""\
version = 1

[[package]]
name = "codespell"
version = "2.4.3"

[[package]]
name = "ruff"
version = "0.17.6"

[[package]]
name = "wrapkit"
version = "{wrapkit.__version__}"
""",
    ".github/dependabot.yml": """\
version: 2
updates:
  - package-ecosystem: uv
    directory: /
  - package-ecosystem: "github-actions"
    directory: /
""",
    ".github/PULL_REQUEST_TEMPLATE.md": "## What changed\n",
    ".github/workflows/ci.yml": f"""\
name: CI

on:
  push:
    branches: [main]

permissions:
  contents: read

jobs:
  quality:
    runs-on: ubuntu-latest
    env:
      UV_PYTHON: "3.12"
    steps:
      # Actions are pinned to a commit (v4.3.1 here is only a comment).
      - uses: actions/checkout@{SHA} # v4.3.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@{SHA}
      - name: Install dependencies (ruff check is not run here)
        run: uv sync
      - run: uv run ruff check --output-format=github .
      - run: uv run ruff format --check .
      - name: Codespell
        run: |
          uv run codespell src tests
      - run: uv run deptry src
      - run: >-
          uv run interrogate -c pyproject.toml src tests
      - run: uv run mypy
      - run: uv run ty check
      - run: uv run pytest
""",
    ".github/workflows/docs.yml": f"""\
name: Docs
on: [push]
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - name: Check out
        uses: actions/checkout@{SHA}
        with:

          fetch-depth: 0
          persist-credentials: false
      - uses: ./.github/actions/local
      - run: uv run sphinx-build -W --keep-going -b html docs docs/_build/html
""",
    ".github/workflows/publish.yml": f"""\
name: Publish
on:
  release:
    types: [published]
permissions:
  contents: read
  id-token: write
jobs:
  pypi:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{SHA}
        with:
          persist-credentials: false
      - name: Versions agree
        run: |
          tag="${{GITHUB_REF_NAME#v}}"
          grep -q "version = \\"$tag\\"" pyproject.toml
          grep -q "__version__ = \\"$tag\\"" src/example/__init__.py
          grep -q "version: \\"$tag\\"" CITATION.cff
      - run: uv build
""",
    ".github/workflows/README.md": "Workflows.\n",
    "docs/conf.py": f"""\
from importlib import metadata

project = "example-client"
release = metadata.version("example-client")
html_theme_options = {{"github_url": "{REPO}/", "navigation_with_keys": True}}
""",
    "docs/index.md": "# example-client\n",
    "docs/installation.md": f"Install it: `pip install example-client` (needs `wrapkit{RANGE}`).\n",
    "docs/usage.md": "# Usage\n",
    "docs/changelog.md": "```{include} ../CHANGELOG.md\n```\n",
    "docs/layout.md": """\
# Layout

```{include} ../README.md
:start-after: <!-- docs-layout-start -->
:end-before: <!-- docs-layout-end -->
```
""",
    "docs/api.rst": f"""\
API reference
=============

.. autoclass:: example.ExampleClient
   :members:
   :show-inheritance:
   :exclude-members:
      {_EXCLUDE}

.. autoclass:: example.client.Helper
   :members:

.. autofunction:: example.cli.cli
""",
    "pyproject.toml": f"""\
[project]
name = "example-client"
version = "1.2.0"
description = "A wrapper for a made-up API."
requires-python = ">= 3.12"
license = "MIT"
license-files = ["LICENSE"]
classifiers = [
    "Programming Language :: Python :: 3.12",
    "Typing :: Typed",
]
dependencies = [
    "requests>=2.28",
    "wrapkit{RANGE}",
]

[project.urls]
Homepage = "{REPO}"
Repository = "{REPO}.git"
Changelog = "{REPO}/blob/main/CHANGELOG.md"
Issues = "{REPO}/issues"

[project.scripts]
example-client = "example.cli:cli"

[dependency-groups]
dev = [
    "ruff>=0.4.8",
    "mypy>=1.8",
    "codespell>=2.2.6",
    "deptry>=0.16",
    "interrogate>=1.7",
    "coverage>=7.4",
    "pytest>=8.1",
    "pytest-cov>=5.0",
    {{include-group = "typing"}},
]
typing = ["ty>=0.0.1a1", "types-requests>=2.32"]
docs = ["sphinx>=7.3"]

[tool.uv]
default-groups = ["dev", "typing"]

[tool.hatch.build.targets.wheel]
packages = ["src/example"]

[tool.deptry.per_rule_ignores]
DEP002 = ["requests"]

[tool.codespell]
skip = "*.lock"

[tool.interrogate]
fail-under = 95

[tool.ruff]
target-version = "py312"
line-length = 88

[tool.mypy]
strict = true
python_version = "3.12"

[tool.pytest.ini_options]
addopts = ["-v", "-m", "not live"]

[tool.coverage.report]
fail_under = 95
""",
    "src/example/__init__.py": '"""The example wrapper."""\n\n__version__ = "1.2.0"\n',
    "src/example/__main__.py": "from example.cli import cli\n\ncli()\n",
    "src/example/py.typed": "",
    "src/example/cli.py": """\
import requests

from example.client import ExampleClient


def cli() -> None:
    try:
        ExampleClient().series()
    except requests.RequestException:
        pass
""",
    "src/example/client.py": """\
import requests
from wrapkit import client
from wrapkit.http import RateLimit

from example import exceptions

LIMIT = RateLimit(requests_per_second=1, source="https://api.example.org/limits")


class _Base(client.BaseClient):
    distribution = "example-client"


class ExampleClient(_Base):
    rate_limit = LIMIT
    error_class = exceptions.ExampleError
    logger: object = None

    def series(self) -> object:
        return requests.get("https://api.example.org/series")


class _Retry(Exception):
    pass


class Helper:
    value = 1


class Rows(list[str]):
    pass
""",
    "src/example/exceptions.py": """\
class ExampleError(RuntimeError):
    pass


class ExampleKeyError(ExampleError):
    pass
""",
    "tests/conftest.py": 'import pytest\n\nplugins: list[str]\nother = 1\npytest_plugins = ["wrapkit.testing"]\n',
    "tests/test_cli.py": "def test_cli() -> None:\n    assert True\n",
    "tests/test_client.py": "from wrapkit.testing import FakeSession\n",
    "tests/test_exceptions.py": "def test_errors() -> None:\n    assert True\n",
    "tests/test_live.py": "def test_live() -> None:\n    assert True\n",
    "tests/fixtures/NOTICE.md": "Synthetic answers.\n",
    "tests/fixtures/answer.json": "{}\n",
    "tests/fixtures/nested.py": "VALUE = 1\n",
}

#: A ci.yml that leaves the checks to wrapkit's shared workflow; the value of
#: ``python-versions`` follows it.
SHARED_CI = f"""\
name: CI
on: [push]
permissions:
  contents: read
jobs:
  ci:
    uses: example/wrapkit/.github/workflows/wrapper-ci.yml@{SHA} # v0.9.0
    with:
      layout-check: true
      python-versions: """

#: A matrix with its list of Python versions written over several lines.
MATRIX = """\
    strategy:
      matrix:
        python: [
          "3.12",
          "3.13",
        ]
    env:
      UV_PYTHON: ${{ matrix.python }}
"""

#: A change to one file: new content, ``(old, new)`` replacements, or ``None``
#: to leave the file out.
type Edit = str | tuple[str, str] | list[tuple[str, str]] | None
type Edits = dict[str, Edit]


def build(
    root: Path, edits: Edits | None = None, *, base: Mapping[str, str] = BASE
) -> Path:
    """
    This function writes the fake repository, changed by ``edits``.

    Args:
        root (Path): Where to write it.
        edits (Edits | None): Per path: new content, ``None`` to leave the
            file out, or ``(old, new)`` pairs (one, or a list) to replace
            text (``old`` must occur).
        base (Mapping[str, str]): The files to start from.

    Returns:
        Path: ``root``.
    """
    files = dict(base)
    for path, edit in (edits or {}).items():
        if edit is None:
            files.pop(path)
        elif isinstance(edit, (tuple, list)):
            for old, new in [edit] if isinstance(edit, tuple) else edit:
                assert old in files[path], (path, old)
                files[path] = files[path].replace(old, new)
        else:
            files[path] = edit
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return root


def run(
    root: Path, edits: Edits | None = None, *, tag: str | None = None
) -> list[layout.Finding]:
    """
    This function builds the fake repository and checks it without git.

    Args:
        root (Path): Where to write it.
        edits (Edits | None): Changes to :data:`BASE`.
        tag (str | None): A release tag, for release mode.

    Returns:
        list[layout.Finding]: The findings.
    """
    return layout.check(build(root, edits), git=False, tag=tag)


def restate(old: str, new: str) -> Edits:
    """
    This function changes the wrapkit range wherever the fake repository states it.

    Args:
        old (str): The range to replace.
        new (str): The new one.

    Returns:
        Edits: The edits, for ``pyproject.toml`` and the docs.
    """
    return dict.fromkeys(
        ("pyproject.toml", "AGENTS.md", "README.md", "docs/installation.md"),
        (f"wrapkit{old}", f"wrapkit{new}"),
    )


def rules(findings: Sequence[layout.Finding]) -> set[str]:
    """
    This function collects the rule IDs of some findings.

    Args:
        findings (Sequence[layout.Finding]): Findings.

    Returns:
        set[str]: Their rules.
    """
    return {finding.rule for finding in findings}


def git(root: Path, *args: str) -> None:
    """
    This function runs git quietly in ``root``.

    Args:
        root (Path): The repository.
        *args (str): The git arguments.
    """
    executable = shutil.which("git")
    assert executable is not None
    command = [executable, "-C", str(root), *args]
    subprocess.run(command, check=True, capture_output=True)  # ruff: ignore[subprocess-without-shell-equals-true] - git, no shell


# --------------------------------------------------------------------------- #
# The single sources of truth
# --------------------------------------------------------------------------- #


def test_settings_attributes_are_the_public_settings() -> None:
    """This function checks that SETTINGS_ATTRIBUTES names every public class-level setting of both clients."""
    declared: set[str] = set()
    for cls in (client._ClientCore, client.BaseClient, client.AsyncBaseClient):
        declared |= {
            name
            for name in vars(cls).get("__annotations__", {})
            if not name.startswith("_")
        }
    assert set(client.SETTINGS_ATTRIBUTES) == declared
    assert len(set(client.SETTINGS_ATTRIBUTES)) == len(client.SETTINGS_ATTRIBUTES)
    # BaseClient has every setting; the adapter-mode ones are not on
    # AsyncBaseClient, where excluding them in the docs is harmless.
    for name in client.SETTINGS_ATTRIBUTES:
        assert hasattr(client.BaseClient, name)
    adapter_only = {
        "adapter_retry_args",
        "retry_methods",
        "adapter_raise_on_status",
        "retry_class",
        "refused_statuses",
        "throttle_redirects",
        "caller_session",
    }
    for name in set(client.SETTINGS_ATTRIBUTES) - adapter_only:
        assert hasattr(client.AsyncBaseClient, name)
    for name in adapter_only:
        assert not hasattr(client.AsyncBaseClient, name)


def test_module_docstring_recommends_the_settings_attributes() -> None:
    """This function checks that the docstring's :exclude-members: line is built from SETTINGS_ATTRIBUTES."""
    doc = client.__doc__ or ""
    assert "{exclude_members}" not in doc
    found = re.search(
        r"^    :exclude-members: (.*?)\n\n", doc, re.MULTILINE | re.DOTALL
    )
    assert found is not None
    names = [name.strip() for name in found.group(1).split(",")]
    assert names == list(client.SETTINGS_ATTRIBUTES)
    assert all(len(line) <= 79 for line in found.group(0).splitlines())


def test_wrapkit_readme_has_the_standard_badges() -> None:
    """This function checks that the README of wrapkit shows STANDARD_BADGES, in order, with the right links."""
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    badges = layout._readme_badges(readme)
    assert [label for label, _, _, _ in badges] == [
        badge.label for badge in layout.STANDARD_BADGES
    ]
    for (_, _, target, _), badge in zip(badges, layout.STANDARD_BADGES, strict=True):
        pattern = badge.target.replace(
            "{repository}", re.escape("https://github.com/hmorao95/wrapkit")
        ).replace("{dist}", "wrapkit")
        assert re.fullmatch(pattern, target, re.IGNORECASE), badge


def test_rule_table() -> None:
    """This function checks that every rule has an ID matching its group, a summary and a severity."""
    for rule_id, rule in layout.RULES.items():
        assert rule.id == rule_id
        assert re.fullmatch(r"[A-KX]\d{1,2}", rule_id)
        assert rule.summary.endswith(".")
        assert rule.severity in {"error", "warning"}
    assert "K1" not in layout.RULES
    assert layout.RULES["E2"].mixed
    assert layout.RULES["I8"].mixed
    reference = layout.reference_markdown()
    assert (
        sum(line.startswith("| ") for line in reference.splitlines())
        == len(layout.RULES) + len(layout.CONFIG_KEYS) + 2
    )
    assert "| E2 | error/warning |" in reference
    assert "| `coverage-floor` |" in reference


def test_layout_names_no_wrapper() -> None:
    """
    This function checks that the checker's strings name no wrapper (``-client`` or ``-api``).

    The placeholder ``example-client`` is the one such name allowed.
    """
    source = Path(layout.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    strings = " ".join(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    )
    assert "-client" not in strings.replace("example-client", "")
    assert "-api" not in strings


# --------------------------------------------------------------------------- #
# A passing repository
# --------------------------------------------------------------------------- #


def test_the_base_repository_passes(tmp_path: Path) -> None:
    """This function checks that the fake repository follows every rule."""
    assert run(tmp_path) == []


def test_git_lists_only_tracked_files(tmp_path: Path) -> None:
    """This function checks that, with git, untracked build output is never read and deleted files are skipped."""
    build(tmp_path)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    (tmp_path / "src/example/helpers.py").write_text(
        "requests.get('x')\n", encoding="utf-8"
    )
    (tmp_path / "docs/_build").mkdir()
    (tmp_path / "docs/_build/page.md").write_text(
        "wrapkit>=0.1,<0.2\n", encoding="utf-8"
    )
    (tmp_path / "docs/usage.md").unlink()
    assert rules(layout.check(tmp_path)) == {"A3"}
    assert rules(layout.check(tmp_path, git=False)) == {"A3", "B4", "B6", "C2"}


def test_walk_skips_caches_and_builds(tmp_path: Path) -> None:
    """This function checks that --no-git leaves out environments, caches, build output and egg-info."""
    build(tmp_path)
    for skipped in (
        ".venv/lib",
        "docs/_build",
        "pkg.egg-info",
        "src/example/__pycache__",
    ):
        (tmp_path / skipped).mkdir(parents=True)
        (tmp_path / skipped / "x.md").write_text(
            "wrapkit>=0.1,<0.2\n", encoding="utf-8"
        )
    assert layout.check(tmp_path, git=False) == []


# --------------------------------------------------------------------------- #
# Each rule, failing
# --------------------------------------------------------------------------- #

FAILING: list[tuple[str, Edits]] = [
    ("A1", {"LICENSE": None}),
    ("A2", {".github/PULL_REQUEST_TEMPLATE.md": None}),
    ("A2", {"src/example/py.typed": None}),
    ("A3", {"docs/usage.md": None}),
    ("A4", {"CLAUDE.md": "See AGENTS.md.\n"}),
    ("A5", {"tests/fixtures/NOTICE.md": None}),
    ("A6", {"tests/test_live.py": None}),
    ("A7", {".github/dependabot.yml": ('"github-actions"', "npm")}),
    (
        "A7",
        {
            ".github/dependabot.yml": (
                "  - package-ecosystem: uv\n    directory: /\n",
                "  # - package-ecosystem: uv\n  #   directory: /\n",
            )
        },
    ),
    ("B1", {"src/example/__main__.py": None}),
    (
        "B2",
        {
            "src/example/client.py": (
                "class Helper:",
                "class Oops(exceptions.ExampleError):\n    pass\n\n\nclass Helper:",
            )
        },
    ),
    (
        "B2",
        {
            "src/example/cli.py": (
                "def cli",
                "class Failure(OSError):\n    pass\n\n\ndef cli",
            )
        },
    ),
    (
        "B2",
        {
            "src/example/client.py": (
                "class Helper:",
                "class TimeoutError(Exception):\n    pass\n\n\nclass Helper:",
            )
        },
    ),
    (
        "B3",
        {
            "pyproject.toml": (
                'example-client = "example.cli:cli"',
                'example-client = "example.cli:main"',
            )
        },
    ),
    (
        "B3",
        {
            "pyproject.toml": (
                '[project.scripts]\nexample-client = "example.cli:cli"\n',
                "",
            )
        },
    ),
    ("B3", {"src/example/cli.py": ("def cli() -> None:", "def cli() -> int:")}),
    ("B3", {"src/example/cli.py": ("def cli() -> None:", "def cli():")}),
    ("B3", {"src/example/cli.py": ("def cli() -> None:", "def main() -> None:")}),
    (
        "B4",
        {
            "src/example/cli.py": (
                "        pass",
                "        requests.post('https://api.example.org')",
            )
        },
    ),
    ("B4", {"src/example/cli.py": ("        pass", "        httpx.AsyncClient()")}),
    (
        "B4",
        {
            "src/example/cli.py": (
                "        pass",
                "        urllib.request.urlopen('https://api.example.org')",
            )
        },
    ),
    ("B4", {"src/example/cli.py": ("        pass", "        Session()")}),
    (
        "B5",
        {
            "src/example/client.py": (
                "from example import exceptions",
                "from example import cli, exceptions",
            )
        },
    ),
    ("B6", {"tests/test_exceptions.py": None}),
    (
        "B7",
        {"tests/test_client.py": "import wrapkit\n\nwrapkit.http._THROTTLES.clear()\n"},
    ),
    ("B7", {"tests/test_client.py": "from wrapkit.http import _jitter\n"}),
    ("B7", {"tests/test_client.py": "from wrapkit._secrets import mask_bytes\n"}),
    ("B7", {"tests/test_client.py": "from wrapkit import _urls\n"}),
    ("B7", {"tests/test_client.py": "import wrapkit._urls\n"}),
    ("B8", {"tests/conftest.py": "pytest_plugins = ['other.plugin']\n"}),
    ("B8", {"tests/conftest.py": None}),
    ("C1", {"README.md": ("<!-- docs-layout-end -->", "")}),
    ("C1", {"docs/layout.md": "# Layout\n"}),
    ("C2", {"README.md": ("  exceptions.py    the errors\n", "")}),
    (
        "C2",
        {
            "README.md": (
                "  conftest.py      fixtures\n",
                "  conftest.py      fixtures\n  test_gone.py     removed\n",
            )
        },
    ),
    ("C2", {"README.md": ("src/example/\n", "src/<pkg>/\n")}),
    ("C2", {"README.md": ("```text\n", "```\n")}),
    ("D1", {"pyproject.toml": (f'    "wrapkit{RANGE}",\n', "")}),
    (
        "D1",
        {
            "pyproject.toml": (
                f'"wrapkit{RANGE}"',
                '"wrapkit @ git+https://github.com/example/wrapkit@v0.3.1"',
            )
        },
    ),
    ("D1", {"pyproject.toml": (f'"wrapkit{RANGE}"', '"wrapkit>=0.7"')}),
    ("D1", {"pyproject.toml": (f'"wrapkit{RANGE}"', '"wrapkit>=0.7,<0.9"')}),
    (
        "D1",
        {"pyproject.toml": (f'"wrapkit{RANGE}"', '"wrapkit>=0.7.2,<0.9"')},
    ),
    (
        "D1",
        {"pyproject.toml": (f'"wrapkit{RANGE}"', '"wrapkit>=0.7.2.1,<0.8"')},
    ),
    ("D2", {"uv.lock": (f'version = "{wrapkit.__version__}"', 'version = "0.1.0"')}),
    ("D2", {"uv.lock": ('name = "wrapkit"', 'name = "other"')}),
    (
        "D3",
        {
            "AGENTS.md": (
                "## Setup\n",
                "## Setup\n\nwrapkit >= 0.4, < 0.5 was the old range.\n",
            )
        },
    ),
    ("D3", {"docs/installation.md": (f"wrapkit{RANGE}", "wrapkit>=0.4,<0.5")}),
    ("E1", {"src/example/__init__.py": ('"1.2.0"', '"1.2.1"')}),
    (
        "E1",
        {
            "src/example/__init__.py": (
                '__version__ = "1.2.0"',
                '__version__ = metadata.version("example-client")',
            )
        },
    ),
    ("E1", {"CITATION.cff": ('version: "1.2.0"', 'version: "1.1.0"')}),
    ("E1", {"CITATION.cff": ('version: "1.2.0"\n', "")}),
    ("E2", {"pyproject.toml": ('version = "1.2.0"', 'version = "1.1.0"')}),
    ("E2", {"pyproject.toml": ('version = "1.2.0"', 'version = "1.3.0"')}),
    ("E3", {"CITATION.cff": ("2026-12-01", "2026-12-02")}),
    ("E3", {"CITATION.cff": ('date-released: "2026-12-01"\n', "")}),
    (
        "E4",
        {
            ".github/workflows/publish.yml": (
                '          grep -q "version: \\"$tag\\"" CITATION.cff\n',
                "",
            )
        },
    ),
    ("F1", {"CHANGELOG.md": ("# Changelog\n", "# History\n")}),
    (
        "F1",
        {
            "CHANGELOG.md": (
                "[Keep a Changelog](https://keepachangelog.com)",
                "the usual format",
            )
        },
    ),
    ("F1", {"CHANGELOG.md": ("## [Unreleased]\n", "")}),
    (
        "F2",
        {
            "CHANGELOG.md": (
                "## [1.1.0] - 2026-11-01",
                "## [1.1.0] \u2013 1 November 2026",
            )
        },
    ),
    ("F2", {"CHANGELOG.md": ("## [1.1.0] - 2026-11-01", "## Version 1.1.0")}),
    ("F2", {"CHANGELOG.md": ("## [1.1.0] - 2026-11-01", "## [1.3.0] - 2026-11-01")}),
    ("F3", {"CHANGELOG.md": ("### Fixed", "### Documentation")}),
    ("F4", {"CHANGELOG.md": ("compare/v1.2.0...HEAD", "compare/v1.1.0...HEAD")}),
    ("F4", {"CHANGELOG.md": (f"[Unreleased]: {REPO}/compare/v1.2.0...HEAD\n", "")}),
    ("F5", {"CHANGELOG.md": (f"[1.2.0]: {REPO}/compare/v1.1.0...v1.2.0\n", "")}),
    ("F5", {"CHANGELOG.md": ("releases/tag/v1.1.0", "compare/v1.0.0...v1.1.0")}),
    (
        "F6",
        {
            "CHANGELOG.md": (
                f"[1.1.0]: {REPO}/",
                "[1.1.0]: https://github.com/example/other/",
            )
        },
    ),
    (
        "F6",
        {
            "CHANGELOG.md": (
                "[docs]: https://example.org/docs",
                "[docs]: https://example.org/docs\n[spare]: https://example.org",
            )
        },
    ),
    ("G1", {"README.md": ("pypi/v/example-client.svg", "pypi/v/other-client.svg")}),
    (
        "G1",
        {
            "README.md": (
                "v/release/example/example-client",
                "v/release/example/other-client",
            )
        },
    ),
    (
        "G1",
        {
            "README.md": (
                "pepy.tech/projects/example-client",
                "pepy.tech/projects/other-client",
            )
        },
    ),
    (
        "G1",
        {
            "README.md": (
                "A wrapper for",
                "[![Docs site](https://example.github.io/other-client/badge.svg)](https://example.github.io/other-client/)\n\nA wrapper for",
            )
        },
    ),
    (
        "G1",
        {
            "README.md": (
                f"[![CI]({REPO}/actions",
                "[![CI](https://github.com/example/other-client/actions",
            )
        },
    ),
    (
        "G2",
        {
            "README.md": (
                "[![Ruff](https://img.shields.io/badge/ruff-blue.svg)](https://github.com/astral-sh/ruff)\n",
                "",
            )
        },
    ),
    ("G2", {"README.md": ("[![CI]", "[![Tests]")}),
    (
        "G2",
        {
            "README.md": (
                "[![zizmor]",
                "[![Extra](https://example.org/x.svg)](https://example.org)\n[![zizmor]",
            )
        },
    ),
    (
        "G2",
        {
            "README.md": (
                "[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/license/mit)",
                "![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)",
            )
        },
    ),
    (
        "G2",
        {
            "README.md": [
                (
                    "[![PyPI](https://img.shields.io/pypi/v/example-client.svg)](https://pypi.org/project/example-client/)\n",
                    "",
                ),
                (
                    "[![Python]",
                    "[![PyPI](https://img.shields.io/pypi/v/example-client.svg)](https://pypi.org/project/example-client/)\n[![Python]",
                ),
            ]
        },
    ),
    (
        "G3",
        {
            "README.md": (
                "[![PyPI](https://img.shields.io/pypi/v/example-client.svg)](https://pypi.org/project/example-client/)\n",
                "",
            )
        },
    ),
    (
        "H1",
        {
            "docs/api.rst": [
                (
                    "   :show-inheritance:\n",
                    "   :show-inheritance:\n   :inherited-members:\n",
                ),
                ("      distribution,\n", ""),
            ]
        },
    ),
    ("H1", {"docs/api.rst": ("      logger,\n", "")}),
    (
        "H1",
        {
            "docs/api.rst": ("      logger,\n", ""),
            "src/example/client.py": [
                (
                    "from wrapkit import client\n",
                    "from wrapkit.client import BaseClient as WrapkitClient\n",
                ),
                ("client.BaseClient", "WrapkitClient"),
            ],
        },
    ),
    (
        "H1",
        {
            "docs/api.rst": [
                ("example.ExampleClient", "example.BaseClient"),
                ("      logger,\n", ""),
            ],
            "src/example/client.py": ("class ExampleClient(", "class BaseClient("),
        },
    ),
    (
        "H1",
        {
            "docs/api.rst": ".. automodule:: example.client\n   :members:\n   :inherited-members:\n"
        },
    ),
    ("H2", {"docs/api.rst": ("      logger,\n", "      logger, extra_name,\n")}),
    (
        "I1",
        {
            "pyproject.toml": (
                'requires-python = ">= 3.12"',
                'requires-python = ">=3.11"',
            )
        },
    ),
    (
        "I1",
        {"pyproject.toml": ('target-version = "py312"', 'target-version = "py311"')},
    ),
    ("I1", {"pyproject.toml": ("line-length = 88", "line-length = 100")}),
    ("I1", {"pyproject.toml": ("strict = true", "strict = false")}),
    ("I1", {"pyproject.toml": ("[tool.interrogate]\nfail-under = 95\n", "")}),
    ("I1", {"pyproject.toml": ('[tool.codespell]\nskip = "*.lock"\n', "")}),
    (
        "I1",
        {
            "pyproject.toml": (
                'default-groups = ["dev", "typing"]',
                'default-groups = ["dev"]',
            )
        },
    ),
    ("I1", {"pyproject.toml": ('docs = ["sphinx>=7.3"]\n', "")}),
    ("I1", {"pyproject.toml": ('    "pytest-cov>=5.0",\n', "")}),
    (
        "I2",
        {
            "pyproject.toml": ("fail_under = 95", "fail_under = 90"),
            "AGENTS.md": ("coverage >= 95%", "coverage >= 90%"),
        },
    ),
    ("I2", {"pyproject.toml": ("[tool.coverage.report]\nfail_under = 95\n", "")}),
    ("I3", {"AGENTS.md": ("coverage >= 95%", "coverage ≥ 96%")}),
    ("I4", {"pyproject.toml": ('typing = ["ty>=0.0.1a1", ', "typing = [")}),
    (
        "I4",
        {
            ".github/workflows/ci.yml": ("      - run: uv run ty check\n", ""),
            "AGENTS.md": ("uv run ty check\n", ""),
        },
    ),
    (
        "I5",
        {
            "pyproject.toml": (
                '[tool.deptry.per_rule_ignores]\nDEP002 = ["requests"]\n',
                "",
            )
        },
    ),
    ("I6", {"pyproject.toml": ('license = "MIT"', 'license = {text = "MIT"}')}),
    ("I7", {"pyproject.toml": (f'Issues = "{REPO}/issues"\n', "")}),
    ("I8", {"pyproject.toml": ('    "Typing :: Typed",\n', "")}),
    (
        "I8",
        {
            "pyproject.toml": (
                '    "Typing :: Typed",\n',
                '    "Programming Language :: Python :: 3.13",\n    "Typing :: Typed",\n',
            )
        },
    ),
    (
        "I8",
        {
            "pyproject.toml": (
                '    "Typing :: Typed",\n',
                '    "Programming Language :: Python :: 3.13",\n    "Typing :: Typed",\n',
            ),
            ".github/workflows/ci.yml": SHARED_CI + "'[\"3.12\"]'  # 3.13 later\n",
        },
    ),
    (
        "I9",
        {"pyproject.toml": ('addopts = ["-v", "-m", "not live"]', 'addopts = "-v"')},
    ),
    ("I9", {"pyproject.toml": ('"not live"', '"not (live and slow)"')}),
    ("I10", {"pyproject.toml": ('python_version = "3.12"\n', "")}),
    (
        "I11",
        {
            "pyproject.toml": (
                f'Repository = "{REPO}.git"',
                'Repository = "https://github.com/example/example"',
            )
        },
    ),
    (
        "J1",
        {
            ".github/workflows/ci.yml": ("      - run: uv run deptry src\n", ""),
            "AGENTS.md": ("uv run deptry src\n", ""),
        },
    ),
    (
        "J1",
        {
            ".github/workflows/ci.yml": (
                "      - run: uv run deptry src\n",
                f"  # ci:\n  #   uses: example/wrapkit/.github/workflows/wrapper-ci.yml@{SHA}\n",
            ),
            "AGENTS.md": ("uv run deptry src\n", ""),
        },
    ),
    ("J2", {"AGENTS.md": ("uv run ty check\n", "")}),
    (
        "J2",
        {"AGENTS.md": ("## Quality gate (must pass before every commit)", "## Checks")},
    ),
    ("J3", {".github/workflows/ci.yml": ('UV_PYTHON: "3.12"', 'UV_PYTHON: "3.13"')}),
    (
        "J3",
        {".github/workflows/ci.yml": ('    env:\n      UV_PYTHON: "3.12"\n', MATRIX)},
    ),
    (
        "J4",
        {
            ".github/workflows/ci.yml": (
                f"astral-sh/setup-uv@{SHA}",
                "astral-sh/setup-uv@v7",
            )
        },
    ),
    ("J4", {".github/workflows/docs.yml": ("permissions:\n  contents: read\n", "")}),
    (
        "J4",
        {".github/workflows/docs.yml": ("          persist-credentials: false\n", "")},
    ),
    (
        "J4",
        {".github/workflows/ci.yml": ("          persist-credentials: false\n", "")},
    ),
    (
        "J4",
        {
            ".github/workflows/last.yml": f"permissions: {{}}\njobs:\n  a:\n    steps:\n      - uses: actions/checkout@{SHA}\n"
        },
    ),
    ("J5", {".pre-commit-config.yaml": ("      - id: zizmor\n", "")}),
    (
        "J5",
        {".pre-commit-config.yaml": (f"rev: {SHA}  # frozen: v1.33.1", "rev: v1.33.1")},
    ),
    ("J6", {".pre-commit-config.yaml": ("frozen: v0.17.6", "frozen: v0.17.7")}),
    ("K2", {"README.md": ("## Logging\n", "## Logs\n")}),
    (
        "K2",
        {
            "README.md": (
                "## Logging\n\nOn stderr.\n",
                "```bash\n# Logging goes to stderr\nexample-client 2> log.txt\n```\n",
            )
        },
    ),
    ("K3", {"AGENTS.md": ("## Tests\n", "## Testing notes\n")}),
    ("K4", {".gitignore": "# nothing\n"}),
    (
        "K5",
        {
            "src/example/client.py": (
                'LIMIT = RateLimit(requests_per_second=1, source="https://api.example.org/limits")',
                "LIMIT = None",
            )
        },
    ),
    ("K6", {"docs/conf.py": ('project = "example-client"', 'project = "other"')}),
    (
        "K6",
        {
            "docs/conf.py": (
                'metadata.version("example-client")',
                'metadata.version("other")',
            )
        },
    ),
    ("K6", {"docs/conf.py": (f'"{REPO}/"', '"https://github.com/example/other"')}),
]


@pytest.mark.parametrize(
    ("rule", "edits"),
    FAILING,
    ids=[f"{rule}-{index}" for index, (rule, _) in enumerate(FAILING)],
)
def test_rule_fails(tmp_path: Path, rule: str, edits: Edits) -> None:
    """This function checks that each change breaks its rule, with the rule's severity."""
    findings = [finding for finding in run(tmp_path, edits) if finding.rule == rule]
    assert findings, rule
    for finding in findings:
        assert finding.line >= 1
        assert finding.message
        if not layout.RULES[rule].mixed:
            assert finding.severity == layout.RULES[rule].severity


#: Other valid ways to write what a rule asks for, each with that rule.
PASSING: list[tuple[str, Edits]] = [
    (
        "A7",
        {
            ".github/dependabot.yml": [
                ("ecosystem: uv\n", "ecosystem: uv  # uv.lock\n"),
                (
                    '  - package-ecosystem: "github-actions"\n    directory: /\n',
                    "  - {package-ecosystem: 'github-actions', directory: /}\n",
                ),
            ]
        },
    ),
    ("D1", restate(RANGE, PATCH_RANGE)),
    ("D1", restate(RANGE, f"{PATCH_RANGE}.0")),
    ("E1", {"src/example/__init__.py": ("__version__ =", "__version__: str =")}),
    (
        "E1",
        {
            "src/example/__init__.py": (
                "__version__ =",
                "__version__: str\n__version__ =",
            )
        },
    ),
    (
        "E1",
        {"src/example/__init__.py": ('"""The', '\ufeff"""The')},
    ),
    (
        "F1",
        {
            "CHANGELOG.md": [
                ("# Changelog\n", "\ufeff# Changelog\n"),
                (
                    "- A bug.\n",
                    "- A bug: pages now start with\n\n```markdown\n## Results\n### Table 1\n~~~\n```\n",
                ),
            ]
        },
    ),
    (
        "F2",
        {
            "CHANGELOG.md": (
                "- A [linked][docs] feature.\n",
                "- A [linked][docs] feature:\n\n  ```python\n  client.series()\n",
            )
        },
    ),
    (
        "G1",
        {
            "README.md": (
                "v/release/example/example-client",
                "v/release/example/example-client.svg",
            )
        },
    ),
    (
        "I1",
        {
            "pyproject.toml": [
                (
                    '    "ruff>=0.4.8",\n    "mypy>=1.8",\n',
                    '    {include-group = "Static_Checks"},\n',
                ),
                (
                    "typing = [",
                    'static-checks = ["ruff>=0.4.8", {include-group = "types"}]\ntypes = ["mypy>=1.8", {include-group = "static-checks"}]\ntyping = [',
                ),
            ]
        },
    ),
    (
        "I8",
        {
            ".github/workflows/ci.yml": ('    env:\n      UV_PYTHON: "3.12"\n', MATRIX),
            "pyproject.toml": (
                '    "Typing :: Typed",\n',
                '    "Programming Language :: Python :: 3.13",\n    "Typing :: Typed",\n',
            ),
        },
    ),
    ("I9", {"pyproject.toml": ('"not live"', '"not (slow or live)"')}),
    (
        "J1",
        {
            ".github/workflows/ci.yml": (
                "      - run: uv run ruff format --check .\n",
                "      - run: |\n          uv run ruff format \\\n            --check .\n",
            ),
            "AGENTS.md": ("ruff format --check .\n", "ruff format \\\n    --check .\n"),
        },
    ),
    (
        "J1",
        {
            ".github/workflows/ci.yml": [
                (
                    "      - run: uv run ruff format --check .\n",
                    "      - run: >-\n          uv run ruff format\n          --check .\n",
                ),
                (
                    "      - run: uv run mypy\n",
                    "      - run:\n          uv run mypy\n",
                ),
            ]
        },
    ),
    (
        "J3",
        {
            ".github/workflows/ci.yml": (
                "      - run: uv run pytest\n",
                '      - run: uv run --python=3.12 pytest\n      - run: uv run --with "pandas>=2.2,<3.0" --with numpy==3.1 pytest\n',
            )
        },
    ),
    (
        "J3",
        {
            ".github/workflows/ci.yml": (
                "  quality:\n",
                "  python:\n    name: Checks for release 3.14\n",
            )
        },
    ),
    ("J4", {".github/workflows/docs.yml": ("permissions:\n", '"permissions":\n')}),
    (
        "J4",
        {
            ".github/workflows/docs.yml": (
                "persist-credentials: false",
                'persist-credentials: "false"',
            ),
            ".github/workflows/publish.yml": (
                "        with:\n          persist-credentials: false\n",
                "        with: {fetch-depth: 0, persist-credentials: False}\n",
            ),
        },
    ),
]


@pytest.mark.parametrize(
    "edits",
    [edits for _, edits in PASSING],
    ids=[f"{rule}-{index}" for index, (rule, _) in enumerate(PASSING)],
)
def test_valid_forms_pass(tmp_path: Path, edits: Edits) -> None:
    """This function checks that another valid way to write what a rule asks for is no finding."""
    assert run(tmp_path, edits) == []


def test_messages_name_the_place(tmp_path: Path) -> None:
    """This function checks that findings carry the file and line where the problem is."""
    findings = run(
        tmp_path, {"CHANGELOG.md": ("compare/v1.2.0...HEAD", "compare/v1.0.0...HEAD")}
    )
    (finding,) = findings
    assert (finding.path, finding.rule, finding.severity) == (
        "CHANGELOG.md",
        "F4",
        "error",
    )
    assert (
        finding.line
        == BASE["CHANGELOG.md"]
        .splitlines()
        .index(f"[Unreleased]: {REPO}/compare/v1.2.0...HEAD")
        + 1
    )
    assert "/compare/v1.2.0...HEAD" in finding.message


def test_b2_ignores_private_exceptions(tmp_path: Path) -> None:
    """This function checks that a private exception class (`_Retry` in the base repository) is no finding."""
    assert "B2" not in rules(run(tmp_path))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import example.cli", True),
        ("import example.cli.sub", True),
        ("import example.client", False),
        ("from example import cli", True),
        ("from example import exceptions", False),
        ("from example.cli import main", True),
        ("from . import cli", True),
        ("from . import client", False),
        ("from .cli import main", True),
        ("from .other import cli", False),
        ("x = 1", False),
    ],
)
def test_imports_cli(source: str, expected: bool) -> None:
    """This function checks that every import form that reaches cli is found and others are not."""
    (node,) = ast.parse(source).body
    assert layout._imports_cli(node, "example") is expected


def test_d4_warns_when_the_checker_is_newer(tmp_path: Path) -> None:
    """This function checks that a range that leaves the running wrapkit out is a D4 warning."""
    edits = restate(RANGE, OLD_RANGE) | {
        "uv.lock": (f'version = "{wrapkit.__version__}"', 'version = "0.1.5"')
    }
    findings = run(tmp_path, edits)
    assert [(finding.rule, finding.severity) for finding in findings] == [
        ("D4", "warning")
    ]


def test_a_patch_floor_bounds_the_lock_and_the_checker(tmp_path: Path) -> None:
    """This function checks that with a floor such as 0.11.6, D2 and D4 refuse an earlier 0.11 release and D3 compares the whole range."""
    major, minor, patch = layout._version(wrapkit.__version__)
    later = f">={major}.{minor}.{patch + 1},<{major}.{minor + 1}"
    findings = run(tmp_path, restate(RANGE, later))
    assert [(finding.rule, finding.path) for finding in findings] == [
        ("D4", "pyproject.toml"),
        ("D2", "uv.lock"),
    ]
    edits = restate(RANGE, PATCH_RANGE)
    del edits["AGENTS.md"]
    assert {(finding.rule, finding.path) for finding in run(tmp_path, edits)} == {
        ("D3", "AGENTS.md")
    }


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (">=1.2,<1.3", ((1, 2, 0), (1, 3, 0))),
        (">= 1.2.7, < 1.3", ((1, 2, 7), (1, 3, 0))),
        (">=1.2.0,<1.3", ((1, 2, 0), (1, 3, 0))),
        (">=1.2,<1.4", None),
        (">=1.2.7,<1.4", None),
        (">=1.2.7,<2.0", None),
        (">=1.2,<1.3.0", ((1, 2, 0), (1, 3, 0))),
        (">=1.2.7,<1.3.0", ((1, 2, 7), (1, 3, 0))),
        (">=1.2.7,<1.3.1", None),
        (">=1.2.7", None),
        ("~=1.2.7", None),
        ("==1.2.7", None),
    ],
)
def test_minor_range(
    spec: str, expected: tuple[tuple[int, int, int], tuple[int, int, int]] | None
) -> None:
    """This function checks that a minor range may start at a patch release and must end at the next minor."""
    assert layout._minor_range(spec) == expected


# --------------------------------------------------------------------------- #
# Versions and release mode
# --------------------------------------------------------------------------- #

MID_BUMP: Edits = {
    "pyproject.toml": ('version = "1.2.0"', 'version = "1.3.0"'),
    "src/example/__init__.py": ('"1.2.0"', '"1.3.0"'),
    "CITATION.cff": ('version: "1.2.0"', 'version: "1.3.0"'),
    "CHANGELOG.md": (
        "## [Unreleased]\n",
        "## [Unreleased]\n\n### Added\n\n- Something new.\n",
    ),
}


def test_mid_bump_warns_then_fails_in_release_mode(tmp_path: Path) -> None:
    """This function checks that a version bumped ahead of a pending [Unreleased] warns and --release makes it an error."""
    findings = run(tmp_path, MID_BUMP)
    assert [(finding.rule, finding.severity) for finding in findings] == [
        ("E2", "warning")
    ]
    released = layout.check(tmp_path, git=False, release=True)
    assert [(finding.rule, finding.severity) for finding in released] == [
        ("E2", "error")
    ]
    dated = dict(MID_BUMP) | {
        "CITATION.cff": [
            ('version: "1.2.0"', 'version: "1.3.0"'),
            ("2026-12-01", "2026-12-20"),
        ]
    }
    assert [(finding.rule, finding.severity) for finding in run(tmp_path, dated)] == [
        ("E2", "warning")
    ]
    assert rules(layout.check(tmp_path, git=False, release=True)) == {"E2", "E3"}


def test_an_exception_that_only_release_mode_needs_is_not_stale(tmp_path: Path) -> None:
    """This function checks that an exception for a finding only --release reports is no X1, and one no mode needs still is."""
    edits: Edits = dict(MID_BUMP) | {
        "CITATION.cff": [
            ('version: "1.2.0"', 'version: "1.3.0"'),
            ("2026-12-01", "2026-12-20"),
        ],
        "pyproject.toml": [
            ('version = "1.2.0"', 'version = "1.3.0"'),
            (
                "[tool.mypy]",
                '[[tool.wrapkit.layout.exceptions]]\nrule = "E3"\nreason = "dated ahead"\n\n[[tool.wrapkit.layout.exceptions]]\nrule = "K4"\nreason = "old"\n\n[tool.mypy]',
            ),
        ],
    }
    findings = run(tmp_path, edits)
    assert [finding.rule for finding in findings] == ["E2", "X1"]
    assert "K4" in findings[1].message
    assert rules(layout.check(tmp_path, git=False, release=True)) == {"E2", "X1"}


def test_version_ahead_with_nothing_unreleased(tmp_path: Path) -> None:
    """This function checks that a bumped version with an empty [Unreleased] is an error at once."""
    edits = {key: value for key, value in MID_BUMP.items() if key != "CHANGELOG.md"}
    findings = run(tmp_path, edits)
    assert [(finding.rule, finding.severity) for finding in findings] == [
        ("E2", "error")
    ]


def test_first_release_pending(tmp_path: Path) -> None:
    """This function checks that, before any release, [Unreleased] links to commits/main and the version is mid-bump."""
    changelog = f"""\
# Changelog

Based on [Keep a Changelog](https://keepachangelog.com).

## [Unreleased]

### Added

- Everything.

[Unreleased]: {REPO}/commits/main
"""
    findings = run(tmp_path, {"CHANGELOG.md": changelog})
    assert [(finding.rule, finding.severity) for finding in findings] == [
        ("E2", "warning")
    ]
    findings = run(
        tmp_path,
        {"CHANGELOG.md": changelog.replace("### Added\n\n- Everything.\n", "")},
    )
    assert [(finding.rule, finding.severity) for finding in findings] == [
        ("E2", "error")
    ]


def test_release_mode_needs_an_empty_unreleased(tmp_path: Path) -> None:
    """This function checks that --release fails while [Unreleased] holds entries the version does not cover."""
    edits: Edits = {
        "CHANGELOG.md": ("## [Unreleased]\n", "## [Unreleased]\n\n- Pending.\n")
    }
    assert run(tmp_path, edits) == []
    findings = layout.check(tmp_path, git=False, release=True)
    assert [(finding.rule, finding.message) for finding in findings] == [
        ("E2", "[Unreleased] must be empty for a release.")
    ]


def test_release_tag(tmp_path: Path) -> None:
    """This function checks that, with a tag, every stated version must equal it."""
    assert run(tmp_path, tag="v1.2.0") == []
    findings = layout.check(tmp_path, git=False, tag="1.3.0")
    assert sorted(finding.rule for finding in findings) == ["E1", "E1", "E1", "E2"]


def test_e3_needs_a_citation(tmp_path: Path) -> None:
    """This function checks that without CITATION.cff only A1 is reported, not E1 or E3."""
    assert rules(run(tmp_path, {"CITATION.cff": None})) == {"A1"}


def test_missing_init_is_b1_only(tmp_path: Path) -> None:
    """This function checks that without __init__.py, B1 (and C2) report it and E1 does not."""
    assert rules(run(tmp_path, {"src/example/__init__.py": None})) == {"B1", "C2"}


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def config(table: str) -> Edits:
    """
    This function appends a configuration table to the base pyproject.toml.

    Args:
        table (str): TOML text.

    Returns:
        Edits: The edit.
    """
    return {"pyproject.toml": BASE["pyproject.toml"] + "\n" + textwrap.dedent(table)}


def test_ignore_and_exceptions(tmp_path: Path) -> None:
    """This function checks that repository-wide ignores and per-path exceptions drop findings and stale ones warn (X1)."""
    edits = dict(
        config(
            """
            [tool.wrapkit.layout]
            ignore = ["a6", "F"]

            [[tool.wrapkit.layout.exceptions]]
            rule = "B6"
            paths = ["src/example/*.py"]
            reason = "constants only"

            [[tool.wrapkit.layout.exceptions]]
            rule = "C2"
            reason = "the tree shows the public modules"

            [[tool.wrapkit.layout.exceptions]]
            rule = "K4"
            reason = "no CLI output"

            [[tool.wrapkit.layout.exceptions]]
            rule = "b2"
            paths = ["src/example/client.py"]
            reason = "kept for compatibility"
            """
        )
    )
    edits |= {
        "tests/test_live.py": None,
        "src/example/helpers.py": "VALUE = 1\n",
        "CHANGELOG.md": ("### Fixed", "### Notes"),
        ".gitignore": "\n",
    }
    findings = run(tmp_path, edits)
    stale = [finding for finding in findings if finding.rule == "X1"]
    assert [finding.rule for finding in findings] == ["X1"]
    text = (tmp_path / "pyproject.toml").read_text(encoding="utf-8").splitlines()
    assert text[stale[0].line - 1] == "[[tool.wrapkit.layout.exceptions]]"
    assert "B2" in stale[0].message
    assert stale[0].line == max(
        i for i, line in enumerate(text, 1) if line.startswith("[[tool.wrapkit")
    )
    assert layout.check(tmp_path, git=False, ignore=["X1"]) == []
    assert layout.check(tmp_path, git=False, select=["B"]) == []
    assert rules(layout.check(tmp_path, git=False, select=["B2", "X1"])) == {"X1"}


def test_exception_matching_only_other_paths_is_stale(tmp_path: Path) -> None:
    """This function checks that an exception whose paths miss the finding keeps the finding and is stale itself."""
    edits = config(
        """
        [tool.wrapkit.layout]

        [[tool.wrapkit.layout.exceptions]]
        rule = "A4"
        paths = ["docs/*"]
        reason = "old pointer"
        """
    ) | {"CLAUDE.md": "pointer\n"}
    assert rules(run(tmp_path, edits)) == {"A4", "X1"}


def test_kind_tool(tmp_path: Path) -> None:
    """This function checks that a tool needs no client, publish workflow, py.typed, limit, limits section or API exclusions."""
    edits = config(
        """
        [tool.wrapkit.layout]
        kind = "tool"
        """
    ) | {
        "src/example/client.py": None,
        "src/example/py.typed": None,
        ".github/workflows/publish.yml": None,
        "tests/test_client.py": None,
        "README.md": [
            ("### Request limits\n", ""),
            (
                "  client.py        the client; the only module that sends requests\n",
                "",
            ),
            ("  test_client.py   tests of client.py\n", ""),
        ],
        "docs/api.rst": ("      logger,\n", ""),
    }
    assert run(tmp_path, edits) == []


def test_without_wrapkit(tmp_path: Path) -> None:
    """This function checks that with wrapkit = false the D rules, B7 and B8 are skipped."""
    edits: Edits = config(
        """
        [tool.wrapkit.layout]
        wrapkit = false
        pypi = false
        """
    ) | {
        "tests/conftest.py": "\n",
        "tests/test_client.py": "from wrapkit.http import _jitter\n",
        "AGENTS.md": (f"wrapkit{RANGE}", "wrapkit>=0.1,<0.2"),
    }
    edits["pyproject.toml"] = str(edits["pyproject.toml"]).replace(
        f'    "wrapkit{RANGE}",\n', ""
    )
    findings = run(tmp_path, edits)
    assert [(finding.rule, finding.message) for finding in findings] == [
        ("G2", "The 'PyPI' badge is not in the standard set."),
        ("G2", "The 'Downloads' badge is not in the standard set."),
    ]


def test_coverage_floor(tmp_path: Path) -> None:
    """This function checks that coverage-floor allows a lower fail_under, which must then equal it."""
    edits = config(
        """
        [tool.wrapkit.layout]
        coverage-floor = 90
        """
    )
    assert rules(run(tmp_path, edits)) == {"I2"}
    edits["pyproject.toml"] = str(edits["pyproject.toml"]).replace(
        "fail_under = 95", "fail_under = 90"
    )
    assert rules(run(tmp_path, edits)) == {"I3"}


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ("[tool.wrapkit]\nlayout = 1\n", "must be a table"),
        ("[tool.wrapkit.layout]\ncolour = 1\n", "unknown keys: colour"),
        ('[tool.wrapkit.layout]\nkind = "library"\n', "kind must be"),
        ("[tool.wrapkit.layout]\ncoverage-floor = true\n", "coverage-floor"),
        ("[tool.wrapkit.layout]\ncoverage-floor = 101\n", "coverage-floor"),
        ('[tool.wrapkit.layout]\ncoverage-floor = "90"\n', "coverage-floor"),
        ('[tool.wrapkit.layout]\npypi = "yes"\n', "pypi must be true or false"),
        ('[tool.wrapkit.layout]\nignore = "A6"\n', "ignore must be a list of strings"),
        ('[tool.wrapkit.layout]\nignore = ["Z9"]\n', "Unknown rule 'Z9'"),
        ("[tool.wrapkit.layout]\nexceptions = 1\n", "array of tables"),
        ("[tool.wrapkit.layout]\nexceptions = [1]\n", "must be a table"),
        ('[[tool.wrapkit.layout.exceptions]]\nrule = "B6"\n', "needs a `reason`"),
        (
            '[[tool.wrapkit.layout.exceptions]]\nrule = "B6"\nreason = " "\n',
            "needs a `reason`",
        ),
        (
            '[[tool.wrapkit.layout.exceptions]]\nrule = "Q1"\nreason = "x"\n',
            "needs a `rule`",
        ),
        (
            '[[tool.wrapkit.layout.exceptions]]\nrule = "B6"\nreason = "x"\npaths = "src"\n',
            "`paths` must be a list",
        ),
        (
            '[[tool.wrapkit.layout.exceptions]]\nrule = "B6"\nreason = "x"\nwhy = 1\n',
            "unknown keys: why",
        ),
    ],
)
def test_bad_configuration(tmp_path: Path, table: str, message: str) -> None:
    """This function checks that a bad [tool.wrapkit.layout] table is a configuration error (exit 2)."""
    build(tmp_path, config(table))
    with pytest.raises(layout.LayoutError, match=re.escape(message)):
        layout.check(tmp_path, git=False)
    assert layout.main(["check", str(tmp_path), "--no-git"]) == 2


@pytest.mark.parametrize(
    "pyproject",
    [
        None,
        "[project\n",
        '[project]\nname = "example-client"\n',
        '[tool.hatch.build.targets.wheel]\npackages = ["src/example"]\n',
        '[project]\nname = "x"\n[tool.hatch.build.targets.wheel]\npackages = ["example"]\n',
    ],
)
def test_not_a_wrapper_repository(tmp_path: Path, pyproject: str | None) -> None:
    """This function checks that without a wrapper's pyproject.toml the check cannot run."""
    build(tmp_path, {"pyproject.toml": pyproject})
    with pytest.raises(layout.LayoutError):
        layout.check(tmp_path, git=False)


def test_not_a_directory(tmp_path: Path) -> None:
    """This function checks that a path that is no directory is a usage error."""
    with pytest.raises(layout.LayoutError, match="is not a directory"):
        layout.check(tmp_path / "missing")


def test_git_problems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """This function checks that outside a git repository, or without git, the check asks for --no-git."""
    build(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(layout.LayoutError, match="not in a git repository"):
        layout.check(tmp_path)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(layout.LayoutError, match="git is not on PATH"):
        layout.check(tmp_path)


def test_unknown_selection(tmp_path: Path) -> None:
    """This function checks that --select and --ignore accept only rule IDs and group letters."""
    build(tmp_path)
    with pytest.raises(layout.LayoutError, match="Unknown rule 'K1' in --select"):
        layout.check(tmp_path, git=False, select=["K1"])
    with pytest.raises(layout.LayoutError, match="--ignore"):
        layout.check(tmp_path, git=False, ignore=["AB"])


# --------------------------------------------------------------------------- #
# Shapes the parsers meet in real repositories
# --------------------------------------------------------------------------- #


def test_shared_ci_workflow(tmp_path: Path) -> None:
    """This function checks that a ci.yml that calls wrapper-ci.yml runs every gate tool, on the versions it passes."""
    ci = SHARED_CI + '\'["3.12", "3.13"]\'\n'
    edits: Edits = {
        ".github/workflows/ci.yml": ci,
        "pyproject.toml": (
            '    "Typing :: Typed",\n',
            '    "Programming Language :: Python :: 3.13",\n    "Typing :: Typed",\n',
        ),
    }
    assert run(tmp_path, edits) == []
    for value in (
        '>-\n        ["3.12", "3.13"]\n',
        '\'["3.12",\n        "3.13"]\'\n',
        '\n        \'["3.12", "3.13"]\'\n',
    ):
        edits[".github/workflows/ci.yml"] = SHARED_CI + value
        assert run(tmp_path, edits) == [], value
    edits = {
        ".github/workflows/ci.yml": ci.replace(
            '      python-versions: \'["3.12", "3.13"]\'\n',
            "      ty: false\n      interrogate: false\n",
        )
    }
    findings = run(tmp_path, edits)
    assert {(finding.rule, finding.path) for finding in findings} == {
        ("J1", ".github/workflows/ci.yml"),
        ("I4", ".github/workflows/ci.yml"),
        ("J2", "AGENTS.md"),
    }
    assert "interrogate" in next(
        finding.message for finding in findings if finding.rule == "J1"
    )


def test_ci_matrix_versions(tmp_path: Path) -> None:
    """This function checks that versions come from a matrix list, ignoring comments and action versions."""
    edits: Edits = {
        ".github/workflows/ci.yml": (
            '    env:\n      UV_PYTHON: "3.12"\n',
            '    strategy:\n      matrix:\n        python:\n          - "3.12"\n          - "3.13"  # also 3.14 one day\n',
        ),
        "pyproject.toml": (
            '    "Typing :: Typed",\n',
            '    "Programming Language :: Python :: 3.13",\n    "Typing :: Typed",\n',
        ),
    }
    assert run(tmp_path, edits) == []


def test_without_ci_workflow(tmp_path: Path) -> None:
    """This function checks that without ci.yml only A1 reports it."""
    assert rules(run(tmp_path, {".github/workflows/ci.yml": None})) == {"A1"}


def test_unparsable_files(tmp_path: Path) -> None:
    """This function checks that source that does not parse and a broken lock file are skipped, not fatal."""
    edits: Edits = {
        "src/example/helpers.py": "def broken(:\n",
        "src/example/cli.py": "def cli(:\n",
        "tests/test_helpers.py": "\n",
        "uv.lock": "[[package]\n",
        "docs/conf.py": "project = (\n",
        "README.md": [
            (
                "  exceptions.py    the errors\n",
                "  exceptions.py    the errors\n  helpers.py       broken\n",
            ),
            (
                "  test_exceptions.py",
                "  test_helpers.py  its tests\n  test_exceptions.py",
            ),
        ],
    }
    assert rules(run(tmp_path, edits)) == {"D2"}


def test_a_byte_order_mark_hides_no_violation(tmp_path: Path) -> None:
    """This function checks that a Python file saved with a byte-order mark is checked like any other."""
    cli = BASE["src/example/cli.py"].replace("-> None", "-> int")
    cli = cli.replace(
        "        pass", "        requests.post('https://api.example.org')"
    )
    plain = run(tmp_path, {"src/example/cli.py": cli})
    assert rules(plain) == {"B3", "B4"}
    assert run(tmp_path, {"src/example/cli.py": f"\ufeff{cli}"}) == plain


def test_automodule_page(tmp_path: Path) -> None:
    """This function checks which client classes an automodule page renders, and that its other exclusions are no H2."""
    excluded = f"   :exclude-members: Rows, {', '.join(client.SETTINGS_ATTRIBUTES)}\n"
    page = ".. automodule:: example.client\n   :members:\n   :inherited-members:\n"
    assert run(tmp_path, {"docs/api.rst": page + excluded}) == []
    findings = run(tmp_path, {"docs/api.rst": page})
    assert [(finding.rule, finding.line) for finding in findings] == [
        ("H1", 1),
        ("H2", 1),
    ]
    assert "example.client.ExampleClient renders" in findings[0].message
    for exports in ("__all__ =", "__all__: list[str] ="):
        exported = run(
            tmp_path,
            {
                "docs/api.rst": page.replace("example.client", "example"),
                "src/example/__init__.py": BASE["src/example/__init__.py"]
                + f'\n{exports} ["ExampleClient"]\n',
            },
        )
        assert rules(exported) == {"H1", "H2"}, exports
    for unrendered in (
        page.replace("example.client", "example.exceptions"),
        page.replace("   :members:\n", ""),
        page.replace(":members:\n", ":members: Helper\n", 1),
        page + "   :exclude-members: ExampleClient\n",
    ):
        assert run(tmp_path, {"docs/api.rst": unrendered}) == [], unrendered


def test_api_page_options(tmp_path: Path) -> None:
    """This function checks that classes without :members: render nothing and options end at a blank line."""
    api = "API\n===\n\n.. autoclass:: example.ExampleClient\n   :show-inheritance:\n\n   :members:\n"
    assert run(tmp_path, {"docs/api.rst": api}) == []


def test_readme_without_markers_skips_the_tree(tmp_path: Path) -> None:
    """This function checks that a README without the layout markers gets C1 but no C2, and no README is A1 alone."""
    bare = rules(run(tmp_path / "bare", {"README.md": "# example-client\n"}))
    assert bare >= {"C1", "G3", "K2"}
    assert "C2" not in bare
    assert rules(run(tmp_path / "none", {"README.md": None})) == {"A1"}


def test_other_files_absent(tmp_path: Path) -> None:
    """
    This function checks that absent files are reported once, under A1 or A2, not by every rule that reads them.

    The one exception is J2, which also fires for the missing AGENTS.md: there
    is no quality-gate block to compare with CI.
    """
    missing = [
        "AGENTS.md",
        "CHANGELOG.md",
        ".pre-commit-config.yaml",
        ".gitignore",
        "docs/conf.py",
        "docs/api.rst",
        ".github/dependabot.yml",
        ".github/workflows/publish.yml",
    ]
    findings = run(tmp_path, dict.fromkeys(missing))
    assert rules(findings) <= {"A1", "A2", "J2"}


def test_misc_parsers() -> None:
    """This function checks small helpers on edge cases."""
    assert layout._version("next") == ()
    assert layout._version("v1.2.3rc1") == (1, 2, 3)
    assert not layout._requirement_name("  ")
    assert layout._line_of(None, "x") == 1
    assert layout._tree_entries("no tree here") == {}
    assert layout._code_lines("# a\nkey: value  # note\n") == [(2, "key: value")]
    assert layout._run_commands(
        "steps:\n  - run: |\n      a\n      b\n  - run: c\n"
    ) == ["a\nb", "c"]
    # A key after the block, at the same indent, is not part of the command.
    assert layout._run_commands("- run: |\n    a\n  name: mypy\n") == ["a"]
    assert layout._escape("50%: a,b\n", prop=True) == "50%25%3A a%2Cb%0A"


def test_foreign_badges_without_a_github_repository(tmp_path: Path) -> None:
    """This function checks that without a GitHub repository URL only PyPI names are compared."""
    build(tmp_path)
    repo = layout._Repo(tmp_path, layout._walked_files(tmp_path))
    repo.repository = ""
    assert layout._foreign("https://github.com/example/other", repo) is None
    assert (
        layout._foreign("https://pypi.org/project/other/", repo)
        == "pypi.org/project/other"
    )


def test_toml_line(tmp_path: Path) -> None:
    """This function checks that keys are found in their table, a missing key gives the table and a missing table line 1."""
    build(tmp_path)
    repo = layout._Repo(tmp_path, layout._walked_files(tmp_path))
    lines = BASE["pyproject.toml"].splitlines()
    assert repo.toml_line("tool.mypy", "strict") == lines.index("strict = true") + 1
    assert repo.toml_line("tool.mypy", "missing") == lines.index("[tool.mypy]") + 1
    assert repo.toml_line("tool.absent") == 1
    assert repo.text("absent.md") is None
    assert repo.module("absent.py") is None


# --------------------------------------------------------------------------- #
# The command line
# --------------------------------------------------------------------------- #

#: The repository without its live test (A6, a warning).
NO_LIVE: Edits = {
    "tests/test_live.py": None,
    "README.md": ("  test_live.py     live checks, deselected\n", ""),
}


def test_cli_text_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that text output is one ruff-style line per finding and a count, and warnings pass unless --strict."""
    build(tmp_path, NO_LIVE | {"CLAUDE.md": "x\n"})
    assert layout.main(["check", str(tmp_path), "--no-git"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "CLAUDE.md:1:1: A4 error CLAUDE.md must hold only `@AGENTS.md`.",
        "tests/test_live.py:1:1: A6 warning tests/test_live.py is missing.",
        "Found 1 error(s) and 1 warning(s).",
    ]
    assert layout.main(["check", str(tmp_path), "--no-git", "--ignore", "A4,I9"]) == 0
    assert (
        layout.main(["check", str(tmp_path), "--no-git", "--ignore", "A4", "--strict"])
        == 1
    )
    capsys.readouterr()
    assert (
        layout.main(
            ["check", str(tmp_path), "--no-git", "--select", "B", "--select", "C"]
        )
        == 0
    )
    assert capsys.readouterr().out == "All layout checks passed.\n"


@pytest.mark.parametrize(
    ("encoding", "heading"),
    [
        ("cp1252", "Fix\xe9 \\U0001f41b \\u0142"),
        ("utf-8", "Fix\xe9 \U0001f41b \u0142"),
    ],
)
def test_cli_output_in_the_encoding_of_the_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str, heading: str
) -> None:
    """This function checks that a character the output's encoding lacks (a redirected stdout on Windows is cp1252) is escaped, the rest unchanged."""
    build(tmp_path, {"CHANGELOG.md": ("### Fixed", "### Fix\xe9 \U0001f41b \u0142")})
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    monkeypatch.setattr(sys, "stdout", stream)
    assert layout.main(["check", str(tmp_path), "--no-git"]) == 0
    stream.flush()
    lines = raw.getvalue().decode(encoding).splitlines()
    assert lines[0].startswith(f"CHANGELOG.md:15:1: F3 warning ### {heading} is not a")
    assert lines[1] == "Found 0 error(s) and 1 warning(s)."
    assert (stream.encoding, stream.errors) == (encoding, "strict")


def test_cli_json_and_github_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that JSON gives the findings and counts and github gives workflow annotations."""
    build(tmp_path, NO_LIVE)
    assert layout.main(["check", str(tmp_path), "--no-git", "--format", "json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["errors"] == 0
    assert body["warnings"] == 1
    assert body["findings"][0] == {
        "path": "tests/test_live.py",
        "line": 1,
        "rule": "A6",
        "severity": "warning",
        "message": "tests/test_live.py is missing.",
        "column": 1,
    }
    assert layout.main(["check", str(tmp_path), "--no-git", "--format", "github"]) == 0
    assert (
        capsys.readouterr().out.splitlines()[0]
        == "::warning file=tests/test_live.py,line=1,col=1,title=A6::tests/test_live.py is missing."
    )


def test_cli_release(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that --release takes an optional tag."""
    build(tmp_path)
    assert layout.main(["check", str(tmp_path), "--no-git", "--release"]) == 0
    assert layout.main(["check", str(tmp_path), "--no-git", "--release", "v1.2.0"]) == 0
    assert layout.main(["check", str(tmp_path), "--no-git", "--release", "v2.0.0"]) == 1
    assert "release tag v2.0.0" in capsys.readouterr().out


def test_cli_rules(capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that --list-rules lists every rule and --explain shows one."""
    assert layout.main(["--list-rules"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(layout.RULES)
    assert listed[0].startswith("A1   error ")
    assert layout.main(["--explain", "e2"]) == 0
    assert capsys.readouterr().out.startswith("E2 (error/warning): ")
    assert layout.main(["--explain", "Z1"]) == 2
    assert "unknown rule" in capsys.readouterr().err


def test_cli_usage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that no command, a bad option or a missing directory exit 2 and --help exits 0."""
    assert layout.main([]) == 2
    assert "give the check command" in capsys.readouterr().err
    assert layout.main(["check", "--format", "xml"]) == 2
    assert layout.main(["--help"]) == 0
    assert layout.main(["check", str(tmp_path / "missing")]) == 2
    assert "is not a directory" in capsys.readouterr().err


def test_python_m(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that running python -m wrapkit.layout calls main() and exits with its code."""
    build(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["wrapkit.layout", "check", str(tmp_path), "--no-git"]
    )
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore", RuntimeWarning
        )  # the module is already imported
        with pytest.raises(SystemExit) as raised:
            runpy.run_module("wrapkit.layout", run_name="__main__")
    assert raised.value.code == 0
    assert capsys.readouterr().out == "All layout checks passed.\n"


def test_git_never_runs_the_repositorys_fsmonitor(tmp_path: Path) -> None:
    """This function checks that a core.fsmonitor command in the checked repository's own config is not run."""
    build(tmp_path)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "config", "core.fsmonitor", "echo ran > fsmonitor-ran.txt; false")
    layout.check(tmp_path)
    assert not (tmp_path / "fsmonitor-ran.txt").exists()
