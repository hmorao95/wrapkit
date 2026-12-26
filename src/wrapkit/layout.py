"""
This module checks that a wrapper repository follows the shared layout.

The wrappers share one layout (see "Wrapper layout" in the README), and it
drifts: ranges stated in the docs fall behind ``pyproject.toml``,
``:exclude-members:`` lines miss new settings, CHANGELOG links go stale.
This module checks a repository against the rules in :data:`RULES`::

    python -m wrapkit.layout check [PATH]

``PATH`` defaults to the current directory. The files checked are those
``git ls-files`` lists (so untracked build output is never read);
``--no-git`` walks the tree instead. The checked package is never imported:
its source is parsed with :mod:`ast`.

Options:

* ``--select RULE[,RULE...]`` / ``--ignore RULE[,RULE...]``: rule IDs, or a
  letter for a whole group (``F``);
* ``--strict``: warnings fail too;
* ``--release [VERSION]``: release mode (E2 and E3 strict, ``[Unreleased]``
  empty, and with a tag such as ``v1.2.3`` every version must equal it);
* ``--format text|json|github``: ruff-style lines, a JSON object, or GitHub
  Actions annotations;
* ``--no-git``;
* ``--list-rules`` and ``--explain RULE``.

Exit codes: 0 when there is no error (warnings are printed), 1 for errors
(or warnings under ``--strict``), 2 for a usage or configuration problem,
for example a bad option or no ``check`` command, a ``PATH`` that is not a
directory, git missing or ``PATH`` outside a git repository (without
``--no-git``), not a wrapper repository, a bad ``[tool.wrapkit.layout]``
table, an unknown rule or an exception without a ``reason``.

A repository configures the checker in its ``pyproject.toml``; the keys are
in :data:`CONFIG_KEYS`::

    [tool.wrapkit.layout]
    ignore = ["A6"]
    kind = "tool"

    [[tool.wrapkit.layout.exceptions]]
    rule = "B6"
    paths = ["src/example/compat.py"]
    reason = "compatibility shim; re-exports only"

An exception that no longer matches any finding, with or without
``--release``, is reported (rule X1), so it does not outlive its reason.

:func:`check` runs the rules from Python and returns the
:class:`Finding` objects; :func:`main` is the command line.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import argparse  # For the command-line parser
import ast  # For parsing the checked package's source without importing it
import builtins  # For the names of the built-in exception classes
import dataclasses  # For the rule, finding, badge and configuration records
import fnmatch  # For matching an exception's paths against a finding
import json  # For the JSON output format
import math  # For comparing the stated coverage floor with fail_under
import os  # For walking the tree and path-like arguments
import re  # For the patterns that read the docs, workflows and CHANGELOG
import shutil  # For finding the git executable
import string  # For the digits stripped from a rule ID
import subprocess  # For running git ls-files  # ruff: ignore[suspicious-subprocess-import] - runs git ls-files only
import sys  # For writing to stdout and stderr
import tomllib  # For reading pyproject.toml and uv.lock
from pathlib import Path  # For the repository's paths
from typing import TYPE_CHECKING, Any, Literal  # For type hints and the Severity type

import wrapkit  # For the running wrapkit's version
from wrapkit.client import SETTINGS_ATTRIBUTES  # For the settings the API page excludes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence  # For type hints

__all__ = [
    "CONFIG_KEYS",
    "RULES",
    "STANDARD_BADGES",
    "Badge",
    "ConfigKey",
    "Finding",
    "LayoutError",
    "Rule",
    "check",
    "main",
    "reference_markdown",
]

#: How serious a finding is: an error fails the check, a warning only under
#: ``--strict``.
type Severity = Literal["error", "warning"]


class LayoutError(Exception):
    """This class is a usage or configuration problem: the check cannot run (exit code 2)."""


@dataclasses.dataclass(frozen=True)
class Rule:
    """
    This class holds one layout rule.

    Attributes:
        id (str): The rule's ID, a group letter and a number (``"F4"``).
        severity (Severity): The severity of its findings (the usual one,
            for a rule marked ``mixed``).
        summary (str): What the rule checks, in one sentence.
        mixed (bool): Some of its findings have the other severity (the
            summary says which).
    """

    id: str
    severity: Severity
    summary: str
    mixed: bool = False


@dataclasses.dataclass(frozen=True, order=True)
class Finding:
    """
    This class records one place where a repository departs from the layout.

    Attributes:
        path (str): The file, relative to the repository, with ``/``.
        line (int): The line, from 1 (1 for a file-wide finding).
        rule (str): The rule's ID.
        severity (Severity): ``"error"`` or ``"warning"``.
        message (str): What is wrong, and where it can be fixed.
        column (int): The column, from 1.
    """

    path: str
    line: int
    rule: str
    severity: Severity
    message: str
    column: int = 1


@dataclasses.dataclass(frozen=True)
class Badge:
    """
    This class describes one README badge of the standard set.

    Attributes:
        label (str): The image's alt text.
        target (str): A regular expression the badge's link must match in
            full (case-insensitive), where ``{repository}`` stands for the
            ``[project.urls] Repository`` URL and ``{dist}`` for the
            distribution name.
        pypi (bool): Whether the badge shows the PyPI release, so that a
            repository with ``pypi = false`` leaves it out.
    """

    label: str
    target: str
    pypi: bool = False


#: The README badges every wrapper shows, in order, taken from wrapkit's own
#: README (a test keeps them in step).
STANDARD_BADGES: tuple[Badge, ...] = (
    Badge("PyPI", r"https://pypi\.org/project/{dist}/?", pypi=True),
    Badge("Downloads", r"https://pepy\.tech/projects?/{dist}/?", pypi=True),
    Badge("GitHub release", r"{repository}/releases(?:/latest)?/?"),
    Badge("CI", r"{repository}/actions/workflows/ci\.yml"),
    Badge("Docs", r"{repository}/actions/workflows/docs\.yml"),
    Badge("Python", r"https://www\.python\.org/downloads/?"),
    Badge("uv", r"https://github\.com/astral-sh/uv"),
    Badge("Ruff", r"https://github\.com/astral-sh/ruff"),
    Badge("Checked with mypy", r"https://mypy-lang\.org/?"),
    Badge("pre-commit", r"https://github\.com/pre-commit/pre-commit"),
    Badge("zizmor", r"https://zizmor\.sh/?"),
    Badge("Keep a Changelog", r"https://keepachangelog\.com/?"),
    Badge("License: MIT", r"https://opensource\.org/licenses?/mit/?"),
)


def _rules(*rows: tuple[str, str, str]) -> dict[str, Rule]:
    """
    This function builds the rule table from compact rows.

    Args:
        *rows (tuple[str, str, str]): ``(id, severity, summary)``, with the
            severity ``"E"``, ``"W"``, or ``"E/W"`` / ``"W/E"`` for a mixed
            rule (the usual severity first).

    Returns:
        dict[str, Rule]: The rules by ID, in order.
    """
    table: dict[str, Rule] = {}
    for rule_id, code, summary in rows:
        severity: Severity = "error" if code.startswith("E") else "warning"
        table[rule_id] = Rule(rule_id, severity, summary, mixed="/" in code)
    return table


#: Every rule, by ID, in order. "pkg" is the package named in
#: ``[tool.hatch.build.targets.wheel] packages``.
RULES: Mapping[str, Rule] = _rules(
    (
        "A1",
        "E",
        (
            "AGENTS.md, CLAUDE.md, LICENSE, README.md, CHANGELOG.md, CITATION.cff, "
            ".pre-commit-config.yaml, .editorconfig, .gitattributes, .gitignore, "
            ".python-version, uv.lock, .github/workflows/ci.yml and docs.yml, "
            "docs/conf.py, docs/index.md, docs/api.rst and docs/changelog.md exist."
        ),
    ),
    (
        "A2",
        "E",
        (
            ".github/dependabot.yml, .github/PULL_REQUEST_TEMPLATE.md, "
            ".github/workflows/publish.yml and `src/<pkg>/py.typed` exist (a tool needs "
            "neither publish.yml nor py.typed)."
        ),
    ),
    ("A3", "W", "docs/installation.md and docs/usage.md exist."),
    ("A4", "E", "CLAUDE.md is exactly `@AGENTS.md` (a trailing newline allowed)."),
    ("A5", "E", "If tests/fixtures/ exists, it has NOTICE.md."),
    ("A6", "W", "tests/test_live.py exists."),
    ("A7", "E", "Dependabot covers the `uv` and `github-actions` ecosystems."),
    (
        "B1",
        "E",
        (
            "`src/<pkg>/` has `__init__.py`, `__main__.py`, `cli.py` and `client.py` (a tool"
            " needs no `client.py`)."
        ),
    ),
    ("B2", "E", "Exception classes are defined only in `exceptions.py`."),
    (
        "B3",
        "E",
        (
            "`[project.scripts]` targets `<pkg>.cli:cli`, and `cli()` is annotated `-> "
            "None`."
        ),
    ),
    (
        "B4",
        "E",
        (
            "No HTTP calls outside `client.py` (`requests.<verb>(` or "
            "`httpx.<verb>(`, `Session(`, `httpx.Client(`, `httpx.AsyncClient(`, "
            "`urlopen(`)."
        ),
    ),
    ("B5", "E", "`client.py` never imports `cli`."),
    (
        "B6",
        "W",
        (
            "Each `src/<pkg>/<module>.py` (modules whose name starts with `_` are "
            "exempt) has a `tests/test_<module>.py`."
        ),
    ),
    (
        "B7",
        "W",
        (
            "No private wrapkit names (`wrapkit._module`, "
            "`wrapkit.<module>._private`) in src/ or tests/ (use `wrapkit.testing`)."
        ),
    ),
    ("B8", "W", '`tests/conftest.py` sets `pytest_plugins = ["wrapkit.testing"]`.'),
    (
        "C1",
        "E",
        (
            "The README has the `<!-- docs-layout-start -->` and `<!-- docs-layout-end "
            "-->` markers, and docs/layout.md includes that section."
        ),
    ),
    (
        "C2",
        "E",
        (
            "The file tree in that section lists exactly the tracked `src/<pkg>/*.py` and "
            "`tests/*.py`."
        ),
    ),
    (
        "D1",
        "E",
        (
            "The wrapkit dependency is a minor range `wrapkit>=X.Y,<X.(Y+1)`, not a URL. "
            "Its floor may name a patch release: `wrapkit>=X.Y.Z,<X.(Y+1)`."
        ),
    ),
    ("D2", "E", "uv.lock resolves wrapkit inside that range."),
    (
        "D3",
        "E",
        (
            "Every range stated on a line that mentions wrapkit in AGENTS.md, CLAUDE.md, "
            "README.md, CONTRIBUTING.md or docs/ equals the pyproject range."
        ),
    ),
    (
        "D4",
        "W",
        (
            "The range includes the running wrapkit's version (the checker is not newer "
            "than the repository's pin)."
        ),
    ),
    (
        "E1",
        "E",
        (
            "The pyproject `version`, `__version__` (a string literal in `__init__.py`) "
            "and the CITATION `version` agree."
        ),
    ),
    (
        "E2",
        "E/W",
        (
            "The newest released CHANGELOG section is the pyproject version. A version "
            "bumped ahead while `[Unreleased]` still has entries is a warning (an error "
            "under `--release`)."
        ),
    ),
    (
        "E3",
        "E",
        (
            "CITATION `date-released` equals the newest CHANGELOG section's date "
            "(mid-bump, as in E2's warning, only under `--release`)."
        ),
    ),
    (
        "E4",
        "W",
        "publish.yml checks that the tag, pyproject, `__version__` and CITATION agree.",
    ),
    (
        "F1",
        "E",
        (
            "CHANGELOG has `# Changelog`, a Keep a Changelog reference and `## "
            "[Unreleased]`."
        ),
    ),
    (
        "F2",
        "E",
        (
            "Release headings are exactly `## [X.Y.Z] - YYYY-MM-DD`, newest first, without"
            " duplicates."
        ),
    ),
    (
        "F3",
        "W",
        (
            "`###` headings are only Added, Changed, Deprecated, Removed, Fixed and "
            "Security."
        ),
    ),
    (
        "F4",
        "E",
        (
            "`[Unreleased]:` links to `<repo>/compare/v<newest>...HEAD` "
            "(`<repo>/commits/main` before any release)."
        ),
    ),
    (
        "F5",
        "W",
        (
            "Each version has a link, `<repo>/compare/v<previous>...v<version>`, and the "
            "oldest `<repo>/releases/tag/v<version>`."
        ),
    ),
    (
        "F6",
        "E",
        (
            "Version links start with `[project.urls] Repository`; no link definition is "
            "left unused."
        ),
    ),
    ("G1", "E", "No badge points at another repository, PyPI project or Pages site."),
    (
        "G2",
        "W",
        (
            "The README badges are the standard set (`STANDARD_BADGES`): none missing, "
            "extra, out of order or mislabelled."
        ),
    ),
    ("G3", "W", "The README has the PyPI badge (unless `pypi = false`)."),
    (
        "H1",
        "E",
        (
            "docs/api.rst renders no settings attribute of a `BaseClient` or "
            "`AsyncBaseClient` subclass (with `:inherited-members:` every name in "
            "`SETTINGS_ATTRIBUTES` is excluded; without it, every one the class body "
            "assigns)."
        ),
    ),
    (
        "H2",
        "W",
        (
            "The client's `:exclude-members:` line is the recommended one (the "
            "`wrapkit.client` module docstring)."
        ),
    ),
    (
        "I1",
        "E",
        (
            'pyproject: `requires-python = ">=3.12"`; ruff `target-version = "py312"` and '
            "`line-length = 88`; mypy `strict = true`; interrogate `fail-under = 95`; "
            "`[tool.codespell]`, `[tool.coverage.report]` and `[tool.pytest.ini_options]`;"
            " `default-groups` with `dev` and `typing`; a `docs` group; ruff, mypy, "
            "codespell, deptry, interrogate, coverage, pytest and pytest-cov in the `dev` "
            "group."
        ),
    ),
    (
        "I2",
        "E",
        (
            "Coverage `fail_under` is at least 95, or equals `coverage-floor` when that is"
            " set."
        ),
    ),
    (
        "I3",
        "E",
        "A coverage floor stated in AGENTS.md (`coverage >= N%`) equals `fail_under`.",
    ),
    ("I4", "W", "`ty` is in a dependency group and CI runs it."),
    ("I5", "W", "`[tool.deptry]` is present."),
    ("I6", "W", '`license = "MIT"` (SPDX) with `license-files = ["LICENSE"]`.'),
    ("I7", "W", "`[project.urls]` has Homepage, Repository, Changelog and Issues."),
    (
        "I8",
        "E/W",
        (
            "Every `Programming Language :: Python :: 3.N` classifier names a version CI "
            "tests; a missing `Typing :: Typed` classifier is a warning."
        ),
    ),
    ("I9", "E", "If tests/test_live.py exists, pytest `addopts` deselects `live`."),
    ("I10", "W", "`[tool.mypy] python_version` is set."),
    (
        "I11",
        "W",
        (
            "The distribution name is the repository name (from `[project.urls] "
            "Repository`)."
        ),
    ),
    (
        "J1",
        "E",
        (
            "CI runs ruff check, ruff format --check, codespell, deptry, interrogate, mypy"
            " and pytest (itself, or through wrapkit's `wrapper-ci.yml`)."
        ),
    ),
    ("J2", "E", "The tools in AGENTS.md's quality-gate block are the tools CI runs."),
    (
        "J3",
        "W",
        (
            "Every Python version CI tests has a `Programming Language :: Python :: 3.N` "
            "classifier (I8 checks the other direction)."
        ),
    ),
    (
        "J4",
        "E",
        (
            "Every workflow pins each `uses:` to a 40-hex commit SHA and sets "
            "`permissions:`; every checkout sets `persist-credentials: false`."
        ),
    ),
    (
        "J5",
        "E",
        (
            "pre-commit has ruff, ruff-format, codespell, mypy, validate-pyproject, "
            "uv-lock, zizmor, actionlint and check-github-workflows, each `rev` a 40-hex "
            "SHA."
        ),
    ),
    (
        "J6",
        "E",
        "The ruff and codespell hook versions (`# frozen: vX`) are those in uv.lock.",
    ),
    (
        "K2",
        "E",
        (
            "The README has the sections Command line, Logging, Request limits, "
            "Development, Citation and Data and terms (a tool needs no Request limits)."
        ),
    ),
    (
        "K3",
        "W",
        (
            "AGENTS.md has the sections What this is, Setup, Quality gate, Conventions, "
            "Writing for human readers, Git and releases, Code review and Tests."
        ),
    ),
    ("K4", "W", "`.gitignore` ignores `outputs/`."),
    ("K5", "E", "`src/` defines a `RateLimit(...)` (not for a tool)."),
    (
        "K6",
        "E",
        (
            "docs/conf.py's `project`, `metadata.version(...)` and `github_url` agree with"
            " pyproject."
        ),
    ),
    (
        "X1",
        "W",
        (
            "Every `[[tool.wrapkit.layout.exceptions]]` entry still matches a finding, of "
            "this run or of `--release`."
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class ConfigKey:
    """
    This class describes one key of the ``[tool.wrapkit.layout]`` table.

    Attributes:
        name (str): The key.
        default (str): Its default, as TOML.
        meaning (str): What it does.
    """

    name: str
    default: str
    meaning: str


#: The keys of ``[tool.wrapkit.layout]`` in the checked repository's
#: ``pyproject.toml``.
CONFIG_KEYS: tuple[ConfigKey, ...] = (
    ConfigKey("ignore", "[]", "Rule IDs (or group letters) ignored repository-wide."),
    ConfigKey(
        "kind",
        '"wrapper"',
        (
            '`"tool"` for a package without a client: skips `client.py`, publish.yml, '
            "py.typed, the Request limits section, K5, H1 and H2."
        ),
    ),
    ConfigKey(
        "wrapkit",
        "true",
        (
            "`false` for a repository that shares the layout without depending on wrapkit:"
            " skips the D rules, B7 and B8."
        ),
    ),
    ConfigKey("pypi", "true", "Whether the README needs the PyPI badge (G3)."),
    ConfigKey(
        "coverage-floor",
        "(none)",
        (
            "A coverage floor below 95 for this repository; must equal "
            "`[tool.coverage.report] fail_under` (I2)."
        ),
    ),
    ConfigKey(
        "exceptions",
        "[]",
        (
            "`[[tool.wrapkit.layout.exceptions]]` tables: `rule` (one rule ID, not a "
            "group letter), optional `paths` (glob patterns; every path when absent) "
            "and a required `reason`."
        ),
    ),
)

# --------------------------------------------------------------------------- #
# Constants of the rules
# --------------------------------------------------------------------------- #

_A1_FILES = (
    "AGENTS.md",
    "CLAUDE.md",
    "LICENSE",
    "README.md",
    "CHANGELOG.md",
    "CITATION.cff",
    ".pre-commit-config.yaml",
    ".editorconfig",
    ".gitattributes",
    ".gitignore",
    ".python-version",
    "uv.lock",
    ".github/workflows/ci.yml",
    ".github/workflows/docs.yml",
    "docs/conf.py",
    "docs/index.md",
    "docs/api.rst",
    "docs/changelog.md",
)

_CHANGELOG_TYPES = frozenset(
    {"Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"}
)

_README_SECTIONS = (
    "Command line",
    "Logging",
    "Request limits",
    "Development",
    "Citation",
    "Data and terms",
)

_AGENTS_SECTIONS = (
    "What this is",
    "Setup",
    "Quality gate",
    "Conventions",
    "Writing for human readers",
    "Git and releases",
    "Code review",
    "Tests",
)

_DEV_TOOLS = (
    "ruff",
    "mypy",
    "codespell",
    "deptry",
    "interrogate",
    "coverage",
    "pytest",
    "pytest-cov",
)

_HOOKS = (
    "ruff-format",
    "codespell",
    "mypy",
    "validate-pyproject",
    "uv-lock",
    "zizmor",
    "actionlint",
    "check-github-workflows",
)

#: Gate tools and how to spot each in a shell command.
_GATE_TOOLS: dict[str, re.Pattern[str]] = {
    "ruff check": re.compile(r"\bruff\s+check\b"),
    "ruff format --check": re.compile(r"\bruff\s+format\b.*--check\b"),
    "codespell": re.compile(r"\bcodespell\b"),
    "deptry": re.compile(r"\bdeptry\b"),
    "interrogate": re.compile(r"\binterrogate\b"),
    "mypy": re.compile(r"\bmypy\b"),
    "ty": re.compile(r"\bty\s+check\b"),
    "pytest": re.compile(r"\bpytest\b"),
}

#: The tools J1 requires in CI (ty is I4's concern).
_CI_REQUIRED = tuple(tool for tool in _GATE_TOOLS if tool != "ty")

_SHARED_CI = re.compile(r"/\.github/workflows/wrapper-ci\.ya?ml@")
_SHARED_CI_VERSIONS = ("3.12",)
#: A YAML ``false``, or the string ``"false"``, which an action's input takes as well.
_FALSE = re.compile(r"[\"']?false\b", re.IGNORECASE)

_SHA = re.compile(r"[0-9a-f]{40}")
_PY_VERSION = re.compile(r"(?<![\w.])3\.(\d{1,2})(?![\w.])")
#: A requirement on another package (``pandas>=2.2,<3.0``), whose numbers are
#: not Python versions.
_REQUIREMENT = re.compile(
    r"(?<![\w.-])(?![\w.-]*python)[a-z][\w.-]*(?:\[[^\]]*\])?"
    r"(?:\s*,?\s*(?:[<>=!~]=|[<>])\s*\d[\w.*]*)+",
    re.IGNORECASE,
)
_RANGE = re.compile(r">=\s*\d+(?:\.\d+)+\s*,\s*<\s*\d+(?:\.\d+)+")
_LINK_DEF = re.compile(r"^\[([^\]]+)\]:\s*(\S+)")
_RELEASE = re.compile(r"^## \[(\d+\.\d+\.\d+)\]")
_RELEASE_EXACT = re.compile(r"^## \[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})$")
_BADGE = re.compile(
    r"\[!\[(?P<label>[^\]]*)\]\((?P<image>[^)\s]+)\)\]\((?P<target>[^)\s]+)\)"
    r"|!\[(?P<bare>[^\]]*)\]\((?P<alone>[^)\s]+)\)"
)
_LAYOUT_START = "<!-- docs-layout-start -->"
_LAYOUT_END = "<!-- docs-layout-end -->"

_HTTP_VERBS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "request", "stream"}
)
_HTTP_NAMES = frozenset({"Session", "urlopen"})

_EXCEPTIONS = frozenset(
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
)
_EXCEPTION_SUFFIXES = ("Error", "Exception", "Warning")

_CLIENT_BASES = frozenset({"BaseClient", "AsyncBaseClient"})

_SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        ".tox",
        ".nox",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "_build",
        "build",
        "dist",
    }
)

_DEFAULT_COVERAGE_FLOOR = 95
_MAX_PERCENT = 100

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class _Waiver:
    """
    This class holds one ``[[tool.wrapkit.layout.exceptions]]`` entry.

    Attributes:
        rule (str): The rule it waives.
        paths (tuple[str, ...]): Glob patterns of the paths it covers; empty
            for every path.
        index (int): Its position among the entries, from 0.
    """

    rule: str
    paths: tuple[str, ...]
    index: int

    def covers(self, finding: Finding) -> bool:
        """
        This method tells whether this entry waives a finding.

        Args:
            finding (Finding): A finding.

        Returns:
            bool: True when the rule matches and the path matches a pattern
            (or there are none).
        """
        if finding.rule != self.rule:
            return False
        return not self.paths or any(
            fnmatch.fnmatchcase(finding.path, pattern) for pattern in self.paths
        )


@dataclasses.dataclass(frozen=True)
class _Config:
    """
    This class holds the checked repository's ``[tool.wrapkit.layout]`` table, validated.

    Attributes:
        ignore (tuple[str, ...]): Rules ignored repository-wide.
        tool (bool): ``kind = "tool"``.
        wrapkit (bool): The repository depends on wrapkit.
        pypi (bool): The PyPI badge is required.
        coverage_floor (int | None): The repository's own coverage floor.
        waivers (tuple[_Waiver, ...]): The exceptions.
    """

    ignore: tuple[str, ...] = ()
    tool: bool = False
    wrapkit: bool = True
    pypi: bool = True
    coverage_floor: int | None = None
    waivers: tuple[_Waiver, ...] = ()


def _rule_ids(values: Iterable[str], where: str) -> tuple[str, ...]:
    """
    This function checks rule IDs or group letters.

    Args:
        values (Iterable[str]): IDs such as ``"F4"``, or letters such as ``"F"``.
        where (str): Where they come from, for the error message.

    Returns:
        tuple[str, ...]: The IDs, upper-cased.

    Raises:
        LayoutError: For an ID that names no rule.
    """
    ids = tuple(value.strip().upper() for value in values if value.strip())
    for rule_id in ids:
        if not any(
            known == rule_id or known.rstrip(string.digits) == rule_id
            for known in RULES
        ):
            msg = f"Unknown rule {rule_id!r} in {where}; see --list-rules."
            raise LayoutError(msg)
    return ids


def _string_list(value: object, where: str) -> list[str]:
    """
    This function checks that a configuration value is a list of strings.

    Args:
        value (object): The value read from TOML.
        where (str): The key, for the error message.

    Returns:
        list[str]: The strings.

    Raises:
        LayoutError: When it is something else.
    """
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        msg = f"{where} must be a list of strings."
        raise LayoutError(msg)
    return [str(item) for item in value]


def _waiver(entry: object, index: int) -> _Waiver:
    """
    This function reads one exception entry.

    Args:
        entry (object): The TOML table.
        index (int): Its position.

    Returns:
        _Waiver: The entry.

    Raises:
        LayoutError: For an entry that is not a table, a missing ``rule`` or
            ``reason``, a ``rule`` that is not a single rule ID (a group
            letter such as ``"F"`` is refused), an unknown rule or key, or
            bad ``paths``.
    """
    where = f"[[tool.wrapkit.layout.exceptions]] entry {index + 1}"
    if not isinstance(entry, dict):
        msg = f"{where} must be a table."
        raise LayoutError(msg)
    unknown = sorted(set(entry) - {"rule", "paths", "reason"})
    if unknown:
        msg = f"{where} has unknown keys: {', '.join(unknown)}."
        raise LayoutError(msg)
    rule = entry.get("rule")
    if not isinstance(rule, str) or rule.strip().upper() not in RULES:
        msg = f"{where} needs a `rule` naming one rule (got {rule!r})."
        raise LayoutError(msg)
    reason = entry.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        msg = f"{where} ({rule}) needs a `reason`."
        raise LayoutError(msg)
    paths = _string_list(entry.get("paths", []), f"{where} `paths`")
    return _Waiver(rule.strip().upper(), tuple(paths), index)


def _flag(table: Mapping[str, object], key: str, *, default: bool) -> bool:
    """
    This function reads a boolean key.

    Args:
        table (Mapping[str, object]): The configuration table.
        key (str): The key.
        default (bool): Its value when absent.

    Returns:
        bool: The value.

    Raises:
        LayoutError: When it is not a boolean.
    """
    value = table.get(key, default)
    if not isinstance(value, bool):
        msg = f"[tool.wrapkit.layout] {key} must be true or false."
        raise LayoutError(msg)
    return value


def _read_config(pyproject: Mapping[str, Any]) -> _Config:
    """
    This function reads and validates ``[tool.wrapkit.layout]``.

    Args:
        pyproject (Mapping[str, Any]): The parsed ``pyproject.toml``.

    Returns:
        _Config: The configuration (the defaults when there is no table).

    Raises:
        LayoutError: For anything the table may not hold.
    """
    table = _get(pyproject, "tool", "wrapkit", "layout")
    if table is None:
        return _Config()
    if not isinstance(table, dict):
        msg = "[tool.wrapkit.layout] must be a table."
        raise LayoutError(msg)
    unknown = sorted(set(table) - {key.name for key in CONFIG_KEYS})
    if unknown:
        msg = f"[tool.wrapkit.layout] has unknown keys: {', '.join(unknown)}."
        raise LayoutError(msg)
    kind = table.get("kind", "wrapper")
    if kind not in {"wrapper", "tool"}:
        msg = f'[tool.wrapkit.layout] kind must be "wrapper" or "tool", not {kind!r}.'
        raise LayoutError(msg)
    floor = table.get("coverage-floor")
    if floor is not None and (
        isinstance(floor, bool)
        or not isinstance(floor, int)
        or not 0 <= floor <= _MAX_PERCENT
    ):
        msg = (
            "[tool.wrapkit.layout] coverage-floor must be a whole number from 0 to 100."
        )
        raise LayoutError(msg)
    entries = table.get("exceptions", [])
    if not isinstance(entries, list):
        msg = "[tool.wrapkit.layout] exceptions must be an array of tables."
        raise LayoutError(msg)
    return _Config(
        ignore=_rule_ids(
            _string_list(table.get("ignore", []), "[tool.wrapkit.layout] ignore"),
            "[tool.wrapkit.layout] ignore",
        ),
        tool=kind == "tool",
        wrapkit=_flag(table, "wrapkit", default=True),
        pypi=_flag(table, "pypi", default=True),
        coverage_floor=floor,
        waivers=tuple(_waiver(entry, index) for index, entry in enumerate(entries)),
    )


# --------------------------------------------------------------------------- #
# The repository
# --------------------------------------------------------------------------- #


def _get(data: Mapping[str, Any], *keys: str) -> Any:  # ruff: ignore[any-type] - any TOML value
    """
    This function looks a nested key up in parsed TOML.

    Args:
        data (Mapping[str, Any]): A table.
        *keys (str): The path of keys.

    Returns:
        Any: The value, or ``None`` when a key is missing or a step is not a
        table.
    """
    value: Any = data
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _git_files(root: Path) -> list[str]:
    """
    This function lists the files git tracks under ``root``.

    Args:
        root (Path): The repository (or a directory in it).

    Returns:
        list[str]: Paths relative to ``root``, with ``/``, that exist on disk.

    Raises:
        LayoutError: When git is not on ``PATH`` or ``root`` is not in a
            repository.
    """
    git = shutil.which("git")
    if git is None:
        msg = "git is not on PATH; pass --no-git to walk the tree instead."
        raise LayoutError(msg)
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed arguments, no shell
        # core.fsmonitor names a command git runs to list changed files; a
        # repository's own .git/config (one unpacked from an archive, say)
        # could set it, so it is turned off for this call.
        [git, "-C", str(root), "-c", "core.fsmonitor=false", "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if done.returncode:
        msg = f"{root} is not in a git repository; pass --no-git to walk the tree instead."
        raise LayoutError(msg)
    names = done.stdout.decode("utf-8", "replace").split("\0")
    return [name for name in names if name and (root / name).is_file()]


def _walked_files(root: Path) -> list[str]:
    """
    This function lists the files under ``root``, leaving out caches, environments and builds.

    Args:
        root (Path): The repository.

    Returns:
        list[str]: Paths relative to ``root``, with ``/``.
    """
    found: list[str] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(
            name
            for name in dirs
            if name not in _SKIPPED_DIRS and not name.endswith(".egg-info")
        )
        base = Path(current).relative_to(root)
        found.extend((base / name).as_posix() for name in files)
    return found


class _Repo:
    """
    This class is the checked repository: its files, ``pyproject.toml`` and configuration.

    Attributes:
        root (Path): The repository's directory.
        files (tuple[str, ...]): Its files, relative, with ``/``, sorted.
        pyproject (dict[str, Any]): The parsed ``pyproject.toml``.
        project (dict[str, Any]): Its ``[project]`` table.
        pkg (str): The import package's name.
        config (_Config): ``[tool.wrapkit.layout]``.
        repository (str): ``[project.urls] Repository`` without a trailing
            ``/`` or ``.git``; empty when absent.
    """

    def __init__(self, root: Path, files: Iterable[str]) -> None:
        """
        This method reads the repository's ``pyproject.toml``.

        Args:
            root (Path): The repository's directory.
            files (Iterable[str]): Its files, relative, with ``/``.

        Raises:
            LayoutError: When it is not a wrapper repository (no readable
                ``pyproject.toml`` with a ``[project]`` name and a
                ``src/<pkg>`` wheel package) or the configuration is bad.
        """
        self.root = root
        self.files = tuple(sorted(files))
        self._fileset = frozenset(self.files)
        self._texts: dict[str, str | None] = {}
        text = self.text("pyproject.toml")
        if text is None:
            msg = f"{root} has no pyproject.toml: not a wrapper repository."
            raise LayoutError(msg)
        try:
            self.pyproject: dict[str, Any] = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            msg = f"pyproject.toml cannot be read: {exc}."
            raise LayoutError(msg) from exc
        project = self.pyproject.get("project")
        packages = _get(
            self.pyproject, "tool", "hatch", "build", "targets", "wheel", "packages"
        )
        pkg = packages[0] if isinstance(packages, list) and packages else ""
        if (
            not isinstance(project, dict)
            or not isinstance(project.get("name"), str)
            or not re.fullmatch(r"src/\w+", str(pkg))
        ):
            msg = (
                "Not a wrapper repository: pyproject.toml needs a [project] name and "
                '[tool.hatch.build.targets.wheel] packages = ["src/<pkg>"].'
            )
            raise LayoutError(msg)
        self.project: dict[str, Any] = project
        self.pkg = str(pkg).removeprefix("src/")
        self.config = _read_config(self.pyproject)
        url = _get(project, "urls", "Repository")
        self.repository = (
            str(url).rstrip("/").removesuffix(".git") if isinstance(url, str) else ""
        )

    @property
    def name(self) -> str:
        """
        This method returns the distribution name.

        Returns:
            str: ``[project] name``.
        """
        return str(self.project["name"])

    def has(self, path: str) -> bool:
        """
        This method tells whether a file is in the checked set.

        Args:
            path (str): Relative path, with ``/``.

        Returns:
            bool: True when it is.
        """
        return path in self._fileset

    def text(self, path: str) -> str | None:
        """
        This method reads a checked file, with its line endings normalised and without a byte-order mark.

        Args:
            path (str): Relative path, with ``/``.

        Returns:
            str | None: Its text, or ``None`` when it is not in the set.
        """
        if path not in self._texts:
            known = path in self._fileset
            self._texts[path] = (
                (self.root / path).read_text(encoding="utf-8-sig", errors="replace")
                if known
                else None
            )
        return self._texts[path]

    def module(self, path: str) -> ast.Module | None:
        """
        This method parses a checked Python file.

        Args:
            path (str): Relative path, with ``/``.

        Returns:
            ast.Module | None: The tree, or ``None`` when the file is absent
            or is not valid Python.
        """
        text = self.text(path)
        if text is None:
            return None
        try:
            return ast.parse(text, filename=path)
        except SyntaxError:
            return None

    def under(self, prefix: str, suffix: str = "") -> list[str]:
        """
        This method lists the checked files in a directory, at any depth.

        Args:
            prefix (str): The directory, ending with ``/``.
            suffix (str): Keep only names ending with it.

        Returns:
            list[str]: The paths, sorted.
        """
        return [
            path
            for path in self.files
            if path.startswith(prefix) and path.endswith(suffix)
        ]

    def toplevel(self, directory: str, suffix: str) -> list[str]:
        """
        This method lists the file names directly in a directory.

        Args:
            directory (str): The directory, ending with ``/``.
            suffix (str): Keep only names ending with it.

        Returns:
            list[str]: Base names, sorted.
        """
        return [
            path.removeprefix(directory)
            for path in self.under(directory, suffix)
            if "/" not in path.removeprefix(directory)
        ]

    def toml_line(self, table: str, key: str | None = None) -> int:
        """
        This method finds where a table, or a key in it, is in ``pyproject.toml``.

        Args:
            table (str): The dotted table name (``"tool.ruff"``).
            key (str | None): A key in it.

        Returns:
            int: The key's line, else the table header's, else 1.
        """
        lines = (self.text("pyproject.toml") or "").splitlines()
        header = re.compile(rf"^\[\[?\s*{re.escape(table)}\s*\]\]?\s*(#.*)?$")
        for index, line in enumerate(lines):
            if not header.match(line):
                continue
            if key is None:
                return index + 1
            wanted = re.compile(rf"^\s*[\"']?{re.escape(key)}[\"']?\s*=")
            for offset, inner in enumerate(lines[index + 1 :], start=index + 2):
                if inner.startswith("["):
                    break
                if wanted.match(inner):
                    return offset
            return index + 1
        return 1


def _line_of(text: str | None, pattern: str, flags: int = re.MULTILINE) -> int:
    """
    This function finds the first line where a pattern matches.

    Args:
        text (str | None): The text.
        pattern (str): A regular expression.
        flags (int): Its flags.

    Returns:
        int: The line, from 1; 1 when there is no match.
    """
    found = re.search(pattern, text or "", flags)
    return (text or "").count("\n", 0, found.start()) + 1 if found else 1


def _version(text: str) -> tuple[int, ...]:
    """
    This function reads the numeric release part of a version.

    Args:
        text (str): A version such as ``"0.8.1"`` or ``"v1.2"``.

    Returns:
        tuple[int, ...]: Its numbers (empty when there are none).
    """
    found = re.match(r"v?(\d+(?:\.\d+)*)", text.strip())
    return tuple(int(part) for part in found.group(1).split(".")) if found else ()


def _norm(name: str) -> str:
    """
    This function normalises a distribution name (PEP 503).

    Args:
        name (str): A name.

    Returns:
        str: Lower case, runs of ``-_.`` as one ``-``.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(requirement: str) -> str:
    """
    This function reads the distribution name of a requirement string.

    Args:
        requirement (str): Such as ``"wrapkit>=0.8,<0.9"``.

    Returns:
        str: The normalised name.
    """
    found = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return _norm(found.group(1)) if found else ""


def _code_lines(text: str) -> list[tuple[int, str]]:
    """
    This function numbers a YAML or shell file's lines, without comments.

    Args:
        text (str): The file.

    Returns:
        list[tuple[int, str]]: ``(line, text)`` pairs; whole-line comments
        dropped, and a `` #`` comment cut from the end of a line.
    """
    kept: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("#"):
            continue
        kept.append((number, re.sub(r"\s+#.*$", "", line)))
    return kept


def _yaml_values(lines: Sequence[tuple[int, str]], key: str) -> list[str]:
    """
    This function collects the values given to a key in a YAML file, at any depth.

    It reads a key on its own line and a key inside a mapping written on one
    line (``{key: value}``). The lines indented below a key belong to its
    value: a ``|`` or ``>`` block, or a value split over several lines.

    Args:
        lines (Sequence[tuple[int, str]]): The file's lines, from
            :func:`_code_lines`.
        key (str): The key, or a regular expression that matches it in full.

    Returns:
        list[str]: One value per occurrence, quotes kept. The lines of a
        ``|`` block are joined by newlines, the others by spaces.
    """
    name = rf"[\"']?{key}[\"']?:"
    block = re.compile(rf"(\s*(?:-\s+)*){name}(?:\s+(.*))?$")
    inline = re.compile(rf"[{{,]\s*{name}\s+(\"[^\"]*\"|'[^']*'|[^,}}]*)")
    values: list[str] = []
    for index, (_, line) in enumerate(lines):
        found = block.match(line)
        if found is None:
            values.extend(value.strip() for value in inline.findall(line))
            continue
        first = (found.group(2) or "").strip()
        parts = [] if first.startswith(("|", ">")) else [first]
        for _, inner in lines[index + 1 :]:
            if inner.strip() and len(inner) - len(inner.lstrip()) <= len(
                found.group(1)
            ):
                break
            parts.append(inner.strip())
        joint = "\n" if first.startswith("|") else " "
        values.append(joint.join(parts).strip())
    return values


def _without_fenced_code(text: str) -> str:
    """
    This function blanks the contents of a Markdown text's fenced code blocks, keeping the line numbers.

    Args:
        text (str): The Markdown text.

    Returns:
        str: The text; the fences themselves stay. A block in a list item
        ends with the item at the latest, and the contents of any other
        block that is never closed stay too.
    """
    lines = text.split("\n")
    kept: list[str] = []
    fence, depth, opened = "", 0, 0
    for line in lines:
        body = line.lstrip()
        indent = len(line) - len(body)
        if body and indent < depth:
            fence, depth = "", 0
        mark = re.match(r"(`{3,}|~{3,})([^`]*)$", body)
        if fence and not (
            mark and mark.group(1).startswith(fence) and not mark.group(2).strip()
        ):
            kept.append("")
            continue
        if fence:
            fence, depth = "", 0
        elif mark:
            fence, depth, opened = mark.group(1), indent, len(kept) + 1
        kept.append(line)
    return "\n".join(kept[:opened] + lines[opened:] if fence else kept)


# --------------------------------------------------------------------------- #
# Checking
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class _Context:
    """
    This class holds one run: the repository, the mode and the findings so far.

    Attributes:
        repo (_Repo): The repository.
        release (bool): Release mode.
        tag (str | None): The release tag, without a leading ``v``.
        findings (list[Finding]): What the rules found.
    """

    repo: _Repo
    release: bool = False
    tag: str | None = None
    findings: list[Finding] = dataclasses.field(default_factory=list)

    def add(
        self,
        rule: str,
        path: str,
        message: str,
        line: int = 1,
        severity: Severity | None = None,
    ) -> None:
        """
        This method records a finding.

        Args:
            rule (str): The rule's ID.
            path (str): The file.
            message (str): What is wrong.
            line (int): The line.
            severity (Severity | None): Overrides the rule's severity.
        """
        self.findings.append(
            Finding(path, line, rule, severity or RULES[rule].severity, message)
        )


def _check_files(ctx: _Context) -> None:
    """
    This function checks rules A1 to A7: the files every repository has.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    required = {
        "A1": list(_A1_FILES),
        "A2": [".github/dependabot.yml", ".github/PULL_REQUEST_TEMPLATE.md"],
        "A3": ["docs/installation.md", "docs/usage.md"],
        "A6": ["tests/test_live.py"],
    }
    if not repo.config.tool:
        required["A2"] += [".github/workflows/publish.yml", f"src/{repo.pkg}/py.typed"]
    for rule, paths in required.items():
        for path in paths:
            if not repo.has(path):
                ctx.add(rule, path, f"{path} is missing.")
    claude = repo.text("CLAUDE.md")
    if claude is not None and claude not in {"@AGENTS.md", "@AGENTS.md\n"}:
        ctx.add("A4", "CLAUDE.md", "CLAUDE.md must hold only `@AGENTS.md`.")
    if repo.under("tests/fixtures/") and not repo.has("tests/fixtures/NOTICE.md"):
        ctx.add(
            "A5",
            "tests/fixtures/NOTICE.md",
            "tests/fixtures/ has no NOTICE.md stating where its files come from.",
        )
    dependabot = repo.text(".github/dependabot.yml")
    ecosystems = {
        value.strip("\"', ")
        for value in _yaml_values(_code_lines(dependabot or ""), "package-ecosystem")
    }
    for ecosystem in ("uv", "github-actions"):
        if dependabot is not None and ecosystem not in ecosystems:
            ctx.add(
                "A7",
                ".github/dependabot.yml",
                f"Dependabot does not cover the {ecosystem!r} ecosystem.",
            )


def _module_value(tree: ast.Module | None, name: str) -> tuple[ast.expr, int] | None:
    """
    This function finds what a module gives a name at its top level, with or without a type annotation.

    Args:
        tree (ast.Module | None): The module.
        name (str): The name, such as ``"__version__"``.

    Returns:
        tuple[ast.expr, int] | None: The first value and its line, or
        ``None`` when there is none.
    """
    for node in tree.body if tree is not None else ():
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            return node.value, node.lineno
    return None


def _base_name(node: ast.expr) -> str:
    """
    This function names the class a base-class expression refers to.

    Args:
        node (ast.expr): A base in a ``class`` statement.

    Returns:
        str: The last name (``BaseClient`` for ``wrapkit.client.BaseClient``,
        ``Base`` for ``Base[T]``), or ``""``.
    """
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _classes(repo: _Repo) -> list[tuple[str, ast.ClassDef, set[str]]]:
    """
    This function lists the classes defined in the package.

    Args:
        repo (_Repo): The repository.

    Returns:
        list[tuple[str, ast.ClassDef, set[str]]]: ``(path, class, bases)``
        for each class, at any depth. ``bases`` holds the last names of its
        base classes; one imported under another name (``import BaseClient
        as Base``) is there under both.
    """
    found: list[tuple[str, ast.ClassDef, set[str]]] = []
    for path in repo.under(f"src/{repo.pkg}/", ".py"):
        nodes = list(ast.walk(repo.module(path) or ast.Module([], [])))
        imported = {
            alias.asname: alias.name
            for node in nodes
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if alias.asname
        }
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                bases = {_base_name(base) for base in node.bases}
                bases |= {imported[name] for name in bases if name in imported}
                found.append((path, node, bases))
    return found


def _subclasses(
    classes: Sequence[tuple[str, ast.ClassDef, set[str]]],
    roots: frozenset[str],
    *,
    suffixes: tuple[str, ...] = (),
) -> list[tuple[str, ast.ClassDef]]:
    """
    This function finds the classes that derive, in the package, from some root classes.

    Args:
        classes (Sequence[tuple[str, ast.ClassDef, set[str]]]): The
            package's classes, from :func:`_classes`.
        roots (frozenset[str]): Names of the root classes.
        suffixes (tuple[str, ...]): A base whose name ends with one of these
            also counts as a root.

    Returns:
        list[tuple[str, ast.ClassDef]]: The derived classes, one that takes
        the name of a root class among them.
    """
    known = set(roots)
    while True:
        derived = [
            (path, node)
            for path, node, bases in classes
            if any(
                name in known or (suffixes and name.endswith(suffixes))
                for name in bases
            )
        ]
        names = {node.name for _, node in derived}
        if names <= known:
            return derived
        known |= names


def _check_package(ctx: _Context) -> None:
    """
    This function checks rules B1 to B3: the package's modules, exceptions and console script.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    base = f"src/{repo.pkg}/"
    names = ["__init__.py", "__main__.py", "cli.py"] + (
        [] if repo.config.tool else ["client.py"]
    )
    for name in names:
        if not repo.has(base + name):
            ctx.add("B1", base + name, f"{base}{name} is missing.")
    for path, node in _subclasses(
        _classes(repo), _EXCEPTIONS, suffixes=_EXCEPTION_SUFFIXES
    ):
        if path != base + "exceptions.py" and not node.name.startswith("_"):
            ctx.add(
                "B2",
                path,
                f"Exception class {node.name} belongs in {base}exceptions.py.",
                node.lineno,
            )
    _check_script(ctx)


def _check_script(ctx: _Context) -> None:
    """
    This function checks rule B3: the console script targets ``<pkg>.cli:cli``, which returns None.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    target = f"{repo.pkg}.cli:cli"
    scripts = repo.project.get("scripts")
    if not isinstance(scripts, dict) or not scripts:
        ctx.add(
            "B3",
            "pyproject.toml",
            f"[project.scripts] is missing; add one targeting {target!r}.",
            repo.toml_line("project"),
        )
    else:
        for name, value in scripts.items():
            if str(value).replace(" ", "") != target:
                ctx.add(
                    "B3",
                    "pyproject.toml",
                    f"Script {name!r} targets {value!r}, not {target!r}.",
                    repo.toml_line("project.scripts", name),
                )
    path = f"src/{repo.pkg}/cli.py"
    tree = repo.module(path)
    if tree is None:
        return
    found = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "cli"
    ]
    if not found:
        ctx.add("B3", path, "cli.py defines no top-level cli() function.")
    elif not (
        isinstance(found[0].returns, ast.Constant) and found[0].returns.value is None
    ):
        ctx.add("B3", path, "cli() must be annotated `-> None`.", found[0].lineno)


def _http_call(node: ast.Call) -> str | None:
    """
    This function tells whether a call makes an HTTP request or opens a session.

    Args:
        node (ast.Call): A call.

    Returns:
        str | None: The callee's source (``requests.get``, without the
        arguments), or ``None`` when the call is not one.
    """
    func = node.func
    owner = (
        func.value.id
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
        else ""
    )
    name = _base_name(func)
    library_call = (owner in {"requests", "httpx"} and name in _HTTP_VERBS) or (
        owner == "httpx" and name in {"Client", "AsyncClient"}
    )
    return ast.unparse(func) if library_call or name in _HTTP_NAMES else None


def _imports_cli(node: ast.stmt, pkg: str) -> bool:
    """
    This function tells whether an import statement imports the package's ``cli`` module.

    Args:
        node (ast.stmt): A statement.
        pkg (str): The package.

    Returns:
        bool: True for ``import <pkg>.cli``, ``from <pkg> import cli``,
        ``from <pkg>.cli import ...``, ``from . import cli`` or
        ``from .cli import ...``.
    """
    if isinstance(node, ast.Import):
        return any(
            alias.name == f"{pkg}.cli" or alias.name.startswith(f"{pkg}.cli.")
            for alias in node.names
        )
    if not isinstance(node, ast.ImportFrom):
        return False
    module = node.module or ""
    if node.level:
        return module == "cli" or (
            not module and any(alias.name == "cli" for alias in node.names)
        )
    return module == f"{pkg}.cli" or (
        module == pkg and any(alias.name == "cli" for alias in node.names)
    )


def _check_modules(ctx: _Context) -> None:
    """
    This function checks rules B4 to B6: HTTP only in ``client.py``, no ``cli`` import there, a test file per module.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    base = f"src/{repo.pkg}/"
    for path in repo.under(base, ".py"):
        tree = repo.module(path)
        if tree is None:
            continue
        if path == base + "client.py":
            for node in ast.walk(tree):
                if isinstance(node, ast.stmt) and _imports_cli(node, repo.pkg):
                    ctx.add(
                        "B5",
                        path,
                        "client.py imports cli; the command line depends on the client, never the reverse.",
                        node.lineno,
                    )
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (call := _http_call(node)) is not None:
                ctx.add(
                    "B4",
                    path,
                    f"{call}() makes an HTTP request outside client.py.",
                    node.lineno,
                )
    for name in repo.toplevel(base, ".py"):
        module = name.removesuffix(".py")
        if not module.startswith("_") and not repo.has(f"tests/test_{module}.py"):
            ctx.add("B6", base + name, f"{base}{name} has no tests/test_{module}.py.")


def _check_wrapkit_use(ctx: _Context) -> None:
    """
    This function checks rules B7 and B8: no private wrapkit names; conftest.py loads ``wrapkit.testing``.

    B7 looks for wrapkit's private names in ``src/`` as well as ``tests/``;
    B8 checks that ``tests/conftest.py`` sets ``pytest_plugins`` to load
    ``wrapkit.testing``.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    if not repo.config.wrapkit:
        return
    private = re.compile(r"\bwrapkit(?:\.[a-z]\w*)?\._[A-Za-z]\w*")
    for path in repo.under("src/", ".py") + repo.under("tests/", ".py"):
        text = repo.text(path) or ""
        for found in private.finditer(text):
            ctx.add(
                "B7",
                path,
                f"{found.group()} is private to wrapkit; use wrapkit.testing or a public name.",
                text.count("\n", 0, found.start()) + 1,
            )
        tree = repo.module(path)
        for node in ast.walk(tree) if tree is not None else ():
            # `from wrapkit._module import ...` is a match of the pattern above.
            if isinstance(node, ast.ImportFrom) and re.fullmatch(
                r"wrapkit(?:\.[a-z]\w*)*", node.module or ""
            ):
                for alias in node.names:
                    if alias.name.startswith("_") and not alias.name.startswith("__"):
                        ctx.add(
                            "B7",
                            path,
                            f"{node.module}.{alias.name} is private to wrapkit; use wrapkit.testing or a public name.",
                            node.lineno,
                        )
    conftest = repo.module("tests/conftest.py")
    if conftest is None or not any(_sets_plugin(node) for node in conftest.body):
        ctx.add(
            "B8",
            "tests/conftest.py",
            'tests/conftest.py should set pytest_plugins = ["wrapkit.testing"].',
        )


def _sets_plugin(node: ast.stmt) -> bool:
    """
    This function tells whether a statement loads ``wrapkit.testing`` as a pytest plugin.

    Args:
        node (ast.stmt): A module-level statement.

    Returns:
        bool: True for ``pytest_plugins = [..., "wrapkit.testing", ...]`` (a
        list, a tuple or the bare string).
    """
    if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
        return False
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if not any(
        isinstance(target, ast.Name) and target.id == "pytest_plugins"
        for target in targets
    ):
        return False
    values = (
        node.value.elts
        if isinstance(node.value, (ast.List, ast.Tuple))
        else [node.value]
    )
    return any(
        isinstance(value, ast.Constant) and value.value == "wrapkit.testing"
        for value in values
    )


def _tree_entries(section: str) -> dict[str, set[str]]:
    """
    This function reads the file tree of a layout section.

    A directory is a line at the left margin ending with ``/``; its entries
    are the lines at the indent of its first entry (deeper lines are
    descriptions or subdirectories).

    Args:
        section (str): The README text between the layout markers.

    Returns:
        dict[str, set[str]]: Directory to the ``.py`` names listed in it.
    """
    block = re.search(r"^```text\n(.*?)^```", section, re.MULTILINE | re.DOTALL)
    entries: dict[str, set[str]] = {}
    current: str | None = None
    indent: int | None = None
    for line in (block.group(1) if block else "").splitlines():
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        token = line.split()[0]
        if depth == 0:
            current = token if token.endswith("/") else None
            indent = None
            if current is not None:
                entries.setdefault(current, set())
        elif current is not None:
            indent = depth if indent is None else indent
            if depth == indent and token.endswith(".py"):
                entries[current].add(token)
    return entries


def _check_layout_section(ctx: _Context) -> None:
    """
    This function checks rules C1 and C2: the README's layout section and its file tree.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    readme = repo.text("README.md")
    if readme is None:
        return
    if _LAYOUT_START not in readme or _LAYOUT_END not in readme:
        ctx.add(
            "C1",
            "README.md",
            f"README.md lacks the {_LAYOUT_START} / {_LAYOUT_END} markers.",
        )
        return
    page = repo.text("docs/layout.md") or ""
    if (
        f":start-after: {_LAYOUT_START}" not in page
        or f":end-before: {_LAYOUT_END}" not in page
    ):
        ctx.add(
            "C1",
            "docs/layout.md",
            "docs/layout.md does not include the README's layout section.",
        )
    start = readme.index(_LAYOUT_START)
    line = readme.count("\n", 0, start) + 1
    section = readme[start : readme.find(_LAYOUT_END, start)]
    tree = _tree_entries(section)
    for directory in (f"src/{repo.pkg}/", "tests/"):
        if directory not in tree:
            ctx.add(
                "C2", "README.md", f"The layout tree has no {directory} entry.", line
            )
            continue
        listed = {name for name in tree[directory] if "<" not in name}
        tracked = set(repo.toplevel(directory, ".py"))
        for name in sorted(listed - tracked):
            ctx.add(
                "C2",
                "README.md",
                f"The layout tree lists {directory}{name}, which is not in the repository.",
                line,
            )
        for name in sorted(tracked - listed):
            ctx.add(
                "C2",
                "README.md",
                f"The layout tree leaves out {directory}{name}.",
                line,
            )


def _release_number(text: str) -> tuple[int, int, int]:
    """
    This function reads a version's major, minor and patch numbers.

    Args:
        text (str): A version such as ``"0.8.1"`` or ``"0.8"``.

    Returns:
        tuple[int, int, int]: The numbers, 0 for one that is not given.
    """
    major, minor, patch = (*_version(text), 0, 0, 0)[:3]
    return major, minor, patch


def _minor_range(spec: str) -> tuple[tuple[int, int, int], tuple[int, int, int]] | None:
    """
    This function reads a minor range ``>=X.Y,<X.(Y+1)`` or ``>=X.Y.Z,<X.(Y+1)``.

    Args:
        spec (str): The version specifier, spaces allowed. The ceiling may
            end in ``.0``.

    Returns:
        tuple[tuple[int, int, int], tuple[int, int, int]] | None: The floor
        and the excluded ceiling, or ``None`` for any other form.
    """
    version = r"(\d+\.\d+(?:\.\d+)?)"
    found = re.fullmatch(rf">={version},<{version}", spec.replace(" ", ""))
    if not found:
        return None
    floor, ceiling = map(_release_number, found.groups())
    return (floor, ceiling) if ceiling == (floor[0], floor[1] + 1, 0) else None


def _check_wrapkit_pin(ctx: _Context) -> None:
    """
    This function checks rules D1 to D4: the wrapkit requirement, its lock and the ranges the docs state.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    if not repo.config.wrapkit:
        return
    dependencies = repo.project.get("dependencies") or []
    requirement = next(
        (str(dep) for dep in dependencies if _requirement_name(str(dep)) == "wrapkit"),
        None,
    )
    if requirement is None:
        ctx.add(
            "D1",
            "pyproject.toml",
            "No wrapkit dependency (set wrapkit = false in [tool.wrapkit.layout] if that is intended).",
            repo.toml_line("project", "dependencies"),
        )
        return
    line = _line_of(repo.text("pyproject.toml"), re.escape(requirement))
    spec = re.sub(r"^\s*wrapkit\s*(\[[^\]]*\])?", "", requirement).split(";")[0].strip()
    bounds = None if "@" in spec else _minor_range(spec)
    if bounds is None:
        ctx.add(
            "D1",
            "pyproject.toml",
            f"{requirement!r} is not a minor range wrapkit>=X.Y,<X.(Y+1) from PyPI (the floor may be X.Y.Z).",
            line,
        )
        return
    lower, upper = bounds
    _check_wrapkit_lock(ctx, lower, upper, spec)
    stated = spec.replace(" ", "")
    _check_stated_ranges(ctx, stated)
    if not lower <= _release_number(wrapkit.__version__) < upper:
        ctx.add(
            "D4",
            "pyproject.toml",
            f"The range {stated} excludes wrapkit {wrapkit.__version__}, which runs this check.",
            line,
        )


def _check_stated_ranges(ctx: _Context, stated: str) -> None:
    """
    This function checks rule D3: the wrapkit ranges the docs state equal the pyproject range.

    Args:
        ctx (_Context): The run.
        stated (str): The pyproject range, without spaces.
    """
    repo = ctx.repo
    paths = ["AGENTS.md", "CLAUDE.md", "README.md", "CONTRIBUTING.md"]
    paths += [
        path for path in repo.under("docs/") if path.endswith((".md", ".rst", ".txt"))
    ]
    for path in paths:
        for number, text in enumerate((repo.text(path) or "").splitlines(), start=1):
            found = _RANGE.findall(text) if "wrapkit" in text.lower() else []
            for other in found:
                if re.sub(r"\s", "", other) != stated:
                    ctx.add(
                        "D3",
                        path,
                        f"States wrapkit {other!r}; pyproject.toml requires {stated!r}.",
                        number,
                    )


def _check_wrapkit_lock(
    ctx: _Context, lower: tuple[int, int, int], upper: tuple[int, int, int], spec: str
) -> None:
    """
    This function checks rule D2: uv.lock resolves wrapkit inside the range.

    Args:
        ctx (_Context): The run.
        lower (tuple[int, int, int]): The range's floor.
        upper (tuple[int, int, int]): Its excluded ceiling.
        spec (str): The range, for the message.
    """
    locked = _locked_versions(ctx.repo).get("wrapkit")
    if ctx.repo.has("uv.lock") and (
        locked is None or not lower <= _release_number(locked) < upper
    ):
        ctx.add(
            "D2",
            "uv.lock",
            f"uv.lock resolves wrapkit {locked or '(none)'}, outside {spec}; run uv lock.",
            _line_of(ctx.repo.text("uv.lock"), r'^name = "wrapkit"$'),
        )


def _locked_versions(repo: _Repo) -> dict[str, str]:
    """
    This function reads the package versions in ``uv.lock``.

    Args:
        repo (_Repo): The repository.

    Returns:
        dict[str, str]: Normalised name to version (empty when the lock is
        absent or unreadable).
    """
    try:
        lock = tomllib.loads(repo.text("uv.lock") or "")
    except tomllib.TOMLDecodeError:
        return {}
    packages = lock.get("package", [])
    return {
        _norm(str(item.get("name", ""))): str(item.get("version", ""))
        for item in packages
        if isinstance(item, dict)
    }


# --------------------------------------------------------------------------- #
# Versions and the CHANGELOG
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class _Release:
    """
    This class holds a release heading of the CHANGELOG.

    Attributes:
        version (str): ``X.Y.Z``.
        date (str): The date as written, or ``""``.
        line (int): The heading's line.
        exact (bool): The heading is exactly ``## [X.Y.Z] - YYYY-MM-DD``.
    """

    version: str
    date: str
    line: int
    exact: bool


@dataclasses.dataclass
class _Changelog:
    """
    This class holds what the rules need from a CHANGELOG.

    Attributes:
        title (bool): The first line is ``# Changelog``.
        unreleased (int): The ``## [Unreleased]`` line, 0 when absent.
        pending (bool): ``[Unreleased]`` has entries.
        releases (list[_Release]): The release headings, in file order.
        others (list[tuple[int, str]]): Other ``##`` headings.
        types (list[tuple[int, str]]): The ``###`` headings.
        links (dict[str, tuple[str, int]]): Lower-cased link label to its
            URL and line.
        used (set[str]): Lower-cased bracketed labels used outside link
            definitions.
    """

    title: bool = False
    unreleased: int = 0
    pending: bool = False
    releases: list[_Release] = dataclasses.field(default_factory=list)
    others: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    types: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    links: dict[str, tuple[str, int]] = dataclasses.field(default_factory=dict)
    used: set[str] = dataclasses.field(default_factory=set)


def _parse_changelog(text: str) -> _Changelog:
    """
    This function reads a Keep a Changelog file, leaving out what its fenced code blocks hold.

    Args:
        text (str): The CHANGELOG.

    Returns:
        _Changelog: Its headings, links and labels.
    """
    log = _Changelog(
        title=text.lstrip().startswith("# Changelog\n") or text.strip() == "# Changelog"
    )
    section = ""
    for number, line in enumerate(_without_fenced_code(text).splitlines(), start=1):
        link = _LINK_DEF.match(line)
        if link:
            log.links[link.group(1).lower()] = (link.group(2), number)
            continue
        log.used.update(label.lower() for label in re.findall(r"\[([^\[\]]+)\]", line))
        if line.startswith("## "):
            section = _changelog_heading(log, line.rstrip(), number)
        elif line.startswith("### "):
            log.types.append((number, line[4:].strip()))
        elif section == "unreleased" and line.strip():
            log.pending = True
    return log


def _changelog_heading(log: _Changelog, line: str, number: int) -> str:
    """
    This function records a ``##`` heading of the CHANGELOG.

    Args:
        log (_Changelog): The CHANGELOG read so far.
        line (str): The heading.
        number (int): Its line.

    Returns:
        str: The section it opens: ``"unreleased"``, ``"release"`` or ``""``.
    """
    if line == "## [Unreleased]":
        log.unreleased = log.unreleased or number
        return "unreleased"
    release = _RELEASE.match(line)
    if release is None:
        log.others.append((number, line))
        return ""
    exact = _RELEASE_EXACT.match(line)
    log.releases.append(
        _Release(
            release.group(1), exact.group(2) if exact else "", number, exact is not None
        )
    )
    return "release"


def _citation(repo: _Repo, key: str) -> str | None:
    """
    This function reads a top-level key of ``CITATION.cff``.

    Args:
        repo (_Repo): The repository.
        key (str): ``"version"`` or ``"date-released"``.

    Returns:
        str | None: The value without quotes, or ``None``.
    """
    found = re.search(
        rf"^{re.escape(key)}:\s*[\"']?([^\"'\s#]+)",
        repo.text("CITATION.cff") or "",
        re.MULTILINE,
    )
    return found.group(1) if found else None


def _init_version(repo: _Repo) -> tuple[str | None, int]:
    """
    This function reads ``__version__`` from the package's ``__init__.py``.

    Args:
        repo (_Repo): The repository.

    Returns:
        tuple[str | None, int]: The string literal (``None`` when it is not
        one) and its line.
    """
    found = _module_value(repo.module(f"src/{repo.pkg}/__init__.py"), "__version__")
    if found is None:
        return None, 1
    value, line = found
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value, line
    return None, line


def _check_versions(ctx: _Context) -> None:
    """
    This function checks rule E1: one version in pyproject, ``__version__``, CITATION (and the release tag).

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    version = repo.project.get("version")
    init = f"src/{repo.pkg}/__init__.py"
    module, module_line = _init_version(repo)
    citation = _citation(repo, "version")
    stated: list[tuple[str, str | None, str, int]] = [
        (
            "pyproject.toml version",
            version if isinstance(version, str) else None,
            "pyproject.toml",
            repo.toml_line("project", "version"),
        ),
        ("__version__", module, init, module_line),
        (
            "CITATION.cff version",
            citation,
            "CITATION.cff",
            _line_of(repo.text("CITATION.cff"), r"^version:"),
        ),
    ]
    present = {
        "pyproject.toml version": True,
        "__version__": repo.has(init),
        "CITATION.cff version": repo.has("CITATION.cff"),
    }
    for what, value, path, line in stated:
        if value is None and present[what]:
            ctx.add("E1", path, f"No {what} found (a quoted version string).", line)
    reference = ctx.tag or (version if isinstance(version, str) else None)
    source = f"the release tag v{ctx.tag}" if ctx.tag else "pyproject.toml"
    for what, value, path, line in stated:
        if value is not None and reference is not None and value != reference:
            ctx.add(
                "E1", path, f"{what} is {value}, but {source} says {reference}.", line
            )


def _check_changelog_versions(ctx: _Context, log: _Changelog) -> None:
    """
    This function checks rules E2 and E3: the CHANGELOG's newest release against pyproject and CITATION.

    Args:
        ctx (_Context): The run.
        log (_Changelog): The parsed CHANGELOG.
    """
    repo = ctx.repo
    version = str(repo.project.get("version") or "")
    newest = log.releases[0] if log.releases else None
    ahead = newest is None or _version(version) > _version(newest.version)
    mid_bump = ahead and log.pending
    where = newest.line if newest else log.unreleased or 1
    if newest is not None and _version(version) < _version(newest.version):
        ctx.add(
            "E2",
            "CHANGELOG.md",
            f"pyproject.toml version {version} is behind the newest CHANGELOG section {newest.version}.",
            where,
        )
    elif mid_bump:
        severity: Severity = "error" if ctx.release else "warning"
        ctx.add(
            "E2",
            "CHANGELOG.md",
            f"pyproject.toml version {version} has no CHANGELOG section yet; move [Unreleased] under ## [{version}] before releasing.",
            where,
            severity,
        )
    elif ahead:
        shown = newest.version if newest else "(none)"
        ctx.add(
            "E2",
            "CHANGELOG.md",
            f"pyproject.toml version {version} is ahead of the newest CHANGELOG section {shown}, and [Unreleased] is empty.",
            where,
        )
    elif ctx.release and log.pending:
        ctx.add(
            "E2",
            "CHANGELOG.md",
            "[Unreleased] must be empty for a release.",
            log.unreleased,
        )
    if ctx.tag and newest is not None and newest.version != ctx.tag:
        ctx.add(
            "E2",
            "CHANGELOG.md",
            f"The newest CHANGELOG section is {newest.version}, not the release tag's {ctx.tag}.",
            newest.line,
        )
    if newest is None or (mid_bump and not ctx.release) or not repo.has("CITATION.cff"):
        return
    released = _citation(repo, "date-released")
    if released != newest.date:
        ctx.add(
            "E3",
            "CITATION.cff",
            f"date-released is {released or '(missing)'}, but the CHANGELOG dates {newest.version} {newest.date or '(no date)'}.",
            _line_of(repo.text("CITATION.cff"), r"^date-released:"),
        )


def _check_publish(ctx: _Context) -> None:
    """
    This function checks rule E4: publish.yml checks the tag against every stated version.

    Args:
        ctx (_Context): The run.
    """
    text = ctx.repo.text(".github/workflows/publish.yml")
    if text is None:
        return
    code = "\n".join(line for _, line in _code_lines(text))
    wanted = {
        "the release tag": r"GITHUB_REF_NAME|github\.ref_name|github\.event\.release\.tag_name|GITHUB_REF\b",
        "pyproject.toml": r"pyproject\.toml",
        "__version__": r"__version__|__init__\.py",
        "CITATION.cff": r"CITATION\.cff",
    }
    missing = [what for what, pattern in wanted.items() if not re.search(pattern, code)]
    if missing:
        ctx.add(
            "E4",
            ".github/workflows/publish.yml",
            f"publish.yml does not compare {', '.join(missing)} before publishing.",
        )


def _check_changelog(ctx: _Context) -> None:
    """
    This function checks rules E2, E3 and F1 to F6: the CHANGELOG.

    Args:
        ctx (_Context): The run.
    """
    text = ctx.repo.text("CHANGELOG.md")
    if text is None:
        return
    log = _parse_changelog(text)
    path = "CHANGELOG.md"
    if not log.title:
        ctx.add("F1", path, "The CHANGELOG must start with `# Changelog`.")
    if "keepachangelog.com" not in text:
        ctx.add(
            "F1",
            path,
            "The CHANGELOG does not refer to Keep a Changelog (keepachangelog.com).",
        )
    if not log.unreleased:
        ctx.add("F1", path, "The CHANGELOG has no `## [Unreleased]` section.")
    _check_changelog_versions(ctx, log)
    _check_release_headings(ctx, log)
    for number, heading in log.types:
        if heading not in _CHANGELOG_TYPES:
            ctx.add(
                "F3",
                path,
                f"### {heading} is not a Keep a Changelog type ({', '.join(sorted(_CHANGELOG_TYPES))}).",
                number,
            )
    _check_changelog_links(ctx, log)


def _check_release_headings(ctx: _Context, log: _Changelog) -> None:
    """
    This function checks rule F2: release headings in the exact form, newest first, once each.

    Args:
        ctx (_Context): The run.
        log (_Changelog): The parsed CHANGELOG.
    """
    path = "CHANGELOG.md"
    for number, heading in log.others:
        ctx.add(
            "F2",
            path,
            f"{heading!r} is not a release heading `## [X.Y.Z] - YYYY-MM-DD`.",
            number,
        )
    previous: tuple[int, ...] | None = None
    for release in log.releases:
        if not release.exact:
            ctx.add(
                "F2",
                path,
                f"The {release.version} heading must read `## [{release.version}] - YYYY-MM-DD`.",
                release.line,
            )
        if previous is not None and _version(release.version) >= previous:
            ctx.add(
                "F2",
                path,
                f"{release.version} is out of order or repeated (newest first).",
                release.line,
            )
        previous = _version(release.version)


def _check_changelog_links(ctx: _Context, log: _Changelog) -> None:
    """
    This function checks rules F4 to F6: the CHANGELOG's link definitions.

    Args:
        ctx (_Context): The run.
        log (_Changelog): The parsed CHANGELOG.
    """
    path = "CHANGELOG.md"
    versions = [release.version for release in log.releases]
    unreleased = log.links.get("unreleased")
    expected = f"/compare/v{versions[0]}...HEAD" if versions else "/commits/main"
    if unreleased is None:
        ctx.add("F4", path, f"No [Unreleased]: link; it should end with {expected}.")
    elif not unreleased[0].endswith(expected):
        ctx.add(
            "F4",
            path,
            f"[Unreleased] links to {unreleased[0]}; it should end with {expected}.",
            unreleased[1],
        )
    for index, version in enumerate(versions):
        older = versions[index + 1] if index + 1 < len(versions) else None
        want = (
            f"/compare/v{older}...v{version}" if older else f"/releases/tag/v{version}"
        )
        link = log.links.get(version)
        if link is None:
            ctx.add(
                "F5",
                path,
                f"[{version}] has no link; it should end with {want}.",
                log.releases[index].line,
            )
        elif not link[0].endswith(want):
            ctx.add(
                "F5",
                path,
                f"[{version}] links to {link[0]}; it should end with {want}.",
                link[1],
            )
    base = ctx.repo.repository
    for label, (url, number) in log.links.items():
        if (
            base
            and (label == "unreleased" or label in versions)
            and not url.startswith(base + "/")
        ):
            ctx.add(
                "F6",
                path,
                f"[{label}] links outside the repository ({base}): {url}.",
                number,
            )
        if label not in log.used:
            ctx.add("F6", path, f"The link definition [{label}] is not used.", number)


# --------------------------------------------------------------------------- #
# README, API docs and pyproject
# --------------------------------------------------------------------------- #


def _readme_badges(text: str) -> list[tuple[str, str, str, int]]:
    """
    This function lists the badges above the README's first ``##`` heading.

    Args:
        text (str): The README.

    Returns:
        list[tuple[str, str, str, int]]: ``(label, image, target, line)``;
        the target is ``""`` for an image without a link.
    """
    head = re.split(r"^## ", text, maxsplit=1, flags=re.MULTILINE)[0]
    badges: list[tuple[str, str, str, int]] = []
    for found in _BADGE.finditer(head):
        line = head.count("\n", 0, found.start()) + 1
        if found.group("label") is not None:
            badges.append(
                (
                    found.group("label"),
                    found.group("image"),
                    found.group("target"),
                    line,
                )
            )
        else:
            badges.append((found.group("bare"), found.group("alone"), "", line))
    return badges


def _foreign(url: str, repo: _Repo) -> str | None:
    """
    This function tells whether a badge URL belongs to another repository, project or site.

    Args:
        url (str): A badge image or link.
        repo (_Repo): The repository.

    Returns:
        str | None: What it points at instead, or ``None``.
    """
    owner, _, name = repo.repository.removeprefix("https://github.com/").partition("/")
    checks: list[tuple[str, str]] = [
        (r"img\.shields\.io/pypi/\w+/([\w.-]+?)(?:\.svg)?(?:[/?]|$)", _norm(repo.name)),
        (r"pypi\.org/project/([\w.-]+)", _norm(repo.name)),
        (r"pepy\.tech/(?:badge|projects?)/([\w.-]+)", _norm(repo.name)),
    ]
    if owner and name:
        checks += [
            (
                rf"(?:github\.com|raw\.githubusercontent\.com)/{re.escape(owner)}/([\w.-]+)",
                name.lower(),
            ),
            (rf"{re.escape(owner)}\.github\.io/([\w.-]+)", name.lower()),
            (
                rf"img\.shields\.io/github/[\w/-]+?/{re.escape(owner)}/([\w.-]+?)(?:\.svg)?(?:[/?]|$)",
                name.lower(),
            ),
        ]
    for pattern, own in checks:
        found = re.search(pattern, url, re.IGNORECASE)
        if found and _norm(found.group(1)) != _norm(own):
            return found.group(0)
    return None


def _check_foreign_badges(
    ctx: _Context, badges: Sequence[tuple[str, str, str, int]]
) -> None:
    """
    This function checks rule G1: no badge shows another repository, PyPI project or Pages site.

    Args:
        ctx (_Context): The run.
        badges (Sequence[tuple[str, str, str, int]]): The README's badges.
    """
    repo = ctx.repo
    for label, image, target, line in badges:
        for url in (image, target):
            other = _foreign(url, repo)
            if other:
                ctx.add(
                    "G1",
                    "README.md",
                    f"The {label!r} badge points at {other}, not this project.",
                    line,
                )


def _check_badges(ctx: _Context) -> None:
    """
    This function checks rules G1 to G3: the README badges.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    readme = repo.text("README.md")
    if readme is None:
        return
    badges = _readme_badges(readme)
    _check_foreign_badges(ctx, badges)
    expected = [
        badge for badge in STANDARD_BADGES if repo.config.pypi or not badge.pypi
    ]
    matched = _match_badges(ctx, badges, expected)
    for index, (label, _, _, line) in enumerate(badges):
        if index not in matched:
            ctx.add(
                "G2",
                "README.md",
                f"The {label!r} badge is not in the standard set.",
                line,
            )
    if matched != sorted(matched):
        order = ", ".join(badge.label for badge in expected)
        ctx.add(
            "G2",
            "README.md",
            f"The badges are out of order; the standard order is {order}.",
            badges[min(matched)][3],
        )


def _match_badges(
    ctx: _Context,
    badges: Sequence[tuple[str, str, str, int]],
    expected: Sequence[Badge],
) -> list[int]:
    """
    This function pairs each standard badge with a README badge, by link or else by label.

    Args:
        ctx (_Context): The run (G2 and G3 findings are added to it).
        badges (Sequence[tuple[str, str, str, int]]): The README's badges.
        expected (Sequence[Badge]): The standard badges that apply.

    Returns:
        list[int]: The indexes of the README badges paired, in standard order.
    """
    repo = ctx.repo
    matched: list[int] = []
    for badge in expected:
        pattern = badge.target.replace(
            "{repository}", re.escape(repo.repository)
        ).replace("{dist}", re.escape(repo.name))
        free = [index for index in range(len(badges)) if index not in matched]
        by_link = [
            index
            for index in free
            if re.fullmatch(pattern, badges[index][2], re.IGNORECASE)
        ]
        by_label = [index for index in free if badges[index][0] == badge.label]
        if by_link:
            index = by_link[0]
            if badges[index][0] != badge.label:
                ctx.add(
                    "G2",
                    "README.md",
                    f"The badge {badges[index][0]!r} should be labelled {badge.label!r}.",
                    badges[index][3],
                )
        elif by_label:
            index = by_label[0]
            shown = badges[index][2] or "nothing"
            ctx.add(
                "G2",
                "README.md",
                f"The {badge.label!r} badge links to {shown}, not the standard target.",
                badges[index][3],
            )
        else:
            ctx.add(
                "G3" if badge.label == "PyPI" else "G2",
                "README.md",
                f"The {badge.label!r} badge is missing.",
            )
            continue
        matched.append(index)
    return matched


@dataclasses.dataclass(frozen=True)
class _Directive:
    """
    This class holds an ``autoclass`` or ``automodule`` directive of an RST file.

    Attributes:
        kind (str): ``"autoclass"`` or ``"automodule"``.
        target (str): The class or module it documents.
        line (int): Its line.
        options (dict[str, str]): Its options; one continued on the next
            lines is joined with spaces.
    """

    kind: str
    target: str
    line: int
    options: dict[str, str]

    def names(self, option: str) -> list[str]:
        """
        This method splits an option that lists names.

        Args:
            option (str): ``"members"`` or ``"exclude-members"``.

        Returns:
            list[str]: The names, separated by commas or spaces in the file.
        """
        return [
            name for name in re.split(r"[\s,]+", self.options.get(option, "")) if name
        ]


def _directives(text: str) -> list[_Directive]:
    """
    This function reads the ``autoclass`` and ``automodule`` directives of an RST file.

    Args:
        text (str): The RST file.

    Returns:
        list[_Directive]: The directives, in order.
    """
    found: list[_Directive] = []
    options: dict[str, str] | None = None
    option = ""
    for number, line in enumerate(text.splitlines(), start=1):
        directive = re.match(r"\.\.\s+(autoclass|automodule)::\s*(\S+)", line)
        if directive:
            options = {}
            found.append(
                _Directive(directive.group(1), directive.group(2), number, options)
            )
            continue
        if options is None or not line.startswith((" ", "\t")) or not line.strip():
            options = None
            continue
        named = re.match(r"\s+:([\w-]+):\s*(.*)$", line)
        if named:
            option = named.group(1)
            options[option] = named.group(2).strip()
        elif option:
            options[option] = f"{options[option]} {line.strip()}".strip()
    return found


def _module_members(repo: _Repo, module: str) -> set[str]:
    """
    This function lists what ``automodule`` documents of a module of the package.

    Args:
        repo (_Repo): The repository.
        module (str): The module (``example.client``).

    Returns:
        set[str]: The names in its ``__all__``, or else the public classes it
        defines.
    """
    base = f"src/{module.replace('.', '/')}"
    tree = repo.module(f"{base}.py") or repo.module(f"{base}/__init__.py")
    exported = _module_value(tree, "__all__")
    if exported is not None:
        return {
            str(item.value)
            for item in ast.walk(exported[0])
            if isinstance(item, ast.Constant)
        }
    return {
        node.name
        for node in (tree.body if tree is not None else ())
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    }


def _documents(repo: _Repo, directive: _Directive, name: str) -> bool:
    """
    This function tells whether a directive documents a class with its members.

    Args:
        repo (_Repo): The repository.
        directive (_Directive): The directive.
        name (str): The class's name.

    Returns:
        bool: True for the class's own ``autoclass``, or an ``automodule``
        that shows it, with ``:members:``.
    """
    if "members" not in directive.options:
        return False
    if directive.kind == "autoclass":
        return directive.target.rsplit(".", 1)[-1] == name
    shown = directive.names("members") or _module_members(repo, directive.target)
    return name in shown and name not in directive.names("exclude-members")


def _check_api_docs(ctx: _Context) -> None:
    """
    This function checks rules H1 and H2: the client's API page and its ``:exclude-members:`` line.

    H1: the page renders no settings attribute. H2: its ``:exclude-members:``
    line is exactly ``SETTINGS_ATTRIBUTES``; that of an ``automodule`` may
    name other members of the module too.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    text = repo.text("docs/api.rst")
    if repo.config.tool or text is None:
        return
    directives = _directives(text)
    recommended = list(SETTINGS_ATTRIBUTES)
    for _, node in _subclasses(_classes(repo), _CLIENT_BASES):
        for directive in directives:
            if not _documents(repo, directive, node.name):
                continue
            shown = directive.target
            excluded = directive.names("exclude-members")
            if directive.kind == "automodule":
                shown = f"{shown}.{node.name}"
                excluded = [name for name in excluded if name in recommended]
            if "inherited-members" in directive.options:
                rendered = [name for name in recommended if name not in excluded]
            else:
                assigned = _assigned(node)
                rendered = [
                    name
                    for name in recommended
                    if name in assigned and name not in excluded
                ]
            if rendered:
                ctx.add(
                    "H1",
                    "docs/api.rst",
                    f"{shown} renders the settings attributes {', '.join(rendered)}; add them to :exclude-members:.",
                    directive.line,
                )
            if excluded != recommended:
                ctx.add(
                    "H2",
                    "docs/api.rst",
                    f"The :exclude-members: line of {shown} is not the one the wrapkit.client module docstring recommends.",
                    directive.line,
                )


def _assigned(node: ast.ClassDef) -> set[str]:
    """
    This function lists the names a class body assigns.

    Args:
        node (ast.ClassDef): The class.

    Returns:
        set[str]: Names assigned or annotated at class level, with or
        without a value.
    """
    names: set[str] = set()
    for item in node.body:
        if isinstance(item, ast.Assign):
            names.update(
                target.id for target in item.targets if isinstance(target, ast.Name)
            )
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            names.add(item.target.id)
    return names


def _group_requirements(groups: Mapping[str, Any], name: str) -> set[str]:
    """
    This function lists the distributions a dependency group installs.

    Args:
        groups (Mapping[str, Any]): The ``[dependency-groups]`` table.
        name (str): The group.

    Returns:
        set[str]: Normalised names, with those of the groups it includes
        (``{include-group = "..."}``).
    """
    by_name = {_norm(key): value for key, value in groups.items()}
    found: set[str] = set()
    seen: set[str] = set()
    pending = [name]
    while pending:
        group = _norm(pending.pop())
        items = by_name.get(group) if group not in seen else None
        seen.add(group)
        for item in items if isinstance(items, list) else []:
            if isinstance(item, str):
                found.add(_requirement_name(item))
            elif isinstance(item, dict):
                pending.append(str(item.get("include-group", "")))
    return found


def _check_pyproject(ctx: _Context) -> None:
    """
    This function checks rule I1 (the settings every pyproject.toml shares), then the metadata rules.

    The project-metadata rules, I2 to I7 and I9 to I11, run through
    ``_check_project_metadata``.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    data = repo.pyproject
    expected: list[tuple[str, str | None, object, str]] = [
        ("project", "requires-python", ">=3.12", 'requires-python must be ">=3.12"'),
        ("tool.ruff", "target-version", "py312", 'ruff target-version must be "py312"'),
        ("tool.ruff", "line-length", 88, "ruff line-length must be 88"),
        ("tool.mypy", "strict", True, "[tool.mypy] strict must be true"),
        ("tool.interrogate", "fail-under", 95, "interrogate fail-under must be 95"),
    ]
    for table, key, value, message in expected:
        found = _get(data, *table.split("."), *([key] if key else []))
        if (found.replace(" ", "") if isinstance(found, str) else found) != value:
            ctx.add(
                "I1",
                "pyproject.toml",
                f"{message} (found {found!r}).",
                repo.toml_line(table, key),
            )
    for table in ("tool.codespell", "tool.coverage.report", "tool.pytest.ini_options"):
        if _get(data, *table.split(".")) is None:
            ctx.add("I1", "pyproject.toml", f"[{table}] is missing.")
    groups = _get(data, "tool", "uv", "default-groups") or []
    for group in ("dev", "typing"):
        if group not in groups:
            ctx.add(
                "I1",
                "pyproject.toml",
                f"[tool.uv] default-groups must include {group!r}.",
                repo.toml_line("tool.uv", "default-groups"),
            )
    if _get(data, "dependency-groups", "docs") is None:
        ctx.add(
            "I1",
            "pyproject.toml",
            "There is no docs dependency group.",
            repo.toml_line("dependency-groups"),
        )
    dev = _group_requirements(_get(data, "dependency-groups") or {}, "dev")
    missing = [tool for tool in _DEV_TOOLS if tool not in dev]
    if missing:
        ctx.add(
            "I1",
            "pyproject.toml",
            f"The dev group lacks {', '.join(missing)}.",
            repo.toml_line("dependency-groups", "dev"),
        )
    _check_project_metadata(ctx)


def _check_coverage(ctx: _Context) -> None:
    """
    This function checks rules I2 and I3: the coverage floor, in pyproject and in AGENTS.md.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    data = repo.pyproject
    floor = repo.config.coverage_floor
    fail_under = _get(data, "tool", "coverage", "report", "fail_under")
    line = repo.toml_line("tool.coverage.report", "fail_under")
    if floor is not None and fail_under != floor:
        ctx.add(
            "I2",
            "pyproject.toml",
            f"fail_under is {fail_under!r}, but coverage-floor says {floor}.",
            line,
        )
    elif floor is None and (
        not isinstance(fail_under, (int, float)) or fail_under < _DEFAULT_COVERAGE_FLOOR
    ):
        ctx.add(
            "I2",
            "pyproject.toml",
            f"fail_under is {fail_under!r}; it must be at least {_DEFAULT_COVERAGE_FLOOR} (or set coverage-floor).",
            line,
        )
    agents = repo.text("AGENTS.md") or ""
    stated = r"(?<!docstring )coverage\s*(?:>=|≥)\s*(\d+(?:\.\d+)?)\s*%"
    for found in re.finditer(stated, agents, re.IGNORECASE):
        if not isinstance(fail_under, (int, float)) or not math.isclose(
            float(found.group(1)), fail_under
        ):
            ctx.add(
                "I3",
                "AGENTS.md",
                f"AGENTS.md states coverage >= {found.group(1)}%, but fail_under is {fail_under!r}.",
                agents.count("\n", 0, found.start()) + 1,
            )


def _check_project_metadata(ctx: _Context) -> None:
    """
    This function checks rules I2 to I7 and I9 to I11: coverage, ty, deptry, license, URLs, pytest, mypy, name.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    data = repo.pyproject
    _check_coverage(ctx)
    groups = _get(data, "dependency-groups") or {}
    tools = {
        _requirement_name(item)
        for group in groups.values()
        if isinstance(group, list)
        for item in group
        if isinstance(item, str)
    }
    if "ty" not in tools:
        ctx.add(
            "I4",
            "pyproject.toml",
            "ty is in no dependency group.",
            repo.toml_line("dependency-groups"),
        )
    if _get(data, "tool", "deptry") is None:
        ctx.add("I5", "pyproject.toml", "[tool.deptry] is missing.")
    if repo.project.get("license") != "MIT" or repo.project.get("license-files") != [
        "LICENSE"
    ]:
        ctx.add(
            "I6",
            "pyproject.toml",
            'Use license = "MIT" with license-files = ["LICENSE"].',
            repo.toml_line("project", "license"),
        )
    urls = repo.project.get("urls") or {}
    missing = [
        key
        for key in ("Homepage", "Repository", "Changelog", "Issues")
        if key not in urls
    ]
    if missing:
        ctx.add(
            "I7",
            "pyproject.toml",
            f"[project.urls] lacks {', '.join(missing)}.",
            repo.toml_line("project.urls"),
        )
    addopts = _get(data, "tool", "pytest", "ini_options", "addopts")
    shown = " ".join(addopts) if isinstance(addopts, list) else str(addopts or "")
    # `not live`, or `not (...)` with live among names joined by `or`.
    deselected = [
        name.strip()
        for group in re.findall(r"\bnot\s*\(([^()]*)\)", shown)
        for name in re.split(r"\bor\b", group)
    ]
    if repo.has("tests/test_live.py") and not (
        re.search(r"not\s+live\b", shown) or "live" in deselected
    ):
        ctx.add(
            "I9",
            "pyproject.toml",
            "tests/test_live.py exists, but pytest addopts do not deselect it (-m 'not live').",
            repo.toml_line("tool.pytest.ini_options", "addopts"),
        )
    if _get(data, "tool", "mypy", "python_version") is None:
        ctx.add(
            "I10",
            "pyproject.toml",
            "[tool.mypy] python_version is not set.",
            repo.toml_line("tool.mypy"),
        )
    repository_name = repo.repository.rsplit("/", 1)[-1]
    if repository_name and _norm(repository_name) != _norm(repo.name):
        ctx.add(
            "I11",
            "pyproject.toml",
            f"The distribution {repo.name!r} is not named after its repository {repository_name!r}.",
            repo.toml_line("project", "name"),
        )


# --------------------------------------------------------------------------- #
# CI and tooling
# --------------------------------------------------------------------------- #


def _run_commands(text: str) -> list[str]:
    """
    This function collects the shell commands of a workflow's ``run:`` steps.

    Args:
        text (str): The workflow.

    Returns:
        list[str]: One string per step (a ``|`` block's lines joined by
        newlines).
    """
    return _yaml_values(_code_lines(text), "run")


def _gate_tools(commands: str) -> set[str]:
    """
    This function finds the gate tools some shell commands run.

    Args:
        commands (str): The commands; one may go on after a backslash at the
            end of a line.

    Returns:
        set[str]: Their names in ``_GATE_TOOLS``.
    """
    joined = commands.replace("\\\n", " ")
    return {tool for tool, pattern in _GATE_TOOLS.items() if pattern.search(joined)}


def _python_versions(text: str) -> set[str]:
    """
    This function finds the Python versions a workflow's text names.

    Args:
        text (str): A line or a value.

    Returns:
        set[str]: ``3.N`` versions; the numbers of a requirement on another
        package (``pandas>=2.2,<3.0``) are not among them.
    """
    return {f"3.{minor}" for minor in _PY_VERSION.findall(_REQUIREMENT.sub(" ", text))}


def _ci_runs(repo: _Repo) -> tuple[set[str], set[str]] | None:
    """
    This function reads which gate tools and Python versions ``ci.yml`` runs.

    A call to wrapkit's ``wrapper-ci.yml`` counts as every tool it runs
    with the inputs given (a ``<tool>: false`` input, such as
    ``ty: false``, leaves that tool out) and the versions of
    ``python-versions`` (3.12, the input's default, when it is not given).

    Args:
        repo (_Repo): The repository.

    Returns:
        tuple[set[str], set[str]] | None: The tools and the ``3.N``
        versions, or ``None`` without a ``ci.yml``.
    """
    text = repo.text(".github/workflows/ci.yml")
    if text is None:
        return None
    tools = _gate_tools("\n".join(_run_commands(text)))
    lines = _code_lines(text)
    versions = {
        version
        for _, line in lines
        if "python" in line.lower() or line.strip().startswith("-")
        for version in _python_versions(line)
    }
    for value in _yaml_values(lines, r"(?i:[\w-]*python[\w-]*)"):
        if value.startswith("["):  # a list, which may go on over several lines
            versions |= _python_versions(value)
    if any(_SHARED_CI.search(value) for value in _yaml_values(lines, "uses")):
        # Every gate tool, less those the caller turns off (`ty: false`, say).
        tools |= {
            tool
            for tool in _GATE_TOOLS
            if not any(map(_FALSE.match, _yaml_values(lines, tool)))
        }
        listed = _yaml_values(lines, "python-versions")
        versions |= (
            _python_versions(" ".join(listed)) if listed else set(_SHARED_CI_VERSIONS)
        )
    return tools, versions


def _quality_gate(repo: _Repo) -> tuple[set[str], int] | None:
    """
    This function reads the tools in AGENTS.md's quality-gate code block.

    Args:
        repo (_Repo): The repository.

    Returns:
        tuple[set[str], int] | None: The tools and the block's line, or
        ``None`` without such a block.
    """
    text = repo.text("AGENTS.md") or ""
    section = re.search(
        r"^## Quality gate.*?\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    block = (
        re.search(r"^```\w*\n(.*?)^```", section.group(1), re.MULTILINE | re.DOTALL)
        if section
        else None
    )
    if section is None or block is None:
        return None
    code = "\n".join(line for _, line in _code_lines(block.group(1)))
    return _gate_tools(code), text.count("\n", 0, section.start(1) + block.start()) + 1


def _classifier_versions(repo: _Repo) -> set[str]:
    """
    This function lists the Python versions the classifiers claim.

    Args:
        repo (_Repo): The repository.

    Returns:
        set[str]: ``3.N`` versions.
    """
    return {
        found.group(1)
        for item in repo.project.get("classifiers") or []
        if (
            found := re.fullmatch(
                r"Programming Language :: Python :: (3\.\d+)", str(item)
            )
        )
    }


def _check_ci(ctx: _Context) -> None:
    """
    This function checks rules I4, I8, J1 to J3: what CI runs, against AGENTS.md and the classifiers.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    ci = _ci_runs(repo)
    path = ".github/workflows/ci.yml"
    claimed = _classifier_versions(repo)
    if "Typing :: Typed" not in (repo.project.get("classifiers") or []):
        ctx.add(
            "I8",
            "pyproject.toml",
            "The classifiers lack 'Typing :: Typed'.",
            repo.toml_line("project", "classifiers"),
            "warning",
        )
    if ci is None:
        return
    tools, versions = ci
    missing = [tool for tool in _CI_REQUIRED if tool not in tools]
    if missing:
        ctx.add("J1", path, f"CI does not run {', '.join(missing)}.")
    if "ty" not in tools:
        ctx.add("I4", path, "CI does not run ty check.")
    gate = _quality_gate(repo)
    if gate is None:
        ctx.add(
            "J2",
            "AGENTS.md",
            "AGENTS.md has no code block under a 'Quality gate' heading.",
        )
    elif gate[0] != tools:
        only_doc = ", ".join(sorted(gate[0] - tools)) or "nothing"
        only_ci = ", ".join(sorted(tools - gate[0])) or "nothing"
        ctx.add(
            "J2",
            "AGENTS.md",
            f"The quality gate lists {only_doc} that CI does not run, and leaves out {only_ci} that it does.",
            gate[1],
        )
    for version in sorted(claimed - versions):
        ctx.add(
            "I8",
            "pyproject.toml",
            f"The classifier for Python {version} claims a version CI does not test.",
            repo.toml_line("project", "classifiers"),
        )
    for version in sorted(versions - claimed):
        ctx.add("J3", path, f"CI tests Python {version}, which no classifier claims.")


def _check_workflows(ctx: _Context) -> None:
    """
    This function checks rule J4: pinned actions, permissions and checkouts without credentials.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    for path in repo.under(".github/workflows/"):
        if not path.endswith((".yml", ".yaml")):
            continue
        text = repo.text(path) or ""
        lines = _code_lines(text)
        if not _yaml_values(lines, "permissions"):
            ctx.add("J4", path, "The workflow sets no permissions:.")
        for index, (number, line) in enumerate(lines):
            found = re.match(r"^(\s*)(?:-\s+)?uses:\s*[\"']?([^\"'\s]+)", line)
            if not found or found.group(2).startswith("./"):
                continue
            ref = found.group(2).rpartition("@")[2]
            if not _SHA.fullmatch(ref):
                ctx.add(
                    "J4",
                    path,
                    f"{found.group(2)} is not pinned to a 40-hex commit SHA.",
                    number,
                )
            if found.group(2).startswith(
                "actions/checkout@"
            ) and not _sets_no_credentials(lines[index + 1 :], len(found.group(1))):
                ctx.add(
                    "J4",
                    path,
                    "The checkout does not set persist-credentials: false.",
                    number,
                )


def _sets_no_credentials(lines: Sequence[tuple[int, str]], indent: int) -> bool:
    """
    This function tells whether a checkout step sets ``persist-credentials: false``.

    Args:
        lines (Sequence[tuple[int, str]]): The lines after its ``uses:``.
        indent (int): The indent of its ``uses:`` key's line.

    Returns:
        bool: True when the step's own lines set it, to ``false`` or to the
        string ``"false"``.
    """
    step: list[tuple[int, str]] = []
    for number, line in lines:
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        if depth < indent or (depth == indent and line.lstrip().startswith("-")):
            break
        step.append((number, line))
    return any(map(_FALSE.match, _yaml_values(step, "persist-credentials")))


def _check_pre_commit(ctx: _Context) -> None:
    """
    This function checks rules J5 and J6: the pre-commit hooks, their pins and the locked versions.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    path = ".pre-commit-config.yaml"
    text = repo.text(path)
    if text is None:
        return
    ids = set(re.findall(r"^\s*-\s+id:\s*[\"']?([\w-]+)", text, re.MULTILINE))
    missing = [
        hook
        for hook in ("ruff", *_HOOKS)
        if hook not in ids and not (hook == "ruff" and "ruff-check" in ids)
    ]
    if missing:
        ctx.add("J5", path, f"pre-commit lacks the hooks {', '.join(missing)}.")
    for found in re.finditer(r"^\s*rev:\s*[\"']?([^\"'\s#]+)", text, re.MULTILINE):
        if not _SHA.fullmatch(found.group(1)):
            ctx.add(
                "J5",
                path,
                f"rev {found.group(1)} is not a 40-hex commit SHA (use autoupdate --freeze).",
                text.count("\n", 0, found.start()) + 1,
            )
    locked = _locked_versions(repo)
    for tool, repository in (
        ("ruff", "ruff-pre-commit"),
        ("codespell", "codespell-project/codespell"),
    ):
        block = re.search(
            rf"repo:\s*\S*{re.escape(repository)}\S*\s*\n\s*rev:[^\n]*#\s*frozen:\s*v?([\w.]+)",
            text,
        )
        if block and tool in locked and block.group(1) != locked[tool]:
            ctx.add(
                "J6",
                path,
                f"The {tool} hook is {block.group(1)}, but uv.lock has {locked[tool]}.",
                text.count("\n", 0, block.start()) + 1,
            )


def _check_other(ctx: _Context) -> None:
    """
    This function checks rules K2 to K6: README and AGENTS.md sections, outputs/, the RateLimit, docs/conf.py.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    for path, rule, wanted in (
        ("README.md", "K2", _README_SECTIONS),
        ("AGENTS.md", "K3", _AGENTS_SECTIONS),
    ):
        text = repo.text(path)
        if text is None:
            continue
        headings = [
            heading.strip().lower()
            for heading in re.findall(
                r"^#+\s+(.+)$", _without_fenced_code(text), re.MULTILINE
            )
        ]
        for section in wanted:
            if section == "Request limits" and repo.config.tool:
                continue
            if not any(heading.startswith(section.lower()) for heading in headings):
                ctx.add(rule, path, f"{path} has no {section!r} section.")
    ignored = repo.text(".gitignore")
    if ignored is not None and not re.search(
        r"^/?outputs(/\**)?\s*$", ignored, re.MULTILINE
    ):
        ctx.add("K4", ".gitignore", ".gitignore does not ignore outputs/.")
    if not repo.config.tool and not any(
        isinstance(node, ast.Call) and _base_name(node.func) == "RateLimit"
        for path in repo.under("src/", ".py")
        for node in ast.walk(repo.module(path) or ast.Module(body=[], type_ignores=[]))
    ):
        ctx.add(
            "K5",
            f"src/{repo.pkg}/client.py",
            "src/ defines no RateLimit(...): state the provider's limit and its source.",
        )
    _check_sphinx_conf(ctx)


def _check_sphinx_conf(ctx: _Context) -> None:
    """
    This function checks rule K6: ``docs/conf.py`` names the project, its version and its repository.

    Args:
        ctx (_Context): The run.
    """
    repo = ctx.repo
    path = "docs/conf.py"
    tree = repo.module(path)
    if tree is None:
        return
    project = next(
        (
            node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and any(isinstance(t, ast.Name) and t.id == "project" for t in node.targets)
        ),
        None,
    )
    versions = [
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _base_name(node.func) == "version"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ]
    urls = [
        value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant)
        and key.value == "github_url"
        and isinstance(value, ast.Constant)
    ]
    if project != repo.name:
        ctx.add(
            "K6",
            path,
            f"project is {project!r}, not {repo.name!r}.",
            _line_of(repo.text(path), r"^project\s*="),
        )
    if versions != [repo.name]:
        ctx.add(
            "K6",
            path,
            f"The version should come from metadata.version({repo.name!r}).",
            _line_of(repo.text(path), r"metadata\.version"),
        )
    if repo.repository and [str(url).rstrip("/") for url in urls] != [repo.repository]:
        ctx.add(
            "K6",
            path,
            f"github_url should be {repo.repository}.",
            _line_of(repo.text(path), "github_url"),
        )


_CHECKS: tuple[Callable[[_Context], None], ...] = (
    _check_files,
    _check_package,
    _check_modules,
    _check_wrapkit_use,
    _check_layout_section,
    _check_wrapkit_pin,
    _check_versions,
    _check_changelog,
    _check_publish,
    _check_badges,
    _check_api_docs,
    _check_pyproject,
    _check_ci,
    _check_workflows,
    _check_pre_commit,
    _check_other,
)

# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def _selected(rule: str, select: Sequence[str], ignore: Sequence[str]) -> bool:
    """
    This function tells whether a rule is on.

    Args:
        rule (str): A rule ID.
        select (Sequence[str]): IDs or letters to keep (all when empty).
        ignore (Sequence[str]): IDs or letters to drop.

    Returns:
        bool: True when the rule runs.
    """

    def named(pattern: str) -> bool:
        return rule == pattern or rule.rstrip(string.digits) == pattern

    return (not select or any(map(named, select))) and not any(map(named, ignore))


def _waived(
    findings: Iterable[Finding],
    waivers: Sequence[_Waiver],
) -> tuple[list[Finding], set[int]]:
    """
    This function takes out the findings a repository's exceptions cover.

    Args:
        findings (Iterable[Finding]): Findings.
        waivers (Sequence[_Waiver]): The exceptions; the first that covers a
            finding is the one used.

    Returns:
        tuple[list[Finding], set[int]]: The findings left, and the
        ``index`` of each exception used.
    """
    kept: list[Finding] = []
    used: set[int] = set()
    for finding in findings:
        waiver = next((waiver for waiver in waivers if waiver.covers(finding)), None)
        if waiver is None:
            kept.append(finding)
        else:
            used.add(waiver.index)
    return kept, used


def check(
    path: str | os.PathLike[str] = ".",
    *,
    git: bool = True,
    select: Sequence[str] = (),
    ignore: Sequence[str] = (),
    release: bool = False,
    tag: str | None = None,
) -> list[Finding]:
    """
    This function checks a repository against the layout rules.

    Args:
        path (str | os.PathLike[str]): The repository.
        git (bool): Check the files ``git ls-files`` lists; ``False`` walks
            the tree instead.
        select (Sequence[str]): Rule IDs or group letters to run (all when
            empty).
        ignore (Sequence[str]): Rule IDs or group letters to skip, besides
            the repository's own ``ignore``.
        release (bool): Release mode.
        tag (str | None): The release's tag (``v1.2.3`` or ``1.2.3``); implies
            release mode.

    Returns:
        list[Finding]: The findings left after the repository's exceptions,
        plus X1 for each exception that matches none, in this run or in
        release mode, sorted by path and line.

    Raises:
        LayoutError: For a missing directory, git missing or ``path``
            outside a git repository (unless ``git=False``), a repository
            that is not a wrapper repository, a bad configuration or an
            unknown rule.
    """
    root = Path(path)
    if not root.is_dir():
        msg = f"{root} is not a directory."
        raise LayoutError(msg)
    select = _rule_ids(select, "--select")
    repo = _Repo(root, _git_files(root) if git else _walked_files(root))
    ignore = (*_rule_ids(ignore, "--ignore"), *repo.config.ignore)

    def found(*, release: bool, tag: str | None = None) -> list[Finding]:
        ctx = _Context(repo, release, tag.removeprefix("v") if tag else None)
        for run in _CHECKS:
            run(ctx)
        return [
            finding
            for finding in ctx.findings
            if _selected(finding.rule, select, ignore)
        ]

    release = release or tag is not None
    waivers = repo.config.waivers
    kept, used = _waived(found(release=release, tag=tag), waivers)
    if not release and len(used) < len(waivers):
        # Release mode reports more, and an exception for that is not stale.
        used |= _waived(found(release=True), waivers)[1]
    headers = [
        number
        for number, line in enumerate(
            (repo.text("pyproject.toml") or "").splitlines(), start=1
        )
        if re.match(r"^\[\[\s*tool\.wrapkit\.layout\.exceptions\s*\]\]", line)
    ]
    for waiver in waivers:
        if (
            waiver.index not in used
            and _selected(waiver.rule, select, ignore)
            and _selected("X1", select, ignore)
        ):
            line = (
                headers[waiver.index]
                if waiver.index < len(headers)
                else repo.toml_line("tool.wrapkit.layout")
            )
            kept.append(
                Finding(
                    "pyproject.toml",
                    line,
                    "X1",
                    "warning",
                    f"The exception for {waiver.rule} matches no finding; remove it.",
                )
            )
    return sorted(set(kept))


def _escape(text: str, *, prop: bool = False) -> str:
    """
    This function escapes text for a GitHub Actions workflow command.

    Args:
        text (str): The text.
        prop (bool): It is a property value (``file=...``), which also
            escapes ``:`` and ``,``.

    Returns:
        str: The escaped text.
    """
    text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return text.replace(":", "%3A").replace(",", "%2C") if prop else text


def _report(findings: Sequence[Finding], output: str) -> str:
    """
    This function formats the findings.

    Args:
        findings (Sequence[Finding]): The findings.
        output (str): ``"text"``, ``"json"`` or ``"github"``.

    Returns:
        str: The report, ending with a newline.
    """
    errors = sum(finding.severity == "error" for finding in findings)
    warnings = len(findings) - errors
    if output == "json":
        body = {
            "findings": [dataclasses.asdict(finding) for finding in findings],
            "errors": errors,
            "warnings": warnings,
        }
        return json.dumps(body, indent=2) + "\n"
    if output == "github":
        lines = [
            f"::{finding.severity} file={_escape(finding.path, prop=True)},line={finding.line},"
            f"col={finding.column},title={finding.rule}::{_escape(finding.message)}"
            for finding in findings
        ]
    else:
        lines = [
            f"{finding.path}:{finding.line}:{finding.column}: {finding.rule} {finding.severity} {finding.message}"
            for finding in findings
        ]
    lines.append(
        f"Found {errors} error(s) and {warnings} warning(s)."
        if findings
        else "All layout checks passed."
    )
    return "\n".join(lines) + "\n"


def _list_rules() -> str:
    """
    This function formats the rule table for ``--list-rules``.

    Returns:
        str: One line per rule: ID, severity and summary.
    """
    lines = [
        f"{rule.id:<4} {_severity_label(rule):<13} {rule.summary}"
        for rule in RULES.values()
    ]
    return "\n".join(lines) + "\n"


def _severity_label(rule: Rule) -> str:
    """
    This function names a rule's severity.

    Args:
        rule (Rule): The rule.

    Returns:
        str: ``"error"``, ``"warning"``, or both for a mixed rule.
    """
    other = "warning" if rule.severity == "error" else "error"
    return f"{rule.severity}/{other}" if rule.mixed else rule.severity


def reference_markdown() -> str:
    """
    This function describes every rule and configuration key as Markdown tables.

    The docs' layout page includes this, so the page cannot drift from
    :data:`RULES` and :data:`CONFIG_KEYS`.

    Returns:
        str: A rule table, then a configuration table.
    """
    rows = ["| Rule | Severity | What it checks |", "|---|---|---|"]
    rows += [
        f"| {rule.id} | {_severity_label(rule)} | {rule.summary.replace('|', '\\|')} |"
        for rule in RULES.values()
    ]
    rows += ["", "| Key | Default | Meaning |", "|---|---|---|"]
    rows += [
        f"| `{key.name}` | `{key.default}` | {key.meaning} |" for key in CONFIG_KEYS
    ]
    return "\n".join(rows) + "\n"


def _parser() -> argparse.ArgumentParser:
    """
    This function builds the command-line parser.

    Returns:
        argparse.ArgumentParser: The parser.
    """
    parser = argparse.ArgumentParser(
        prog="python -m wrapkit.layout",
        description="Check that a repository follows the wrappers' shared layout.",
    )
    parser.add_argument(
        "command", nargs="?", choices=["check"], help="check the repository at PATH"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="the repository (default: the current directory)",
    )
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="RULE[,RULE...]",
        help="run only these rules or groups",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="RULE[,RULE...]",
        help="skip these rules or groups",
    )
    parser.add_argument("--strict", action="store_true", help="fail on warnings too")
    parser.add_argument(
        "--release",
        nargs="?",
        const="",
        default=None,
        metavar="VERSION",
        help="release mode, optionally for a tag such as v1.2.3",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json", "github"],
        default="text",
        dest="output",
        help="output format (default: text)",
    )
    parser.add_argument(
        "--no-git",
        action="store_true",
        help="walk the tree instead of asking git for the files",
    )
    parser.add_argument(
        "--list-rules", action="store_true", help="list the rules and exit"
    )
    parser.add_argument("--explain", metavar="RULE", help="explain one rule and exit")
    return parser


def _split(values: Sequence[str]) -> list[str]:
    """
    This function splits comma-separated option values.

    Args:
        values (Sequence[str]): The values of a repeatable option.

    Returns:
        list[str]: The single items.
    """
    return [item for value in values for item in value.split(",") if item.strip()]


def _info(args: argparse.Namespace) -> int | None:
    """
    This function answers ``--list-rules`` and ``--explain``.

    Args:
        args (argparse.Namespace): The parsed arguments.

    Returns:
        int | None: The exit code when one of them was given, else ``None``.
    """
    if args.list_rules:
        sys.stdout.write(_list_rules())
        return 0
    if args.explain:
        rule = RULES.get(args.explain.strip().upper())
        if rule is None:
            sys.stderr.write(
                f"error: unknown rule {args.explain!r}; see --list-rules.\n"
            )
            return 2
        sys.stdout.write(
            f"{rule.id} ({_severity_label(rule)}): {rule.summary}\n\n"
            f"Skip it with --ignore {rule.id} or `ignore` in [tool.wrapkit.layout]; waive it for "
            "some paths with a [[tool.wrapkit.layout.exceptions]] entry and a reason.\n"
        )
        return 0
    return None


def _print(text: str) -> None:
    """
    This function writes text to stdout, whatever characters it holds.

    A message quotes headings and file names, and a redirected stdout may
    lack a character of theirs (on Windows it is often cp1252). Each such
    character is then written as a backslash escape.

    Args:
        text (str): The text.
    """
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding
        sys.stdout.write(text.encode(encoding, "backslashreplace").decode(encoding))


def main(argv: Sequence[str] | None = None) -> int:
    """
    This function runs the command line.

    Args:
        argv (Sequence[str] | None): The arguments (``sys.argv[1:]`` when
            ``None``).

    Returns:
        int: The exit code: 0 without errors, 1 with errors (or warnings
        under ``--strict``), 2 for a usage or configuration problem.
    """
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code in {0, None} else 2
    shown = _info(args)
    if shown is not None:
        return shown
    if args.command is None:
        parser.print_usage(sys.stderr)
        sys.stderr.write(
            "error: give the check command, --list-rules or --explain RULE.\n"
        )
        return 2
    try:
        findings = check(
            args.path,
            git=not args.no_git,
            select=_split(args.select),
            ignore=_split(args.ignore),
            release=args.release is not None,
            tag=args.release or None,
        )
    except LayoutError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    _print(_report(findings, args.output))
    failing = {"error", "warning"} if args.strict else {"error"}
    return 1 if any(finding.severity in failing for finding in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
