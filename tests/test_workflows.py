"""
This module tests the shared wrapper workflows in ``.github/workflows``.

``wrapper-ci.yml`` and ``wrapper-docs.yml`` are called by the wrappers' own
workflows, so their inputs, types and defaults are an interface like any
function signature. These tests pin that interface and check that every
action they use is pinned to a commit.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import json  # For decoding the default ``python-versions`` list
import re  # For the SHA-pin and ``uses:`` line patterns
from pathlib import Path  # For the workflow directory and its files
from typing import Any  # For type hints of the parsed YAML

import pytest  # For parametrizing the tests over the workflows
import yaml  # For parsing the workflow files

#: The repository's workflow directory.
_WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"

#: The documented inputs of each shared workflow: name -> (type, default).
_INPUTS: dict[str, dict[str, tuple[str, object]]] = {
    "wrapper-ci.yml": {
        "python-versions": ("string", '["3.12"]'),
        "codespell-paths": ("string", "src tests docs README.md CHANGELOG.md"),
        "ty": ("boolean", True),
        "interrogate": ("boolean", True),
        "layout-check": ("boolean", False),
        "extras": ("boolean", False),
    },
    "wrapper-docs.yml": {
        "deploy": ("boolean", False),
        "python-version": ("string", "3.12"),
    },
}

#: ``owner/repo[/path]@<40 hex digits>``.
_SHA_PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
#: A ``uses:`` line with its SHA pin and the release tag in a comment.
_USES_LINE = re.compile(r"^\s*(?:- )?uses: \S+@[0-9a-f]{40} # v\d[\w.-]*$")


def _load(name: str) -> dict[Any, Any]:
    """
    This function parses one workflow file.

    Args:
        name: The file name in ``.github/workflows``.

    Returns:
        The parsed YAML document.
    """
    text = (_WORKFLOWS / name).read_text(encoding="utf-8")
    data: dict[Any, Any] = yaml.safe_load(text)
    return data


def _triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    """
    This function returns a workflow's ``on:`` mapping.

    Args:
        workflow: A parsed workflow.

    Returns:
        The trigger mapping. PyYAML reads the bare key ``on`` as ``True``
        (YAML 1.1), so both spellings are looked up.
    """
    triggers: dict[str, Any] = workflow["on" if "on" in workflow else True]
    return triggers


def _steps(workflow: dict[Any, Any]) -> list[dict[str, Any]]:
    """
    This function collects the steps of every job, in file order.

    Args:
        workflow: A parsed workflow.

    Returns:
        Every step of every job.
    """
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def _step(workflow: dict[Any, Any], name: str) -> dict[str, Any]:
    """
    This function finds a step by its name.

    Args:
        workflow: A parsed workflow.
        name: The step's ``name``.

    Returns:
        The step.
    """
    (step,) = [s for s in _steps(workflow) if s.get("name") == name]
    return step


@pytest.mark.parametrize("name", sorted(_INPUTS))
def test_called_only_as_reusable_workflow(name: str) -> None:
    """This function checks that the shared workflows run only when another workflow calls them."""
    assert set(_triggers(_load(name))) == {"workflow_call"}


@pytest.mark.parametrize("name", sorted(_INPUTS))
def test_inputs_types_and_defaults(name: str) -> None:
    """This function checks that each declared input has the documented type and default, and is optional."""
    inputs = _triggers(_load(name))["workflow_call"]["inputs"]
    assert set(inputs) == set(_INPUTS[name])
    for key, (kind, default) in _INPUTS[name].items():
        spec = inputs[key]
        assert spec["type"] == kind, key
        assert spec["default"] == default, key
        assert type(spec["default"]) is type(default), key
        assert not spec.get("required", False), key
        assert spec["description"], key


@pytest.mark.parametrize("name", sorted(_INPUTS))
def test_reads_contents_and_takes_no_secrets(name: str) -> None:
    """This function checks that workflow-level permissions are read-only and no secret is declared or read."""
    workflow = _load(name)
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets" not in _triggers(workflow)["workflow_call"]
    assert "secrets." not in (_WORKFLOWS / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", sorted(_INPUTS))
def test_actions_pinned_to_commit(name: str) -> None:
    """This function checks that every ``uses:`` is a 40-hex commit SHA, with the release tag in a comment."""
    workflow = _load(name)
    uses = [step["uses"] for step in _steps(workflow) if "uses" in step]
    assert uses
    for ref in uses:
        assert _SHA_PINNED.match(ref), ref
    lines = (_WORKFLOWS / name).read_text(encoding="utf-8").splitlines()
    uses_lines = [line for line in lines if re.match(r"^\s*(?:- )?uses:", line)]
    assert len(uses_lines) == len(uses)
    for line in uses_lines:
        assert _USES_LINE.match(line), line


def test_pins_agree_across_workflows() -> None:
    """This function checks that an action is pinned to the same commit in every workflow of the repository."""
    pins: dict[str, set[str]] = {}
    for path in sorted(_WORKFLOWS.glob("*.yml")):
        for step in _steps(_load(path.name)):
            if "uses" in step:
                action, ref = step["uses"].split("@")
                pins.setdefault(action, set()).add(ref)
    assert pins
    assert {action: refs for action, refs in pins.items() if len(refs) > 1} == {}


@pytest.mark.parametrize("name", sorted(_INPUTS))
def test_checkout_does_not_persist_credentials(name: str) -> None:
    """This function checks that the checkout leaves no token in the working copy."""
    checkouts = [
        step
        for step in _steps(_load(name))
        if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert checkouts
    for step in checkouts:
        assert step["with"]["persist-credentials"] is False


def test_ci_runs_one_job_per_python_version() -> None:
    """This function checks that the matrix comes from ``python-versions`` and every uv command uses it."""
    workflow = _load("wrapper-ci.yml")
    (job,) = workflow["jobs"].values()
    assert job["strategy"]["matrix"]["python"] == (
        "${{ fromJSON(inputs.python-versions) }}"
    )
    assert job["strategy"]["fail-fast"] is False
    assert job["env"]["UV_PYTHON"] == "${{ matrix.python }}"
    default = _INPUTS["wrapper-ci.yml"]["python-versions"][1]
    assert json.loads(str(default)) == ["3.12"]


def test_ci_steps_match_the_wrapper_gate() -> None:
    """This function checks that the checks run in the wrappers' order, each as its own step."""
    workflow = _load("wrapper-ci.yml")
    runs = {
        step["name"]: step.get("run") for step in _steps(workflow) if "name" in step
    }
    assert list(runs) == [
        "Install uv",
        "Set up Python",
        "Install dependencies",
        "Ruff lint",
        "Ruff format check",
        "Codespell",
        "Deptry",
        "Docstring coverage (interrogate)",
        "Type check (mypy)",
        "Type check (ty)",
        "Wrapper layout (wrapkit.layout)",
        "Tests",
    ]
    assert runs["Ruff lint"] == "uv run ruff check --output-format=github ."
    assert runs["Ruff format check"] == "uv run ruff format --check ."
    assert runs["Deptry"] == "uv run deptry src"
    assert runs["Docstring coverage (interrogate)"] == (
        "uv run interrogate -c pyproject.toml src tests"
    )
    assert runs["Type check (mypy)"] == "uv run mypy"
    assert runs["Type check (ty)"] == "uv run ty check"
    assert runs["Tests"] == "uv run pytest"
    assert _step(workflow, "Install uv")["with"]["enable-cache"] is True


@pytest.mark.parametrize(
    ("step", "condition", "command"),
    [
        ("Type check (ty)", "inputs.ty", "uv run ty check"),
        (
            "Docstring coverage (interrogate)",
            "inputs.interrogate",
            "uv run interrogate -c pyproject.toml src tests",
        ),
        (
            "Wrapper layout (wrapkit.layout)",
            "inputs.layout-check",
            "uv run python -m wrapkit.layout check",
        ),
    ],
)
def test_ci_optional_steps_follow_their_input(
    step: str, condition: str, command: str
) -> None:
    """This function checks that ``ty``, ``interrogate`` and ``layout-check`` switch their own step."""
    found = _step(_load("wrapper-ci.yml"), step)
    assert found["if"] == condition
    assert found["run"] == command


def test_ci_inputs_reach_the_shell_through_env() -> None:
    """This function checks that string inputs are read from the environment, never pasted into a script."""
    workflow = _load("wrapper-ci.yml")
    for step in _steps(workflow):
        assert "${{" not in step.get("run", ""), step.get("name")
    install = _step(workflow, "Install dependencies")
    assert install["env"] == {"EXTRAS": "${{ inputs.extras }}"}
    assert "uv sync --locked --all-extras" in install["run"]
    codespell = _step(workflow, "Codespell")
    assert codespell["env"] == {"CODESPELL_PATHS": "${{ inputs.codespell-paths }}"}
    assert '[ -e "$path" ]' in codespell["run"]
    assert 'uv run codespell "${paths[@]}"' in codespell["run"]


def test_docs_build_and_deploy() -> None:
    """This function checks that the site builds with warnings as errors; only an asked-for push deploys."""
    workflow = _load("wrapper-docs.yml")
    jobs = workflow["jobs"]
    assert set(jobs) == {"build", "deploy"}
    build = _step(workflow, "Build docs (warnings are errors)")
    assert build["run"] == (
        "uv run sphinx-build -W --keep-going -b html docs docs/_build/html"
    )
    upload = _step(workflow, "Upload Pages artifact")
    deploy = jobs["deploy"]
    for condition in (upload["if"], deploy["if"]):
        assert condition.startswith("inputs.deploy && github.event_name == 'push'")
        assert "github.event.repository.default_branch" in condition
        assert "!github.event.repository.private" in condition
    assert deploy["needs"] == "build"
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
    assert "permissions" not in jobs["build"]
    assert deploy["environment"]["name"] == "github-pages"
