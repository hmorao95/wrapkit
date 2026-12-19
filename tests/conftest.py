"""This module holds shared fixtures: no test may touch the real home directory."""

from __future__ import annotations  # For postponed evaluation of annotations

from pathlib import Path  # For patching Path.home and typing the fake home

import pytest  # For the autouse fixture and its argument types

from wrapkit.provenance import session_recorder  # For emptying the process-wide log


@pytest.fixture(autouse=True)
def home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """
    This function redirects ``Path.home()`` to an empty per-test directory.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Source of the directory.
        monkeypatch (pytest.MonkeyPatch): Undoes the patch after the test.

    Returns:
        Path: The fake home directory.
    """
    fake = tmp_path_factory.mktemp("home")
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake))
    return fake


@pytest.fixture(autouse=True)
def no_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    This function keeps the caller's snapshot variables out of the tests and empties the session log.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the changes after the test.
    """
    monkeypatch.delenv("WRAPKIT_SNAPSHOT", raising=False)
    monkeypatch.delenv("WRAPKIT_SNAPSHOT_DIR", raising=False)
    session_recorder().clear()
