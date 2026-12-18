"""This module holds shared fixtures: no test may touch the real home directory."""

from __future__ import annotations  # For postponed evaluation of annotations

from pathlib import Path  # For patching Path.home and typing the fake home

import pytest  # For the autouse fixture and its argument types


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
