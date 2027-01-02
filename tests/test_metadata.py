"""This module tests that the package metadata, the citation file and the README agree."""

from __future__ import annotations  # For postponed evaluation of annotations

import tomllib  # For reading pyproject.toml
from pathlib import Path  # For the repository root

import yaml  # For reading CITATION.cff

import wrapkit  # For the version of the package

ROOT = Path(__file__).parents[1]


def test_citation_matches_the_package() -> None:
    """This function checks the version and keywords in CITATION.cff, and the version in the README."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    assert citation["version"] == project["version"] == wrapkit.__version__
    assert citation["keywords"] == project["keywords"]
    readme = (ROOT / "README.md").read_text("utf-8")
    assert f"*wrapkit* (v{wrapkit.__version__}) [Software]" in readme
