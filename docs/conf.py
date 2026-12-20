"""This module is the Sphinx configuration for the wrapkit documentation site."""

from __future__ import annotations  # For postponed evaluation of annotations

from importlib import metadata  # For the installed wrapkit version
from typing import Any  # For the type hint of the Sphinx application

from wrapkit import layout  # For the generated rule and configuration-key tables

project = "wrapkit"
author = "Hugo Morão"
copyright = "2026, Hugo Morão"  # ruff: ignore[builtin-variable-shadowing] - Sphinx requires this global name

try:
    release = metadata.version("wrapkit")
except metadata.PackageNotFoundError:  # pragma: no cover - not installed
    release = "0.0.0"
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # Google-style docstrings
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "myst_parser",  # Markdown pages
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# The README sections included in the pages link to each other by heading.
myst_heading_anchors = 3
# Each page is a README section under its own title, so a section's
# subheadings (### in the README) sit two levels below the page title.
suppress_warnings = ["myst.header"]

# Autodoc: render type hints in the description, document members in source order.
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autoclass_content = "both"
napoleon_google_docstring = True
napoleon_numpy_docstring = False
# Dataclass fields are listed under "Attributes:" in the docstring and are
# also members autodoc finds; render the docstring list as fields so each is
# documented once.
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "requests": ("https://requests.readthedocs.io/en/latest/", None),
}

html_theme = "pydata_sphinx_theme"
html_title = "wrapkit"
html_theme_options = {
    "github_url": "https://github.com/hmorao95/wrapkit",
    "navigation_with_keys": True,
}


def _layout_reference(app: object, docname: str, source: list[str]) -> None:  # ruff: ignore[unused-function-parameter] - Sphinx passes the app
    """
    This function replaces the ``<!-- layout-reference -->`` marker on the ``layout`` page.

    The marker becomes ``wrapkit.layout.reference_markdown()``: the rule
    table and the ``[tool.wrapkit.layout]`` key table.

    Args:
        app (object): The Sphinx application.
        docname (str): The page being read.
        source (list[str]): Its source, replaced in place.
    """
    if docname == "layout":
        source[0] = source[0].replace(
            "<!-- layout-reference -->", layout.reference_markdown()
        )


def setup(app: Any) -> None:  # ruff: ignore[any-type] - Sphinx is only in the docs group
    """
    This function connects ``_layout_reference`` to ``source-read``.

    The layout page then gets its tables from ``wrapkit.layout.RULES`` and
    ``CONFIG_KEYS``.

    Args:
        app (Any): The Sphinx application.
    """
    app.connect("source-read", _layout_reference)
