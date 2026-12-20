"""Tests for wrapkit._urls: when a request leaves an origin, and which next links stay on it."""

from __future__ import annotations  # For postponed evaluation of annotations

import pytest  # For parametrize

from wrapkit._urls import (  # ruff: ignore[import-private-name] - tests the private module itself
    leaves_origin,  # For the origin rule
    same_origin_link,  # For the next-link rule
)


@pytest.mark.parametrize(
    ("old", "new", "leaves"),
    [
        ("https://api.example.org/a", "https://api.example.org/b?x=1", False),
        ("https://API.example.org/a", "https://api.example.org:443/b", False),
        ("http://api.example.org/a", "https://api.example.org/b", False),
        ("https://api.example.org/a", "https://cdn.example.org/b", True),
        ("https://api.example.org/a", "http://api.example.org/b", True),
        ("https://api.example.org/a", "https://api.example.org:8443/b", True),
        ("http://api.example.org:8080/a", "https://api.example.org/b", True),
        ("http://api.example.org/a", "http://api.example.org:bad/b", True),
        ("ftp://files.example.org/a", "ftp://files.example.org/b", False),
    ],
)
def test_leaves_origin(old: str, new: str, *, leaves: bool) -> None:
    """This function checks the host, scheme and port rules, including the http-to-https upgrade."""
    assert leaves_origin(old, new) is leaves


def test_same_origin_link() -> None:
    """This function checks that a link stays on the requested origin, moved back to https when it dropped it."""
    ref = "https://api.example.org/v1/things?$top=2"
    assert same_origin_link("https://api.example.org/v1/things?p=2", ref) == (
        "https://api.example.org/v1/things?p=2"
    )
    assert same_origin_link("http://api.example.org/v1/things", ref) == (
        "https://api.example.org/v1/things"
    )
    assert same_origin_link("http://api.example.org:80/v1/things", ref) == (
        "https://api.example.org/v1/things"
    )
    assert same_origin_link("http://api.example.org:8080/x", ref) is None
    assert same_origin_link("https://evil.example/x", ref) is None
    assert same_origin_link("https://evil.example/x", None) == "https://evil.example/x"
    assert (
        same_origin_link("https://evil.example/x", "things") == "https://evil.example/x"
    )
