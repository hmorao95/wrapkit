"""Tests for wrapkit._urls: when a request leaves an origin, and which next links stay on it."""

from __future__ import annotations  # For postponed evaluation of annotations

import pytest  # For parametrize
from urllib3.util import parse_url  # For the host requests connects to

from wrapkit._urls import (  # ruff: ignore[import-private-name] - tests the private module itself
    leaves_origin,  # For the origin rule
    next_page_link,  # For the link of a next page
    same_origin_link,  # For the next-link rule
    without_user_info,  # For cleaning recorded URLs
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
        ("https://api.example.org/a", "https://evil.test\\@api.example.org/b", True),
        ("https://api.example.org/a", "https://api.example.org\t/b", True),
        ("https://api.example.org/a", "https://api.example.org/b\\c d", False),
        ("https://me:pw@api.example.org/a", "https://api.example.org/b", False),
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


@pytest.mark.parametrize(
    "link",
    [
        "https://evil.test\\@api.example.org/n",
        "https://evil.test\\.api.example.org@api.example.org/n",
        "https://user:pass@api.example.org/n",
        "https://user@api.example.org/n",
        "https://api.example.org/n\x00",
    ],
)
def test_same_origin_link_refuses_a_disguised_link(link: str) -> None:
    """
    This function checks that a link whose host parsers may read differently is refused.

    Args:
        link (str): The link a server sent.
    """
    assert same_origin_link(link, "https://api.example.org/v1") is None


def test_the_disguised_host_is_the_one_connected_to() -> None:
    """This function checks the reason for the backslash rule: urllib3 connects to the first host."""
    assert parse_url("https://evil.test\\@api.example.org/n").host == "evil.test"


def test_same_origin_link_keeps_the_requests_own_user_info() -> None:
    """This function checks that a link repeating the request's user info is followed, and only that one."""
    ref = "https://user:pass@api.example.org/v1"
    assert same_origin_link("https://user:pass@api.example.org/n", ref) == (
        "https://user:pass@api.example.org/n"
    )
    assert same_origin_link("https://api.example.org/n?a=x@y", ref) == (
        "https://api.example.org/n?a=x@y"
    )
    assert same_origin_link("https://other:pass@api.example.org/n", ref) is None


def test_next_page_link() -> None:
    """This function checks that a relative link is resolved against the context, else the request, and kept on its origin."""
    url = "https://api.example.org/v1/things?$top=2"

    def link(sent: str, requested: str | None, context: str | None = None) -> str:
        """This function returns the next link, with errors as ``LookupError``."""
        return next_page_link(
            sent, requested, context=context, source="S", error=LookupError
        )

    assert link("things?p=2", url) == "https://api.example.org/v1/things?p=2"
    assert link("b?p=2", url, "/v2/$metadata") == "https://api.example.org/v2/b?p=2"
    assert link("https://x.example/b", None) == "https://x.example/b"
    with pytest.raises(LookupError, match=r"S sent .* another host \(x.example\)"):
        link("https://x.example/b", url)
    for broken in ("http://[x/", "//api.example.org:99999/b", "https://a:b/"):
        for requested in (url, None):
            with pytest.raises(LookupError, match=r"S sent .* that is not a URL"):
                link(broken, requested)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://user:p@ss@x.org:8443/a?b=c@d", "https://x.org:8443/a?b=c@d"),
        ("https://user@x.org", "https://x.org"),
        ("https://x.org/a@b?c=d@e#f@g", "https://x.org/a@b?c=d@e#f@g"),
        ("a/path@b", "a/path@b"),
        ("", ""),
    ],
)
def test_without_user_info(url: str, expected: str) -> None:
    """
    This function checks that only the user info of a URL is removed.

    Args:
        url (str): The URL.
        expected (str): The URL without it.
    """
    assert without_user_info(url) == expected
