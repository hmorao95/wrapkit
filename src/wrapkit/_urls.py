"""This module compares the origins of URLs, so a key only goes where it belongs, and cleans URLs to record."""

from __future__ import annotations  # For postponed evaluation of annotations

import re  # For finding the host part of a URL as written
from typing import TYPE_CHECKING  # For the type-only import below
from urllib.parse import urlsplit  # For taking URLs apart

if TYPE_CHECKING:
    from urllib.parse import SplitResult  # For the split URL type hint

_DEFAULT_PORTS = {"http": 80, "https": 443}

# A URL's scheme (group 1), user info (group 2, up to its last "@") and host
# and port (group 3), as written.
_AUTHORITY = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)(?:([^/?#]*)@)?([^/?#]*)")

# Characters URL parsers disagree about in the host part of a URL: for
# "https://a\\@b/", urllib.parse reads the host "b" and urllib3 connects to "a".
_AMBIGUOUS = re.compile(r"[\\\x00-\x20\x7f]")

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _user_info(url: str) -> str | None:
    """
    This function returns the ``user:password`` part of a URL, as written.

    Args:
        url (str): The URL.

    Returns:
        str | None: The user info, or ``None`` when there is none.
    """
    match = _AUTHORITY.match(url)
    return match[2] if match else None


def without_user_info(url: str) -> str:
    """
    This function removes ``user:password@`` from a URL and leaves the rest as it is.

    Args:
        url (str): A URL, or a path.

    Returns:
        str: The URL without user info.
    """
    return _AUTHORITY.sub(r"\1\3", url, count=1) if _user_info(url) is not None else url


def _ambiguous_host(url: str) -> bool:
    """
    This function tells whether two URL parsers may read different hosts in a URL.

    Args:
        url (str): The URL.

    Returns:
        bool: ``True`` if its host part holds a backslash, a space or a
        control character.
    """
    match = _AUTHORITY.match(url)
    return match is not None and _AMBIGUOUS.search(match[0]) is not None


def _port(parts: SplitResult) -> int | None:
    """
    This function returns the port a URL connects to, its scheme's default when none is given.

    Args:
        parts (SplitResult): The URL, taken apart.

    Returns:
        int | None: The port, or ``None`` for an unknown scheme without one.
    """
    try:
        port = parts.port
    except ValueError:
        return None
    return port if port is not None else _DEFAULT_PORTS.get(parts.scheme.lower())


def leaves_origin(old: str, new: str) -> bool:
    """
    This function tells whether a request moving from ``old`` to ``new`` leaves the first URL's origin.

    It does when the host changes, when ``https`` falls back to plain
    ``http``, or when the port changes, except for the move from ``http`` on
    port 80 to ``https`` on port 443 of the same host, the rule ``requests``
    applies to the ``Authorization`` header. A URL whose host part holds a
    backslash, a space or a control character counts as leaving, because the
    HTTP library may connect to another host than the one read here.

    Args:
        old (str): The URL the request was sent to.
        new (str): The URL it moves to.

    Returns:
        bool: ``True`` if credentials should not follow.
    """
    if _ambiguous_host(new):
        return True
    a, b = urlsplit(old), urlsplit(new)
    if (a.hostname or "").lower() != (b.hostname or "").lower():
        return True
    scheme_a, scheme_b = a.scheme.lower(), b.scheme.lower()
    if scheme_a == "https" and scheme_b != "https":
        return True
    if (scheme_a, _port(a), scheme_b, _port(b)) == ("http", 80, "https", 443):
        return False
    return _port(a) != _port(b)


def same_origin_link(link: str, reference: str | None) -> str | None:
    """
    This function checks that a link a server sent (a next page, say) stays on the requested origin.

    A link on the same host that drops ``https`` for plain ``http`` (as a
    server behind a TLS proxy may write it) is moved back to ``https``. A
    link is refused, whatever its host, if it holds a control character, a
    backslash or a space in its host part, or a user name or password the
    request did not have.

    Args:
        link (str): The absolute link.
        reference (str | None): The URL that was requested; ``None`` or a
            relative one accepts any link.

    Returns:
        str | None: The link (on ``https`` if the request was), or ``None``
        if it points at another host or port, or is refused.
    """
    if not reference or not urlsplit(reference).hostname:
        return link
    if _CONTROL.search(link) or _user_info(link) not in {None, _user_info(reference)}:
        return None
    ref, parts = urlsplit(reference), urlsplit(link)
    if ref.scheme.lower() == "https" and parts.scheme.lower() == "http":
        upgraded = parts._replace(scheme="https")
        if parts.port in {None, 80}:
            upgraded = upgraded._replace(netloc=parts.netloc.removesuffix(":80"))
        parts = upgraded
        link = parts.geturl()
    return None if leaves_origin(reference, link) else link
