"""This module compares the origins of URLs, so a key is only sent where the request started."""

from __future__ import annotations  # For postponed evaluation of annotations

from typing import TYPE_CHECKING  # For the type-only import below
from urllib.parse import urlsplit  # For taking URLs apart

if TYPE_CHECKING:
    from urllib.parse import SplitResult  # For the split URL type hint

_DEFAULT_PORTS = {"http": 80, "https": 443}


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
    applies to the ``Authorization`` header.

    Args:
        old (str): The URL the request was sent to.
        new (str): The URL it moves to.

    Returns:
        bool: ``True`` if credentials should not follow.
    """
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
    server behind a TLS proxy may write it) is moved back to ``https``.

    Args:
        link (str): The absolute link.
        reference (str | None): The URL that was requested; ``None`` or a
            relative one accepts any link.

    Returns:
        str | None: The link (on ``https`` if the request was), or ``None``
        if it points at another host or port.
    """
    if not reference or not urlsplit(reference).hostname:
        return link
    ref, parts = urlsplit(reference), urlsplit(link)
    if ref.scheme.lower() == "https" and parts.scheme.lower() == "http":
        upgraded = parts._replace(scheme="https")
        if parts.port in {None, 80}:
            upgraded = upgraded._replace(netloc=parts.netloc.removesuffix(":80"))
        parts = upgraded
        link = parts.geturl()
    return None if leaves_origin(reference, link) else link
