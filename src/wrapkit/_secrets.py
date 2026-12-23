"""This module finds and masks secrets in text and bytes, also where a server or library encoded them."""

from __future__ import annotations  # For postponed evaluation of annotations

import functools  # For compiling each secret's patterns once
import re  # For the patterns that match a secret's spellings
from typing import TYPE_CHECKING  # For the type-only import below

if TYPE_CHECKING:
    from collections.abc import Iterable  # For parameter type hints

#: What replaces a secret.
MASK = "***"


def _hex(digits: str) -> str:
    """
    This function returns a pattern for hexadecimal digits in either case.

    Args:
        digits (str): Lower-case digits, such as ``"2f"``.

    Returns:
        str: The pattern, such as ``"2[fF]"``.
    """
    return "".join(f"[{d}{d.upper()}]" if d.isalpha() else d for d in digits)


def _char(char: str) -> str:
    r"""
    This function returns a pattern for the ways one character of a secret is written.

    ASCII letters and digits are never encoded. Any other character may be
    percent-encoded (twice, in a URL inside a URL), written as a JSON
    ``\uXXXX`` escape, or, for a slash, a quote or a backslash, preceded by
    a backslash; a space may be a plus sign.

    Args:
        char (str): The character.

    Returns:
        str: The pattern.
    """
    if char.isascii() and char.isalnum():
        return char
    percent = "".join(
        f"%(?:25){{0,2}}{_hex(f'{byte:02x}')}"
        for byte in char.encode("utf-8", "surrogatepass")
    )
    units = char.encode("utf-16-be", "surrogatepass").hex()
    escaped = "".join(
        rf"\\{{1,2}}u{_hex(units[i : i + 4])}" for i in range(0, len(units), 4)
    )
    forms = [re.escape(char), percent, escaped]
    if char in "/\"'\\":
        forms.insert(0, rf"\\{{1,3}}{re.escape(char)}")
    if char == " ":
        forms.append(r"\+")
    return f"(?:{'|'.join(forms)})"


@functools.lru_cache(maxsize=256)
def _patterns(secret: str) -> tuple[re.Pattern[str], re.Pattern[bytes]]:
    """
    This function compiles the patterns that match a secret in text and in UTF-8 bytes.

    Args:
        secret (str): The secret.

    Returns:
        tuple[re.Pattern[str], re.Pattern[bytes]]: The two patterns.
    """
    source = "".join(map(_char, secret))
    return re.compile(source), re.compile(source.encode("utf-8", "surrogatepass"))


def _longest_first(secrets: Iterable[str]) -> list[str]:
    """
    This function orders secrets so that one containing a shorter one is masked whole.

    Args:
        secrets (Iterable[str]): The secrets.

    Returns:
        list[str]: The non-empty secrets, longest first.
    """
    return sorted(filter(None, secrets), key=len, reverse=True)


def mask_text(text: str, secrets: Iterable[str]) -> str:
    """
    This function masks secrets in text.

    Args:
        text (str): Any text.
        secrets (Iterable[str]): The secrets.

    Returns:
        str: The text with every spelling of each secret replaced by ``***``.
    """
    for secret in _longest_first(secrets):
        text = _patterns(secret)[0].sub(MASK, text)
    return text


def mask_bytes(data: bytes, secrets: Iterable[str]) -> bytes:
    """
    This function masks secrets in UTF-8 (or ASCII) bytes, such as an answer's body.

    Args:
        data (bytes): Any bytes.
        secrets (Iterable[str]): The secrets.

    Returns:
        bytes: The bytes with every spelling of each secret replaced by ``***``.
    """
    for secret in _longest_first(secrets):
        data = _patterns(secret)[1].sub(MASK.encode("ascii"), data)
    return data


def holds_secret(data: bytes, secrets: Iterable[str]) -> bool:
    """
    This function tells whether bytes hold a secret, in any of its spellings.

    Args:
        data (bytes): Any bytes.
        secrets (Iterable[str]): The secrets.

    Returns:
        bool: ``True`` if one of them is there.
    """
    return any(_patterns(secret)[1].search(data) for secret in _longest_first(secrets))
