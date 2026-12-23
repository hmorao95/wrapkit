"""Tests for wrapkit._secrets: masking a secret however a URL or JSON writes it."""

from __future__ import annotations  # For postponed evaluation of annotations

import json  # For the JSON spellings of a secret
from urllib.parse import quote, quote_plus  # For the URL spellings of a secret

import pytest  # For parametrize

from wrapkit._secrets import (  # ruff: ignore[import-private-name] - tests the private module itself
    holds_secret,  # For finding a secret in bytes
    mask_bytes,  # For masking bytes
    mask_text,  # For masking text
)

KEY = 'ab/cd+ef= gh"ij\\kl&é😀'


@pytest.mark.parametrize(
    "spelled",
    [
        KEY,
        quote(KEY, safe=""),
        quote(KEY),
        quote(quote(KEY, safe=""), safe=""),
        quote_plus(KEY),
        quote(KEY, safe="").replace("%2F", "%2f").replace("%2B", "%2b"),
        json.dumps(KEY)[1:-1],
        json.dumps(KEY, ensure_ascii=False)[1:-1],
        json.dumps(KEY)[1:-1].replace("/", "\\/"),
        json.dumps(KEY)[1:-1].replace("/", "\\u002F").replace("+", "\\u002b"),
        repr(json.dumps(KEY)[1:-1].replace("/", "\\/"))[1:-1],
    ],
)
def test_every_spelling_is_masked(spelled: str) -> None:
    """
    This function checks that a secret is masked in text and bytes, and nothing around it.

    Args:
        spelled (str): One way of writing the secret.
    """
    text = f"before {spelled} after"
    assert mask_text(text, [KEY]) == "before *** after"
    data = text.encode("utf-8")
    assert mask_bytes(data, [KEY]) == b"before *** after"
    assert holds_secret(data, [KEY])


def test_other_text_is_left_alone() -> None:
    """This function checks that a similar text, no secret and an empty secret change nothing."""
    text = "ab/cd-ef= gh"
    assert mask_text(text, ["ab/cd+ef= gh"]) == text
    assert mask_text(text, []) == text
    assert mask_bytes(b"abc", [""]) == b"abc"
    assert not holds_secret(b"abc", ["abcd", ""])


def test_longer_secret_is_masked_whole() -> None:
    """This function checks that a secret containing a shorter one leaves no part behind."""
    assert mask_bytes(b"x name-pass y", ["name", "name-pass"]) == b"x *** y"
