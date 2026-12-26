"""Tests for wrapkit._secrets: masking a secret however a URL, JSON, HTML or ``repr`` writes it."""

from __future__ import annotations  # For postponed evaluation of annotations

import html  # For the HTML spellings of a secret
import json  # For the JSON spellings of a secret
import re  # For matching parameter names
import time  # For the time a search takes
from typing import TYPE_CHECKING  # For the type-only import below
from urllib.parse import quote, quote_plus  # For the URL spellings of a secret

import pytest  # For parametrize

from wrapkit import _secrets  # ruff: ignore[import-private-name] - for its cache
from wrapkit._secrets import (  # ruff: ignore[import-private-name] - tests the private module itself
    holds_secret,  # For finding a secret in bytes
    mask_bytes,  # For masking bytes
    mask_text,  # For masking text
    named,  # For matching parameter names
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator  # For type hints

KEY = 'ab/cd+ef= gh"ij\\kl&é😀'
#: A key pasted over two lines, with other characters that have no place in one.
BROKEN = "ABCDEFGHIJ\nKLMNO\r\tPQ\x07RS\u200bT"
#: A client number.
NUMBER = "20250331"


@pytest.mark.parametrize(
    "spelled",
    [
        KEY,
        quote(KEY, safe=""),
        quote(KEY),
        quote(quote(KEY, safe=""), safe=""),
        quote_plus(KEY),
        quote(quote_plus(KEY), safe=""),
        quote(KEY, safe="").replace("%2F", "%2f").replace("%2B", "%2b"),
        json.dumps(KEY)[1:-1],
        json.dumps(KEY, ensure_ascii=False)[1:-1],
        json.dumps(KEY)[1:-1].replace("/", "\\/"),
        json.dumps(KEY)[1:-1].replace("/", "\\u002F").replace("+", "\\u002b"),
        repr(json.dumps(KEY)[1:-1].replace("/", "\\/"))[1:-1],
        ascii(KEY)[1:-1],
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


@pytest.mark.parametrize(
    "spelled",
    [
        BROKEN,
        repr(BROKEN)[1:-1],
        repr(BROKEN.encode())[2:-1],
        repr(repr(BROKEN)[1:-1])[1:-1],
        json.dumps(BROKEN)[1:-1],
        json.dumps(json.dumps(BROKEN)[1:-1])[1:-1],
        quote(BROKEN),
        html.escape(BROKEN).replace("\n", "&#10;").replace("\r", "&#xD;"),
    ],
)
def test_a_key_with_control_characters_is_masked(spelled: str) -> None:
    """
    This function checks that a key holding a line break is masked as Python and JSON quote it.

    Args:
        spelled (str): One way of writing the secret.
    """
    text = f"Illegal header value b'{spelled}'"
    assert mask_text(text, [BROKEN]) == "Illegal header value b'***'"
    assert mask_bytes(text.encode(), [BROKEN]) == b"Illegal header value b'***'"


@pytest.mark.parametrize(
    "spelled",
    [
        html.escape(KEY),
        html.escape(html.escape(KEY)),
        html.escape(html.escape(html.escape(KEY))),
        KEY.replace("&", "&#38;").replace("/", "&#x2F;").replace("+", "&#043;"),
        KEY.replace("&", "&#x26;").replace("/", "&#47;").replace("=", "&#x003d;"),
        KEY.replace("&", "&amp;").replace("/", "&sol;").replace("é", "&eacute;"),
        html.escape(KEY.replace("/", "\0")).replace("\0", "&amp;#x2F;"),
        json.dumps(html.escape(KEY))[1:-1].replace("&", "\\u0026"),
    ],
)
def test_a_key_in_an_html_page_is_masked(spelled: str) -> None:
    """
    This function checks that a secret is masked where a page writes it with HTML references.

    Args:
        spelled (str): One way of writing the secret.
    """
    page = f"<b>Bad key {spelled}</b> &amp; &#x2F;"
    assert mask_text(page, [KEY]) == "<b>Bad key ***</b> &amp; &#x2F;"
    assert mask_bytes(page.encode(), [KEY]) == b"<b>Bad key ***</b> &amp; &#x2F;"


@pytest.mark.parametrize("secret", ["pässwörd-1", "pass€word-1"])
def test_a_secret_with_an_accent_is_masked_as_bytes_are_shown(secret: str) -> None:
    """
    This function checks that a secret outside ASCII is masked in ``repr``, ``ascii`` and misread text.

    Args:
        secret (str): The secret.
    """
    shown = [
        repr(secret.encode())[2:-1],
        ascii(secret)[1:-1],
        secret.encode().decode("latin-1"),
    ]
    for spelled in shown:
        assert mask_text(f"<{spelled}>", [secret]) == "<***>"
    # The bytes of an answer: UTF-8, UTF-8 misread and encoded again, Latin-1.
    answers = [secret.encode(), secret.encode().decode("latin-1").encode()]
    if "ä" in secret:
        answers.append(secret.encode("latin-1"))
    for answer in answers:
        assert mask_bytes(b"<" + answer + b">", [secret]) == b"<***>"


@pytest.mark.parametrize(
    "text",
    [
        '{"value": 9120250331.5}',
        '{"value": 120250331}',
        '{"value": 202503312}',
        '{"value": 0.20250331}',
        '{"value": 0.202503314}',
        '{"value": 20250331.5, "x": 1}',
        '{"value": 20250331.05}',
        '{"value": 20250331e5}',
        '{"value": 1.20250331E+05}',
        "2020-01;20250331.25;1",
        "It was 20250331.5.",
        '{"value": 1020250331}',
        '{"value": 0.0020250331}',
        '{"value": 0020250331.5}',
        # Other numbers as they are read, whatever the server meant.
        '{"value": 20250331e0}',
        "https://h/1.20250331/data",
        "https://h/20250331.1",
    ],
)
def test_a_number_that_contains_a_number_secret_is_kept(text: str) -> None:
    """
    This function checks that a secret made of digits is not masked inside a longer number.

    Args:
        text (str): Recorded data without the secret.
    """
    assert mask_text(text, [NUMBER]) == text
    assert mask_bytes(text.encode(), [NUMBER]) == text.encode()
    assert not holds_secret(text.encode(), [NUMBER])


@pytest.mark.parametrize(
    "text",
    [
        "https://h/x?id=20250331&y=1",
        "https://h/20250331/x.json",
        "https://h/20250331.json",
        "https://node1.20250331.example.org/",
        "https://h/?q=%7B%22id%22%3A%2220250331%22%7D",
        "https://h/?next=%252220250331%2522",
        "https://h/?q=a%2020250331",
        '{"id": 20250331, "name": "x"}',
        '{"id":20250331.0}',
        '{"id": "20250331"}',
        "\\u002220250331\\u0022",
        "[20250331,20250332]",
        "Unknown client 20250331.",
        "client-20250331, client_20250331 and c20250331x",
        "X-Client-Id: -20250331",
        "1.2.20250331.4",
        "20250331.1a2b3c",
        "Unknown client 0020250331",
        '{"id": "0000020250331"}',
    ],
)
def test_a_number_secret_is_masked_as_a_value_of_its_own(text: str) -> None:
    """
    This function checks that a secret made of digits is masked in URLs, JSON and messages.

    Args:
        text (str): Text that holds the secret itself.
    """
    masked = text.replace(NUMBER, "***")
    assert mask_text(text, [NUMBER]) == masked
    assert mask_bytes(text.encode(), [NUMBER]) == masked.encode()
    assert holds_secret(text.encode(), [NUMBER])


@pytest.mark.parametrize(
    ("secret", "text"),
    [
        ('\\"' * 13, '\\\\\\"' * 12 + "\\\\!"),
        ('\\"' * 22, '\\"' * 21 + "\\!"),
        ("a" + "\\" * 8 + "b", "a" + "\\" * 30 + "!"),
        ("é" * 24, "é" * 23 + "!"),
        ("&" * 22, "&amp;amp;" * 21),
        ("%" * 22, "%2525" * 21),
    ],
    ids=[
        "escaped quotes",
        "quotes",
        "backslashes",
        "accents",
        "ampersands",
        "percents",
    ],
)
def test_a_near_miss_takes_no_time(secret: str, text: str) -> None:
    """
    This function checks that a text almost like a secret is not searched in every possible way.

    It takes about a millisecond. With two ways of matching each character it
    takes seconds, and twice as long with each further character.

    Args:
        secret (str): A secret that repeats an encoded character.
        text (str): The secret without its end.
    """
    # Builds the patterns, which is slow under coverage and no part of the search.
    mask_text(secret[:1], [secret])
    mask_bytes(secret[:1].encode(), [secret])
    start = time.process_time()  # not the time on the clock: other programs run too
    assert mask_text(text, [secret]) == text
    assert mask_bytes(text.encode(), [secret]) == text.encode()
    assert time.process_time() - start < 1


def test_many_secrets_are_not_compiled_again_for_each_line() -> None:
    """This function checks that only a secret whose letters and digits stand in a text costs a pattern."""
    secrets = [f"made-up/{number:06d}" for number in range(300)]
    compiled = _secrets._patterns.cache_info().misses
    for _ in range(2):
        assert mask_text(f"token={secrets[7]}", secrets) == "token=***"
        assert mask_bytes(b"no token", secrets) == b"no token"
        assert not holds_secret(b"no token", secrets)
    assert _secrets._patterns.cache_info().misses == compiled + 1


def test_a_secret_registered_by_another_thread_does_not_stop_a_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    This function checks that the secrets may change while they are put in order.

    Args:
        monkeypatch (pytest.MonkeyPatch): Adds a secret just after the module
            starts to go through them.
    """
    secrets = {KEY}

    def filter_late(keep: None, items: Iterable[str]) -> Iterator[str]:
        found = filter(keep, items)
        secrets.add("registered-meanwhile")
        return found

    monkeypatch.setattr(_secrets, "filter", filter_late, raising=False)
    assert mask_text(f"key {KEY}", secrets) == "key ***"


def test_parameter_names_match_as_written_and_encoded() -> None:
    """This function checks that a name matches at a word boundary, or anywhere if it starts with a symbol."""
    names = re.compile(named(["key", "$$app_token"]))
    assert names.findall("?key=1&api_key=2&$$app_token=3&%24%24app_token=4") == [
        "key",
        "$$app_token",
        "%24%24app_token",
    ]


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
