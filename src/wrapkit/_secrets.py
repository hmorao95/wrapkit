r"""
This module finds and masks secrets in text and bytes, also where a server or library encoded them.

A secret is recognised in these spellings:

* as it is, also as Latin-1 bytes, or as text whose UTF-8 bytes were read as
  Latin-1;
* percent-encoded in either case, up to three times over; a space also as ``+``;
* with backslash escapes, up to three times over: JSON's ``\/``, ``\"``,
  ``\n`` and ``\u002f``, and the ``\n``, ``\x2f`` and ``\U0001f600`` that
  Python's ``repr`` writes, for ``bytes`` too (the HTTP libraries quote a
  header they refuse that way);
* with HTML references, decimal, hexadecimal or named (``&#47;``, ``&#x2F;``,
  ``&sol;``), up to three times over, also where JSON writes the ``&`` as
  ``\u0026``.

ASCII letters and digits are never encoded by any of these, so they match
only themselves. Not recognised: a secret in base64 (a Basic
``Authorization`` header), compressed, in another case or cut in two; one
whose ``+`` a server read as a space and repeats so; and, in bytes, any
secret in a UTF-16 answer.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import functools  # For compiling each secret's patterns once
import re  # For the patterns that match a secret's spellings
from html.entities import html5  # For the names of HTML references
from typing import TYPE_CHECKING  # For the type-only import below

if TYPE_CHECKING:
    from collections.abc import Iterable  # For parameter type hints

#: What replaces a secret.
MASK = "***"

#: The letters JSON and ``repr`` write after a backslash for a control character.
_SHORT_ESCAPES = {"\b": "b", "\t": "t", "\n": "n", "\f": "f", "\r": "r"}

# A search that fails after n characters with two ways of matching each would
# try all 2**n combinations, so the patterns below avoid a second way. One is
# left where the secret itself holds the text of an escaped backslash (\u005c,
# \x5c or \&#92;): with some twenty of them a search can take seconds.

# The backslashes before an escaped character: one, or up to seven when the
# text was escaped three times.
_BACKSLASHES = r"\\\\{0,6}"


def _hex(digits: str) -> str:
    """
    This function returns a pattern for hexadecimal digits in either case.

    Args:
        digits (str): Lower-case digits, such as ``"2f"``.

    Returns:
        str: The pattern, such as ``"2[fF]"``.
    """
    return "".join(f"[{d}{d.upper()}]" if d.isalpha() else d for d in digits)


@functools.lru_cache(maxsize=256)
def _reference(char: str) -> str:
    """
    This function returns a pattern for what follows the ``&`` of an HTML reference.

    Args:
        char (str): The character referred to.

    Returns:
        str: The pattern: a decimal, hexadecimal or named reference, where
        the ``&`` itself may have been escaped again as ``&amp;``.
    """
    forms = [rf"#0*{ord(char)}", rf"#[xX]0*{_hex(f'{ord(char):x}')}"]
    forms += [name[:-1] for name in html5 if html5[name] == char and name[-1] == ";"]
    return f"(?:amp;){{0,2}}(?:{'|'.join(forms)});"


def _char(char: str, *, escaped: bool) -> str:
    r"""
    This function returns a pattern for the ways one character of a secret is written.

    Args:
        char (str): The character, not a backslash (see :func:`_run`).
        escaped (bool): A backslash of the secret stands before it. The
            pattern of that backslash also takes the ones that escape this
            character, so they are left out here.

    Returns:
        str: The pattern. Each of its forms starts with a literal character,
        which most often lets ``re`` find candidates fast in a long text.
    """
    if char.isascii() and char.isalnum():
        return char
    encoded = [char.encode("utf-8", "surrogatepass")]
    if "\x7f" < char <= "\xff":
        encoded.append(char.encode("latin-1"))
    reference = _reference(char)
    # What follows the backslash of an escape. A character outside the first
    # 65,536 is two \uXXXX escapes, or one of eight digits.
    units = char.encode("utf-16-be", "surrogatepass").hex(" ", 2).split()
    escapes = [f"u0026{reference}"]
    escapes.append(_BACKSLASHES.join(f"u{_hex(unit)}" for unit in units))
    escapes += [_BACKSLASHES.join(f"x{_hex(f'{b:02x}')}" for b in e) for e in encoded]
    if len(units) > 1:
        escapes.append(f"U{_hex(f'{ord(char):08x}')}")
    if char in _SHORT_ESCAPES:
        escapes.append(_SHORT_ESCAPES[char])
    if char in "/\"'" and not escaped:
        escapes.append(char)
    # The plain character comes last, so that a secret ending in "%" or "&"
    # is masked with the whole of "%25" or "&amp;".
    forms = ["".join(f"%(?:25){{0,2}}{_hex(f'{b:02x}')}" for b in e) for e in encoded]
    if char == " ":
        forms += [r"\+", "%(?:25){0,2}2[bB]"]
    forms.append(f"&{reference}")
    forms.append(f"{'' if escaped else _BACKSLASHES}(?:{'|'.join(escapes)})")
    misread = encoded[0].decode("latin-1")
    if misread != char:
        forms.append(re.escape(misread))
    plain = re.escape(char)
    if len(encoded) > 1:
        # Also the Latin-1 byte. In text it is the same character again, so
        # "(?>" keeps the first of the two and never tries the other.
        plain = rf"(?>{plain}|\x{ord(char):02x})"
    return f"(?:{'|'.join([*forms, plain])})"


def _run(count: int) -> str:
    r"""
    This function returns a pattern for the ways a run of backslashes in a secret is written.

    The run is matched as a whole, with any further backslashes that escape
    it or the character after it, whatever their exact number.

    Args:
        count (int): How many backslashes the secret has in a row.

    Returns:
        str: The pattern: plain or escaped backslashes, or each written
        ``\u005c``, ``\x5c``, ``%5C`` or ``&#92;``.
    """
    reference = _reference("\\")
    unit = (
        rf"(?:\\\\{{0,{8 * count - 1}}}+(?:u005[cC]|x5[cC]|u0026{reference})?"
        rf"|%(?:25){{0,2}}5[cC]|&{reference})"
    )
    return f"{unit}{unit}{{0,{count}}}"


def _number(digits: str) -> str:
    r"""
    This function returns a pattern for a secret made only of digits, such as a client number.

    Any longer number may hold the same digits, and masking them there would
    destroy recorded data. So the secret is left alone next to another digit,
    and where it is the whole or the decimal part of a decimal number, or is
    followed by an exponent. It is masked where the number is the secret
    itself (``20250331``, ``20250331.0``, or padded as ``0020250331``), after
    a minus sign, which is as often a hyphen, and next to a letter, an
    underscore or any other sign.

    ``20250331e0``, and ``1.20250331`` or ``20250331.1`` in a path, read as
    other numbers and are left alone, although a server might mean the secret.

    Args:
        digits (str): The secret.

    Returns:
        str: The pattern. It starts with the digits themselves, by which
        ``re`` finds candidates fast in a long text; what stands before them
        is checked by looking back over them.
    """
    this = f"[0-9]{{{len(digits)}}}"
    # A digit before the secret may be the end of an escape: %22 or \u0022
    # for a quote. The "%" or the backslash may be encoded again.
    escapes = ("%", "%25", "%2525", "x", "u[0-9a-fA-F]{2}")
    starts = [f"{escape}[0-9a-fA-F][0-9]" for escape in escapes]
    # Or a zero that pads it, unless the zeros follow a decimal point.
    starts += [rf"(?<![0-9])(?<![0-9]\.)0{{{zeros}}}" for zeros in range(1, 13)]
    before = "|".join(f"(?<={start}{this})" for start in starts)
    exponent = "[eE][+-]?[0-9]++"
    # A number ends here: "20250331.5" does, but "20250331.5.7" and
    # "20250331.5ab" are not numbers, and may be an identifier with the secret.
    end = r"(?![.-]?\w)"
    fraction = rf"\.(?!0++(?![0-9]))[0-9]++(?:{exponent})?"
    return (
        rf"{digits}(?![0-9])(?:(?<![0-9]{this})|{before})"
        rf"(?!(?<=[0-9]\.{this})(?:{exponent})?{end})"
        rf"(?!(?<![0-9]\.{this})(?:{fraction}|{exponent}){end})"
    )


def spelled(text: str) -> str:
    """
    This function returns a pattern for the ways a text is written, as the module lists them.

    Args:
        text (str): A secret, or the name of a parameter that carries one.

    Returns:
        str: The pattern, for ``str``, or for UTF-8 ``bytes`` once encoded.
    """
    parts = []
    escaped = False
    for run, char in re.findall(r"(\\+)|([^\\])", text):
        parts.append(_run(len(run)) if run else _char(char, escaped=escaped))
        escaped = bool(run)
    return "".join(parts)


def named(names: Iterable[str]) -> str:
    r"""
    This function returns a pattern for any of the given parameter names.

    Args:
        names (Iterable[str]): Parameter names, such as ``"api_key"`` or
            ``"$$app_token"``.

    Returns:
        str: The pattern, for ``str``, or for UTF-8 ``bytes`` once encoded.
        A name that starts with a letter, a digit or an underscore matches
        only at a word boundary, so ``key`` does not match inside
        ``api_key``; one that starts with a symbol matches anywhere.
    """
    forms = [
        spelled(name) if re.match(r"\W", name) else rf"\b{spelled(name)}"
        for name in sorted(set(names))
    ]
    return f"(?:{'|'.join(forms)})"


@functools.lru_cache(maxsize=4096)
def _core(secret: str) -> tuple[str, bytes]:
    """
    This function returns the longest run of ASCII letters and digits in a secret.

    The run is never encoded, so a text without it does not hold the secret in
    any spelling and needs no search with the slower patterns. Without this
    test, a client with more secrets than :func:`_patterns` remembers (one
    that gets a new token every hour, say) would compile the patterns of all
    of them again for every log line.

    Args:
        secret (str): The secret.

    Returns:
        tuple[str, bytes]: The run, as text and as bytes; empty if there is none.
    """
    run = max(re.findall(r"[0-9A-Za-z]+", secret), key=len, default="")
    return run, run.encode("ascii")


@functools.lru_cache(maxsize=256)
def _patterns(secret: str) -> tuple[re.Pattern[str], re.Pattern[bytes]]:
    """
    This function compiles the patterns that match a secret in text and in UTF-8 bytes.

    Args:
        secret (str): The secret.

    Returns:
        tuple[re.Pattern[str], re.Pattern[bytes]]: The two patterns.
    """
    number = secret.isascii() and secret.isdigit()
    source = _number(secret) if number else spelled(secret)
    return re.compile(source), re.compile(source.encode("utf-8", "surrogatepass"))


def _longest_first(secrets: Iterable[str]) -> list[str]:
    """
    This function orders secrets so that one containing a shorter one is masked whole.

    Args:
        secrets (Iterable[str]): The secrets.

    Returns:
        list[str]: The non-empty secrets, longest first.
    """
    # Copied first, in one step: another thread may be registering a secret.
    return sorted(filter(None, tuple(secrets)), key=len, reverse=True)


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
        if _core(secret)[0] in text:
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
        if _core(secret)[1] in data:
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
    return any(
        _core(secret)[1] in data and _patterns(secret)[1].search(data)
        for secret in _longest_first(secrets)
    )
