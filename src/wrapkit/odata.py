"""
This module holds the query building and page parsing shared by the wrappers of OData JSON services.

Wrappers of OData services (versions 2, 3 and 4) each built ``$filter``
clauses by hand, quoted string literals their own way, paged with
``$top``/``$skip`` and read the rows out of ``value`` or ``d.results``. This
module holds that code once. It sends no request: a wrapper fetches the answer
with :mod:`wrapkit.http` and hands the decoded JSON (or its text) here.

What it covers:

* query options as ``(name, value)`` pairs (:func:`query`), checked against
  the OData version, and the ``$top``/``$skip`` arithmetic of client-side
  paging (:func:`next_page`);
* ``$filter`` expressions: values rendered as literals of the right version
  (:func:`literal`), property paths checked (:func:`path`), and small helpers
  that compose them (:func:`compare`, :func:`one_of`, :func:`contains`,
  :func:`all_of`, :func:`any_of`). A value given to these helpers is always
  quoted or rendered as a literal, so text from a user can never change the
  shape of a filter;
* answers: one page of a collection in any of the three JSON shapes
  (:func:`parse_page`: rows, the next link and the count), rows without their
  metadata (:func:`strip_metadata`, :func:`to_frame`) and the message of an
  error answer (:func:`error_message`).

What it does not do: read ``$metadata``, convert values by their declared
types (OData 2 and 3 send ``Edm.Int64`` and ``Edm.Decimal`` as strings; they
stay strings), or URL-encode anything. Pass the pairs as request parameters
(``requests`` and ``httpx`` encode them); a literal such as
``2024-06-01T00:00:00+02:00`` must not be pasted into a URL unencoded.

Errors in what a service sent are raised as :class:`ODataError` unless the
caller passes its own exception class (``error=UkTradeError``), and their
messages name the service (``source="HMRC"``), so a wrapper keeps the errors
its users already catch. Mistakes in the caller's own arguments raise
``ValueError`` or ``TypeError``.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For date and date-time literals
import decimal  # For Decimal number literals
import json  # For decoding JSON answers given as text
import math  # For rejecting non-finite numbers
import numbers  # For recognising integer and real literals
import re  # For the property-path and verbose-date patterns
import uuid  # For GUID literals
from collections.abc import Iterable, Mapping  # For spotting lists and JSON objects
from typing import TYPE_CHECKING, Any, NamedTuple  # For type hints and the Page tuple

import pandas as pd  # For the entity frames and verbose dates

from wrapkit._columns import keep_long_numbers  # For whole numbers floats round
from wrapkit._urls import next_page_link  # For checking the next link's host

if TYPE_CHECKING:
    from collections.abc import Sequence  # For type hints of option lists

__all__ = [
    "ODataError",
    "Page",
    "all_of",
    "any_of",
    "compare",
    "contains",
    "error_message",
    "literal",
    "next_page",
    "one_of",
    "parse_page",
    "path",
    "query",
    "strip_metadata",
    "to_frame",
]

# The OData versions this module speaks.
_VERSIONS = (2, 3, 4)
# OData 4, where the literals and several options differ from 2 and 3.
_V4 = 4

# The comparison operators of ``$filter``, the same in every version.
_OPERATORS = frozenset({"eq", "ne", "gt", "ge", "lt", "le"})

# One segment of a property path: an OData identifier (a letter or "_", then
# letters, digits or "_", at most 128 characters in all).
_SEGMENT = re.compile(r"[^\W\d]\w{0,127}")

# Edm.Int32's range: a bare integer literal outside it is an Edm.Int64, which
# OData 2 and 3 write with an "L" suffix.
_INT32 = range(-(2**31), 2**31)

# An OData 2 / 3 verbose date: milliseconds since 1970 (UTC), with an optional
# offset in minutes for Edm.DateTimeOffset.
_VERBOSE_DATE = re.compile(r"/Date\((-?\d+)(?:[+-]\d+)?\)/")

# The keys of an OData 2 expanded collection: {"results": [...], ...}.
_RESULTS_KEYS = frozenset({"results", "__count", "__next"})


class ODataError(RuntimeError):
    """This class signals that an OData service answered with an error, or with something that is not OData."""


# --------------------------------------------------------------------------- #
# Literals and paths
# --------------------------------------------------------------------------- #
def _version(version: int) -> int:
    """
    This function checks an OData version number.

    Args:
        version (int): 2, 3 or 4.

    Returns:
        int: The version.

    Raises:
        ValueError: If it is not 2, 3 or 4.
    """
    if isinstance(version, bool) or version not in _VERSIONS:
        msg = f"OData version must be 2, 3 or 4; got {version!r}."
        raise ValueError(msg)
    return version


def path(text: str) -> str:
    """
    This function checks a property path such as ``Name`` or ``Address/City``.

    Each segment must be an OData identifier: a letter or underscore, then
    letters, digits or underscores. Nothing else (spaces, quotes, operators,
    parentheses) gets through, so a path taken from user input cannot add to
    a filter.

    Args:
        text (str): The path, segments joined by ``/``.

    Returns:
        str: The path, without surrounding whitespace.

    Raises:
        ValueError: If it is not a property path.
    """
    stripped = str(text).strip()
    if not all(_SEGMENT.fullmatch(segment) for segment in stripped.split("/")):
        msg = (
            f"{text!r} is not an OData property path; use names of letters, "
            "digits and underscores, joined by '/' (Address/City)."
        )
        raise ValueError(msg)
    return stripped


def _quote(text: str) -> str:
    """
    This function quotes a string literal, doubling the single quotes inside it.

    Args:
        text (str): The text.

    Returns:
        str: ``'text'``.
    """
    return "'" + text.replace("'", "''") + "'"


def _instant(value: dt.datetime, version: int) -> str:
    """
    This function renders a date and time as a literal.

    Args:
        value (dt.datetime): The instant; aware or naive.
        version (int): The OData version.

    Returns:
        str: ``2024-06-01T12:00:00Z`` (OData 4), ``datetime'...'`` (naive) or
        ``datetimeoffset'...'`` (aware) for OData 2 and 3.

    Raises:
        ValueError: If it is naive and the version is 4.
    """
    offset = value.utcoffset()
    text = value.replace(tzinfo=None).isoformat()
    if offset is None:
        if version == _V4:
            msg = (
                f"{value!r} has no time zone; OData 4 compares date-times as "
                "Edm.DateTimeOffset, so pass an aware datetime "
                "(tzinfo=datetime.UTC) or a date."
            )
            raise ValueError(msg)
        return f"datetime'{text}'"
    suffix = "Z" if not offset else value.isoformat()[len(text) :]
    return f"{text}{suffix}" if version == _V4 else f"datetimeoffset'{text}{suffix}'"


def _number(value: object, version: int) -> str | None:
    """
    This function renders a number as a literal, or returns ``None`` if it is not one.

    Args:
        value (object): The value.
        version (int): The OData version.

    Returns:
        str | None: The literal, or ``None`` for anything but a number.

    Raises:
        ValueError: If it is NaN or infinite.
    """
    if isinstance(value, numbers.Integral):
        number = int(value)
        large = version < _V4 and number not in _INT32
        return f"{number}L" if large else str(number)
    if isinstance(value, decimal.Decimal | numbers.Real):
        if not math.isfinite(value):
            msg = f"{value!r} is not a finite number; OData filters cannot use it."
            raise ValueError(msg)
        if isinstance(value, decimal.Decimal):
            text = format(value, "f")
            return text if version == _V4 else f"{text}M"
        return repr(float(value))
    return None


def _temporal(value: object, version: int) -> str | None:
    """
    This function renders a date, a date and time or a GUID as a literal.

    Args:
        value (object): The value.
        version (int): The OData version.

    Returns:
        str | None: The literal, or ``None`` for any other value.

    Raises:
        ValueError: If it is ``NaT``.
    """
    if value is pd.NaT:
        msg = "NaT is not a date; to match a missing value, filter on None (null)."
        raise ValueError(msg)
    if isinstance(value, dt.datetime):
        return _instant(value, version)
    if isinstance(value, dt.date):
        day = value.isoformat()
        return day if version == _V4 else f"datetime'{day}T00:00:00'"
    if isinstance(value, uuid.UUID):
        return str(value) if version == _V4 else f"guid'{value}'"
    return None


def literal(value: object, *, version: int = 4) -> str:
    """
    This function renders a Python value as an OData literal for a ``$filter``.

    ============================  ========================  ===========================
    Value                         OData 4                   OData 2 and 3
    ============================  ========================  ===========================
    ``None``                      ``null``                  ``null``
    ``True``                      ``true``                  ``true``
    ``str`` (``it's``)            ``'it''s'``               ``'it''s'``
    ``int``                       ``5``                     ``5`` (``5000000000L``)
    ``float``                     ``2.5``                   ``2.5``
    ``Decimal``                   ``2.50``                  ``2.50M``
    ``date``                      ``2024-06-01``            ``datetime'2024-06-01T00:00:00'``
    naive ``datetime``            refused                   ``datetime'2024-06-01T12:00:00'``
    aware ``datetime``            ``2024-06-01T12:00:00Z``  ``datetimeoffset'...Z'``
    ``UUID``                      ``0f8f...``               ``guid'0f8f...'``
    ============================  ========================  ===========================

    Strings are always quoted, with their single quotes doubled, so text from
    a user stays one string literal whatever it contains.

    Args:
        value (object): The value.
        version (int): The OData version: 2, 3 or 4.

    Returns:
        str: The literal.

    Raises:
        TypeError: If the value has no OData literal here (a list, a time of
            day, a numpy bool).
        ValueError: If the version is unknown, the number is not finite, the
            date is ``NaT``, or a naive datetime is given for OData 4.
    """  # ruff: ignore[extraneous-docstring-exception] - ValueError comes from the helpers it calls
    version = _version(version)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _quote(value)
    text = _number(value, version)
    if text is None:
        text = _temporal(value, version)
    if text is None:
        msg = f"Cannot write {value!r} ({type(value).__name__}) as an OData literal."
        raise TypeError(msg)
    return text


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def compare(name: str, op: str, value: object, *, version: int = 4) -> str:
    """
    This function builds a comparison: ``Year ge 2020``, ``Name eq 'it''s'``.

    Args:
        name (str): The property path (checked by :func:`path`).
        op (str): ``eq``, ``ne``, ``gt``, ``ge``, ``lt`` or ``le``.
        value (object): The value (rendered by :func:`literal`).
        version (int): The OData version: 2, 3 or 4.

    Returns:
        str: The condition.

    Raises:
        ValueError: If the operator is unknown (or the path or value is
            refused, see :func:`path` and :func:`literal`).
    """
    operator = str(op).strip().lower()
    if operator not in _OPERATORS:
        msg = f"Unknown comparison {op!r}; use one of {', '.join(sorted(_OPERATORS))}."
        raise ValueError(msg)
    return f"{path(name)} {operator} {literal(value, version=version)}"


def all_of(*clauses: str | None) -> str:
    """
    This function joins conditions with ``and``, each in parentheses.

    Empty conditions and ``None`` are skipped, so optional conditions can be
    passed as they are. One condition is returned as it is.

    Args:
        *clauses (str | None): Conditions built by the helpers here, or
            trusted text. They are not checked.

    Returns:
        str: ``(a) and (b)``; an empty string when there is no condition.
    """
    return _join("and", clauses)


def any_of(*clauses: str | None) -> str:
    """
    This function joins conditions with ``or``, each in parentheses.

    Combine the result with others through :func:`all_of` or :func:`any_of`,
    which put it in parentheses; pasted next to an ``and`` by hand it would
    bind wrongly.

    Args:
        *clauses (str | None): Conditions, as for :func:`all_of`.

    Returns:
        str: ``(a) or (b)``; an empty string when there is no condition.
    """
    return _join("or", clauses)


def _join(word: str, clauses: Iterable[str | None]) -> str:
    """
    This function joins non-empty conditions with a logical operator.

    Args:
        word (str): ``and`` or ``or``.
        clauses (Iterable[str | None]): The conditions.

    Returns:
        str: The joined condition.
    """
    parts = [c.strip() for c in clauses if c and c.strip()]
    if len(parts) == 1:
        return parts[0]
    return f" {word} ".join(f"({p})" for p in parts)


def one_of(
    name: str, values: object, *, version: int = 4, in_operator: bool = False
) -> str:
    """
    This function builds the condition that a property equals one of several values.

    By default this is a chain of ``eq`` joined by ``or``, which every OData
    version reads. ``in_operator=True`` writes ``Name in ('a','b')`` instead:
    shorter, but ``in`` arrived in OData 4.01 and some 4.0 services refuse it.

    Args:
        name (str): The property path.
        values (object): The values; a string or other scalar is one value.
        version (int): The OData version: 2, 3 or 4.
        in_operator (bool): Use the ``in`` operator (OData 4 only).

    Returns:
        str: ``Name eq 'a'`` for one value, ``(Name eq 'a') or (Name eq 'b')``
        or ``Name in ('a','b')`` for several.

    Raises:
        ValueError: If there is no value, or ``in_operator`` is asked for
            OData 2 or 3.
    """
    version = _version(version)
    if in_operator and version < _V4:
        msg = f"OData {version} has no 'in' operator; leave in_operator off."
        raise ValueError(msg)
    items = (
        list(values)
        if isinstance(values, Iterable)
        and not isinstance(values, str | bytes | Mapping)
        else [values]
    )
    if not items:
        msg = f"No values to match {name!r} against."
        raise ValueError(msg)
    if len(items) == 1:
        return compare(name, "eq", items[0], version=version)
    if in_operator:
        literals = ",".join(literal(v, version=version) for v in items)
        return f"{path(name)} in ({literals})"
    return any_of(*(compare(name, "eq", v, version=version) for v in items))


def contains(
    name: str, text: str, *, version: int = 4, ignore_case: bool = False
) -> str:
    """
    This function builds the condition that a text property contains a substring.

    Args:
        name (str): The property path.
        text (str): The substring (quoted by :func:`literal`).
        version (int): The OData version: 2, 3 or 4.
        ignore_case (bool): Compare in lower case (``tolower``).

    Returns:
        str: ``contains(Name, 'x')`` (OData 4) or ``substringof('x', Name)``
        (OData 2 and 3).

    Raises:
        TypeError: If ``text`` is not a string.
    """
    version = _version(version)
    if not isinstance(text, str):
        msg = f"contains() looks for text; got {text!r}."
        raise TypeError(msg)
    target = f"tolower({path(name)})" if ignore_case else path(name)
    needle = literal(text.lower() if ignore_case else text, version=version)
    if version == _V4:
        return f"contains({target}, {needle})"
    return f"substringof({needle}, {target})"


# --------------------------------------------------------------------------- #
# Query options
# --------------------------------------------------------------------------- #
def _count_arg(value: int | None, name: str) -> str | None:
    """
    This function checks a ``top``/``skip`` argument.

    Args:
        value (int | None): A count of rows.
        name (str): The argument name, for the error message.

    Returns:
        str | None: The count as text, or ``None``.

    Raises:
        ValueError: If it is not a whole number of at least zero.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"{name} must be a whole number of at least 0; got {value!r}."
        raise ValueError(msg)
    return str(value)


def _items(value: str | Sequence[str] | None) -> list[str]:
    """
    This function splits a comma-separated option or a sequence into its items.

    Args:
        value (str | Sequence[str] | None): ``"A,B"`` or ``["A", "B"]``.

    Returns:
        list[str]: The non-empty items, stripped.
    """
    if value is None:
        return []
    parts = value.split(",") if isinstance(value, str) else value
    return [p.strip() for p in parts if p.strip()]


def _order_item(text: str) -> str:
    """
    This function checks one ``$orderby`` item: a path, then ``asc`` or ``desc`` if given.

    Args:
        text (str): ``Year`` or ``Year desc``.

    Returns:
        str: The item, direction in lower case.

    Raises:
        ValueError: If it is not a path with an optional direction.
    """
    name, _, direction = text.strip().partition(" ")
    direction = direction.strip().lower()
    if direction not in {"", "asc", "desc"}:
        msg = (
            f"{text!r} is not an $orderby item; use a property path, then asc or desc."
        )
        raise ValueError(msg)
    return f"{path(name)} {direction}" if direction else path(name)


def query(  # ruff: ignore[too-many-parameters] - one argument per OData query option
    *,
    version: int = 4,
    filter: str | None = None,  # ruff: ignore[builtin-parameter-shadowing] - mirrors the OData $filter option
    select: str | Sequence[str] | None = None,
    expand: str | Sequence[str] | None = None,
    orderby: str | Sequence[str] | None = None,
    top: int | None = None,
    skip: int | None = None,
    count: bool = False,
    apply: str | None = None,
    format: str | None = None,  # ruff: ignore[builtin-parameter-shadowing] - mirrors the OData $format option
) -> list[tuple[str, str]]:
    """
    This function builds the system query options of a request, as (name, value) pairs.

    Options left at their default are left out. ``select``, ``expand`` and
    ``orderby`` take a comma-separated string or a list; each item is checked
    as a property path (``*`` is allowed in ``select``; an ``orderby`` item
    may end in ``asc`` or ``desc``). An ``$expand`` with nested options
    (``Items($select=Id)``) is not checked here: add that pair yourself.

    Args:
        version (int): The OData version: 2, 3 or 4.
        filter (str | None): The ``$filter`` expression, built with
            :func:`compare` and the other helpers (not checked).
        select (str | Sequence[str] | None): Properties to return.
        expand (str | Sequence[str] | None): Navigation properties to expand.
        orderby (str | Sequence[str] | None): Sort order.
        top (int | None): Rows to return at most.
        skip (int | None): Rows to skip.
        count (bool): Ask for the total count: ``$count=true`` (OData 4) or
            ``$inlinecount=allpages`` (OData 2 and 3).
        apply (str | None): A ``$apply`` aggregation (OData 4 only; not
            checked).
        format (str | None): The ``$format`` value, such as ``json``.

    Returns:
        list[tuple[str, str]]: The options, in the order of the arguments.

    Raises:
        ValueError: If the version is unknown, ``top`` or ``skip`` is not a
            whole number of at least zero, an item is not a property path, or
            ``apply`` is given for OData 2 or 3.
    """
    version = _version(version)
    if apply and version < _V4:
        msg = f"OData {version} has no $apply; it is an OData 4 option."
        raise ValueError(msg)
    pairs: list[tuple[str, str | None]] = [
        ("$filter", filter.strip() if filter and filter.strip() else None),
        (
            "$select",
            ",".join(i if i == "*" else path(i) for i in _items(select)) or None,
        ),
        ("$expand", ",".join(path(i) for i in _items(expand)) or None),
        ("$orderby", ",".join(_order_item(i) for i in _items(orderby)) or None),
        ("$top", _count_arg(top, "top")),
        ("$skip", _count_arg(skip, "skip")),
    ]
    if count:
        pairs.append(
            ("$count", "true") if version == _V4 else ("$inlinecount", "allpages")
        )
    pairs += [("$apply", apply or None), ("$format", format or None)]
    return [(name, value) for name, value in pairs if value is not None]


def next_page(
    page_size: int, fetched: int, limit: int | None = None
) -> tuple[int, int] | None:
    """
    This function returns the ``$top`` and ``$skip`` of the next page of client-side paging.

    For services that page only when asked (``$top``/``$skip``). A wrapper
    loops until this returns ``None`` or a page comes back short::

        fetched = 0
        while page := odata.next_page(5000, fetched, limit):
            top, skip = page
            rows = fetch(odata.query(top=top, skip=skip)).rows
            fetched += len(rows)
            if len(rows) < top:
                break

    Services that page by themselves send a next link instead; follow
    :attr:`Page.next_url`.

    Args:
        page_size (int): Rows to ask for per page (at least 1).
        fetched (int): Rows received so far.
        limit (int | None): Rows wanted in all, or ``None`` for every row.

    Returns:
        tuple[int, int] | None: ``(top, skip)``, or ``None`` once ``limit``
        rows have been received.

    Raises:
        ValueError: If ``page_size`` is below 1, or ``fetched`` or ``limit``
            is not a whole number of at least zero.
    """
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        msg = f"page_size must be a whole number of at least 1; got {page_size!r}."
        raise ValueError(msg)
    _count_arg(fetched, "fetched")
    _count_arg(limit, "limit")
    want = page_size if limit is None else min(page_size, limit - fetched)
    return (want, fetched) if want > 0 else None


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
class Page(NamedTuple):
    """
    This class holds one page of an OData collection.

    Attributes:
        rows (list[dict[str, Any]]): The entities, as the service sent them
            (metadata included; see :func:`strip_metadata`).
        next_url (str | None): The absolute URL of the next page, or ``None``
            on the last page.
        total (int | None): The number of rows the whole query matches, when
            asked for (``count=True`` in :func:`query`) and sent.
    """

    rows: list[dict[str, Any]]
    next_url: str | None
    total: int | None


def _decode(payload: object, source: str, error: type[Exception]) -> object:
    """
    This function decodes JSON text and returns anything else (already decoded) as it is.

    Args:
        payload (object): JSON text (``str`` or ``bytes``) or decoded JSON.
        source (str): The service, for the error message.
        error (type[Exception]): The exception class to raise.

    Returns:
        object: The decoded JSON.

    Raises:
        error: If the text is not JSON, or nests too deeply for Python's
            parser.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    if not isinstance(payload, str | bytes):
        return payload
    try:
        return json.loads(payload)
    except RecursionError:
        msg = f"Unexpected answer from {source} (JSON nested too deeply to read)."
        raise error(msg) from None
    except ValueError as exc:
        text = (
            payload if isinstance(payload, str) else payload.decode("utf-8", "replace")
        )
        msg = f"Unexpected answer from {source} (not JSON): {text[:200]!r}"
        raise error(msg) from exc


def error_message(payload: object) -> str | None:
    """
    This function returns the message of an OData error answer, or ``None`` if it is not one.

    Reads OData 4 (``{"error": {"code", "message", "details"}}``), OData 2
    and 3 verbose (``{"error": {"code", "message": {"lang", "value"}}}``) and
    OData 3 JSON light (``{"odata.error": ...}``). Use it on the body of a
    failed request (HTTP 400 and the like) to raise a readable error.

    Args:
        payload (object): The answer: JSON text or decoded JSON.

    Returns:
        str | None: The message, with the code in parentheses when the service
        sent one and the messages of any ``details`` after a semicolon; ``None``
        when the payload is not an OData error (an HTML page, say).
    """
    try:
        data = _decode(payload, "", ODataError)
    except ODataError:
        return None
    if not isinstance(data, Mapping):
        return None
    body = data.get("error", data.get("odata.error"))
    if isinstance(body, str):
        return body.strip() or None
    if not isinstance(body, Mapping):
        return None
    message = _message_text(body.get("message"))
    details = body.get("details")
    extra = (
        [_message_text(d.get("message")) for d in details if isinstance(d, Mapping)]
        if isinstance(details, list)
        else []
    )
    text = "; ".join(m for m in [message, *extra] if m)
    code = str(body.get("code") or "").strip()
    if code:
        return f"{text} (code {code})" if text else f"code {code}"
    return text or None


def _message_text(message: object) -> str:
    """
    This function returns the text of an error message: a string or ``{"lang", "value"}``.

    Args:
        message (object): The ``message`` member.

    Returns:
        str: The text, empty if there is none.
    """
    if isinstance(message, Mapping):
        message = message.get("value")
    return str(message).strip() if message is not None else ""


def _total(value: object) -> int | None:
    """
    This function reads a count, sent as a number or (OData 2 and 3, IEEE754Compatible) a string.

    Args:
        value (object): The count member.

    Returns:
        int | None: The count, or ``None`` when it is missing or not a whole number.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def _member(data: Mapping[str, Any], *names: str) -> object:
    """
    This function returns the first of several members present in an object.

    Args:
        data (Mapping[str, Any]): The object.
        *names (str): The member names, in order of preference.

    Returns:
        object: Its value, or ``None`` when none is present.
    """
    return next((data[n] for n in names if n in data), None)


def parse_page(
    payload: object,
    *,
    url: str | None = None,
    source: str = "the service",
    error: type[Exception] = ODataError,
) -> Page:
    """
    This function reads one page of a collection from an OData JSON answer.

    Three shapes are read:

    * OData 4: ``value``, ``@odata.nextLink``, ``@odata.count`` (4.01 may
      drop the ``odata.`` prefix: ``@nextLink``, ``@count``);
    * OData 3 JSON light: ``value``, ``odata.nextLink``, ``odata.count``;
    * OData 2 and 3 verbose: ``d.results``, ``d.__next``, ``d.__count`` (or a
      bare array under ``d``).

    A relative next link is resolved as the OData 4 JSON format says: against
    the payload's context URL (``@odata.context``, ``odata.metadata``) if
    there is one, else against ``url``. The link must stay on the host and
    port of ``url``, since a wrapper sends the next request with its key; one
    on the same host that drops ``https`` for ``http`` is moved back to
    ``https``.

    Args:
        payload (object): The answer: JSON text or decoded JSON.
        url (str | None): The URL that was requested, to resolve a relative
            next link.
        source (str): The service, for error messages (``"HMRC"``).
        error (type[Exception]): The exception class to raise.

    Returns:
        Page: The rows, the next page's URL and the total count.

    Raises:
        error: If the answer is an OData error, is not JSON, is not a
            collection of objects, or links its next page on another host or
            with an address that cannot be read.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    data = _decode(payload, source, error)
    if (message := error_message(data)) is not None:
        msg = f"Error from {source}: {message}"
        raise error(msg)
    rows: object = None
    link: object = None
    total: object = None
    context: object = None
    if isinstance(data, Mapping) and "value" in data:
        rows = data["value"]
        link = _member(data, "@odata.nextLink", "@nextLink", "odata.nextLink")
        total = _member(data, "@odata.count", "@count", "odata.count")
        context = _member(data, "@odata.context", "@context", "odata.metadata")
    elif isinstance(data, Mapping) and isinstance(data.get("d"), Mapping):
        verbose = data["d"]
        rows, link, total = (
            verbose.get("results"),
            verbose.get("__next"),
            verbose.get("__count"),
        )
    elif isinstance(data, Mapping):
        rows = data.get("d")
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        shown = data if isinstance(payload, str | bytes) else payload
        try:
            start = str(shown)[:200]
        except RecursionError:
            start = "(nested too deeply to show)"
        msg = f"Unexpected answer from {source} (not an OData collection): {start!r}"
        raise error(msg)
    next_url = None
    if isinstance(link, str) and link:
        next_url = next_page_link(
            link,
            url,
            context=context if isinstance(context, str) else None,
            source=source,
            error=error,
        )
    return Page(rows, next_url, _total(total))


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
# How deep metadata is stripped from expanded entities; deeper values are kept
# as sent. Real answers nest a few levels; a hostile one could nest hundreds.
_MAX_DEPTH = 50


def _is_metadata(key: str) -> bool:
    """
    This function tells whether a member is metadata rather than a property.

    Property names are identifiers, so a name with ``@`` (an OData 4 or
    JSON light annotation), an ``odata.`` prefix or ``__metadata`` is not one.

    Args:
        key (str): The member name.

    Returns:
        bool: Whether to drop it.
    """
    return key == "__metadata" or key.startswith("odata.") or "@" in key


def _clean(value: object, depth: int = 0) -> object:
    """
    This function strips metadata from a nested value (an expanded entity or collection).

    Args:
        value (object): A property value.
        depth (int): How deep ``value`` is nested; below
            ``_MAX_DEPTH`` (50) levels a value is kept as it is, so a
            hostile answer cannot exhaust Python's recursion limit.

    Returns:
        object: The value without metadata; an OData 2 expanded collection
        (``{"results": [...]}``) becomes its list of entities.
    """
    if depth >= _MAX_DEPTH:
        return value
    if isinstance(value, Mapping):
        if (
            "results" in value
            and set(value) <= _RESULTS_KEYS
            and isinstance(value["results"], list)
        ):
            return [_clean(v, depth + 1) for v in value["results"]]
        return _strip(value, depth + 1)
    if isinstance(value, list):
        return [_clean(v, depth + 1) for v in value]
    return value


def strip_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    """
    This function returns an entity without its metadata, in expanded entities too.

    Drops annotations (``@odata.etag``, ``Name@odata.navigationLink``),
    JSON light ``odata.*`` members, OData 2 and 3 ``__metadata`` and deferred
    navigation properties (``{"__deferred": {"uri": ...}}``). An expanded
    OData 2 collection (``{"results": [...]}``) becomes its list. Property
    names and values are kept as sent.

    Args:
        row (Mapping[str, Any]): One entity.

    Returns:
        dict[str, Any]: Its properties.
    """
    return _strip(row, 0)


def _strip(row: Mapping[str, Any], depth: int) -> dict[str, Any]:
    """
    This function does the work of :func:`strip_metadata` for an entity nested ``depth`` levels deep.

    Args:
        row (Mapping[str, Any]): One entity.
        depth (int): How deep it is nested (``0`` for a top-level row).

    Returns:
        dict[str, Any]: Its properties.
    """
    return {
        key: _clean(value, depth)
        for key, value in row.items()
        if not _is_metadata(key)
        and not (isinstance(value, Mapping) and "__deferred" in value)
    }


def _verbose_dates(column: pd.Series) -> pd.Series | None:
    """
    This function converts a column of OData 2 / 3 verbose dates (``/Date(ms)/``), if it is one.

    Args:
        column (pd.Series): A text or object column.

    Returns:
        pd.Series | None: The instants as naive UTC ``datetime64``, or
        ``None`` when a value is not a verbose date (or there is none).
    """
    values = column.dropna()
    if values.empty or not all(
        isinstance(v, str) and _VERBOSE_DATE.fullmatch(v) for v in values
    ):
        return None
    # Whole numbers, with zeros in the gaps: missing values would make them
    # floats, and pandas 2 fails on some columns of those at random.
    found = [_VERBOSE_DATE.fullmatch(text) for text in column.fillna("")]
    millis = pd.Series(
        [int(m[1]) if m else 0 for m in found], index=column.index, dtype="int64"
    )
    try:
        dates = pd.to_datetime(millis, unit="ms")
    except pd.errors.OutOfBoundsDatetime:
        # pandas 2 reads into nanoseconds, which span 1677 to 2262, and .NET
        # writes an empty date as year 1 and an open end as year 9999.
        dates = millis.astype("datetime64[ms]").dt.as_unit("us")
    return dates.mask(column.isna())


def to_frame(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """
    This function puts entities in a DataFrame, one column per property.

    Metadata is dropped first (:func:`strip_metadata`). Columns follow the
    order in which the properties first appear and keep the service's names.
    A column whose every value is an OData 2 / 3 verbose date
    (``"/Date(1717200000000)/"``) becomes ``datetime64`` (naive, UTC; an
    ``Edm.DateTimeOffset``'s offset is dropped, the instant kept). Other
    values are left as the JSON gave them: ISO dates stay text, and so do the
    ``Edm.Int64`` and ``Edm.Decimal`` strings of OData 2 and 3, because only
    ``$metadata`` says what they are. Numbers take the type pandas gives them
    (whole numbers with a missing value are ``float64``), except whole
    numbers above 2**53 beside a missing value: those are ``Int64`` (Python
    integers past 64 bits), because floats would round them.

    Args:
        rows (Iterable[Mapping[str, Any]]): The entities, from one page or
            several (:attr:`Page.rows`).

    Returns:
        pd.DataFrame: The rows; an empty frame without columns for no rows.
    """
    entities = [strip_metadata(r) for r in rows]
    frame = keep_long_numbers(pd.DataFrame(entities), entities)
    for name, dtype in frame.dtypes.items():
        # Text columns are objects in pandas 2 and a string type in pandas 3.
        text = isinstance(dtype, pd.StringDtype) or pd.api.types.is_object_dtype(dtype)
        if text and (dates := _verbose_dates(frame[name])) is not None:
            frame[name] = dates
    return frame
