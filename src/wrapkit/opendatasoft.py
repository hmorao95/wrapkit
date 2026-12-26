"""
This module provides helpers for open-data portals that run on Opendatasoft (Explore API v2.1).

Many public portals (energy operators, ministries, cities) publish their
datasets on Opendatasoft, and they all answer the same Explore API v2.1 under
``{portal}/api/explore/v2.1``. This module holds what a wrapper of such a
portal needs once: the endpoint URLs, the query parameters of the records and
exports endpoints with their documented limits, the quoting of values put in
ODSQL (the platform's query language), the paging arithmetic of the records
endpoint, and parsers from the decoded JSON answers to pandas frames.

It sends no request: a wrapper builds the URL and the parameters here, fetches
the answer with :mod:`wrapkit.http`, decodes the JSON and hands it back. It
knows no portal either: the wrapper passes its portal's base URL. It does not
cover the facets, attachments or catalog exports endpoints, nor geometry
literals.

ODSQL clauses (``select``, ``where``, ``group_by``, ``order_by``) are passed
to the service as the wrapper writes them. Any value that comes from a user
must go into a clause through :func:`literal` (or :func:`date_range`) and any
field name through :func:`field`, which quote and check them, so a user's
input cannot change the meaning of the clause.

Errors in what a portal sent are raised as :class:`OpendatasoftError` unless
the caller passes its own exception class (``error=PortalError``), and their
messages name the service (``source="the portal"``), so a wrapper keeps the
errors its users already catch.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For date literals and date-range bounds
import math  # For rejecting non-finite numbers
import numbers  # For recognising integer and real literals
import re  # For the field-name and dataset-id patterns
from collections.abc import Mapping  # For facet filters given as a mapping
from decimal import Decimal  # For writing floats without an exponent
from typing import TYPE_CHECKING, Any, NamedTuple  # For type hints, Query and Page
from urllib.parse import urlsplit  # For checking a portal's base URL

import pandas as pd  # For the record frames and missing values

from wrapkit._columns import (
    cells,  # For the values of a column as sent
    decimals,  # For float columns
    keep_long_numbers,  # For whole numbers floats round
    read_dates,  # For dates nanoseconds cannot hold
    whole_numbers,  # For integer columns
)

if TYPE_CHECKING:
    from collections.abc import Sequence  # For type hints of filter lists

__all__ = [
    "API_PATH",
    "EXPORT_FORMATS",
    "GROUPED_LIMIT",
    "LANGUAGES",
    "MAX_LIMIT",
    "WINDOW",
    "OpendatasoftError",
    "Page",
    "Query",
    "api_root",
    "catalog_url",
    "dataset_url",
    "date_range",
    "export_params",
    "export_url",
    "field",
    "field_types",
    "literal",
    "needs_export",
    "pages",
    "parse_catalog",
    "parse_export",
    "parse_records",
    "raise_for_error",
    "records_params",
    "records_url",
]

#: The path of the Explore API v2.1 under a portal's address.
API_PATH = "/api/explore/v2.1"

#: The most records one page of the records endpoint returns.
MAX_LIMIT = 100
#: How far the records endpoint pages: ``offset + limit`` may not pass it.
WINDOW = 10_000
#: The most groups one page returns with a ``group_by``, which is also how far
#: ``offset + limit`` may go then.
GROUPED_LIMIT = 20_000

#: The formats of the dataset exports endpoint.
EXPORT_FORMATS = frozenset(
    {
        "csv",
        "fgb",
        "geojson",
        "gpx",
        "json",
        "jsonl",
        "jsonld",
        "kml",
        "n3",
        "ov2",
        "parquet",
        "rdfxml",
        "shp",
        "turtle",
        "xlsx",
    }
)

#: The values the ``lang`` parameter accepts.
LANGUAGES = frozenset(
    {"ar", "ca", "de", "en", "es", "eu", "fr", "it", "nl", "pt", "sv"}
)

# The records endpoint's page size when no limit is sent.
_DEFAULT_LIMIT = 10

# The first HTTP status that is an error.
_HTTP_ERROR = 400

# A field name: letters, digits and underscores (the platform's rule).
_FIELD = re.compile(r"^[A-Za-z0-9_]+$")

# A dataset id: letters, digits, "_", "-" and ".", with "@domain" after it on
# a dataset federated from another portal.
_DATASET = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*(?:@[A-Za-z0-9_.\-]+)?$")

# Field types whose values are converted, and the catalog metadata that is.
_CONVERTED = frozenset({"boolean", "date", "datetime", "double", "int"})
_CATALOG_TYPES = {
    "records_count": "int",
    "modified": "datetime",
    "data_processed": "datetime",
    "metadata_processed": "datetime",
}


class OpendatasoftError(RuntimeError):
    """This class signals that an Opendatasoft portal sent an error or an answer of the wrong shape."""


# --------------------------------------------------------------------------- #
# URLs
# --------------------------------------------------------------------------- #
def api_root(base: str) -> str:
    """
    This function returns the Explore API v2.1 root of a portal.

    Args:
        base (str): The portal's address (``https://data.example.org``),
            with or without a trailing slash or :data:`API_PATH`.

    Returns:
        str: ``https://data.example.org/api/explore/v2.1``.

    Raises:
        ValueError: If it is not an http(s) address without query or fragment.
    """
    parts = urlsplit(base)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.netloc
        or parts.query
        or parts.fragment
    ):
        msg = f"{base!r} is not a portal address such as https://data.example.org."
        raise ValueError(msg)
    root = base.rstrip("/")
    return root if root.endswith(API_PATH) else root + API_PATH


def catalog_url(base: str) -> str:
    """
    This function returns the URL that lists a portal's datasets.

    Args:
        base (str): The portal's address (see :func:`api_root`).

    Returns:
        str: ``.../api/explore/v2.1/catalog/datasets``.
    """
    return f"{api_root(base)}/catalog/datasets"


def dataset_url(base: str, dataset_id: str) -> str:
    """
    This function returns the URL of one dataset's description (metadata and fields).

    Args:
        base (str): The portal's address (see :func:`api_root`).
        dataset_id (str): The dataset id (``power-demand``).

    Returns:
        str: ``.../api/explore/v2.1/catalog/datasets/<dataset_id>``.
    """
    return f"{catalog_url(base)}/{_dataset_id(dataset_id)}"


def records_url(base: str, dataset_id: str) -> str:
    """
    This function returns the URL of a dataset's records endpoint (pages of JSON records).

    Args:
        base (str): The portal's address (see :func:`api_root`).
        dataset_id (str): The dataset id.

    Returns:
        str: ``.../catalog/datasets/<dataset_id>/records``.
    """
    return f"{dataset_url(base, dataset_id)}/records"


def export_url(base: str, dataset_id: str, fmt: str = "json") -> str:
    """
    This function returns the URL that exports a dataset whole in one format.

    Args:
        base (str): The portal's address (see :func:`api_root`).
        dataset_id (str): The dataset id.
        fmt (str): One of :data:`EXPORT_FORMATS` (``json``, ``csv``,
            ``parquet``...).

    Returns:
        str: ``.../catalog/datasets/<dataset_id>/exports/<fmt>``.

    Raises:
        ValueError: If the format is not one of :data:`EXPORT_FORMATS`.
    """
    if fmt not in EXPORT_FORMATS:
        msg = f"Unknown export format {fmt!r}; use one of {', '.join(sorted(EXPORT_FORMATS))}."
        raise ValueError(msg)
    return f"{dataset_url(base, dataset_id)}/exports/{fmt}"


def _dataset_id(dataset_id: str) -> str:
    """
    This function checks a dataset id before it goes into a URL path.

    Args:
        dataset_id (str): The id.

    Returns:
        str: The same id.

    Raises:
        ValueError: If it is not a dataset id.
    """
    if not isinstance(dataset_id, str) or not _DATASET.fullmatch(dataset_id):
        msg = (
            f"{dataset_id!r} is not a dataset id (letters, digits, '_', '-' and "
            "'.', such as power-demand)."
        )
        raise ValueError(msg)
    return dataset_id


# --------------------------------------------------------------------------- #
# ODSQL
# --------------------------------------------------------------------------- #
def field(name: str) -> str:
    r"""
    This function returns a field name as an ODSQL identifier, in back quotes.

    The quotes let a field named like a keyword (``date``, ``year``) or made
    of digits be used anywhere.

    Args:
        name (str): The field name, as the portal spells it.

    Returns:
        str: The name in back quotes: :literal:`\`date\`` for ``date``.

    Raises:
        ValueError: If it is not a field name (letters, digits and
            underscores only).
    """
    if not isinstance(name, str) or not _FIELD.fullmatch(name):
        msg = f"{name!r} is not a field name (letters, digits and underscores only)."
        raise ValueError(msg)
    return f"`{name}`"


def literal(value: object) -> str:
    """
    This function returns a Python value as an ODSQL literal.

    Strings are put in double quotes, with a backslash before each backslash
    and double quote they hold (ODSQL's escape character), dates and datetimes
    become ``date'...'`` literals in ISO 8601 (a naive datetime goes without
    an offset, so pass an aware one to be exact), numbers are written in
    plain decimal notation, ``True``/``False`` become ``true``/``false`` and
    ``None`` becomes ``null``.

    Args:
        value (object): A ``str``, ``bool``, integer, real number,
            ``datetime.date``, ``datetime.datetime`` (or ``pd.Timestamp``),
            or ``None``.

    Returns:
        str: The literal, such as ``"Paris"`` or ``date'2024-01-01'``.

    Raises:
        ValueError: If a number is not finite or a timestamp is ``NaT``.
        TypeError: If the value has another type.
    """
    if value is None:
        return "null"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            msg = f"{value!r} is not a finite number."
            raise ValueError(msg)
        return format(Decimal(repr(number)), "f")
    if isinstance(value, dt.date):
        if pd.isna(value):
            msg = "NaT is not a date."
            raise ValueError(msg)
        return f"date'{value.isoformat()}'"
    msg = f"Cannot write {type(value).__name__} {value!r} as an ODSQL literal."
    raise TypeError(msg)


def date_range(
    name: str,
    start: dt.date | str | None = None,
    end: dt.date | str | None = None,
) -> str:
    """
    This function returns a ``where`` condition keeping a date field within [start, end).

    Args:
        name (str): The date or datetime field.
        start (dt.date | str | None): The first day or instant kept (a
            ``date``, ``datetime`` or ISO 8601 text), or ``None`` for no
            lower bound.
        end (dt.date | str | None): The first day or instant left out, or
            ``None`` for no upper bound.

    Returns:
        str: Such as ``(`date` >= date'2024-01-01' AND `date` <
        date'2024-02-01')``; the parentheses keep it whole next to an ``OR``.

    Raises:
        ValueError: If both bounds are ``None`` or a text bound is not an
            ISO 8601 date or datetime.
    """
    ident = field(name)
    parts = []
    if start is not None:
        parts.append(f"{ident} >= {literal(_bound(start, 'start'))}")
    if end is not None:
        parts.append(f"{ident} < {literal(_bound(end, 'end'))}")
    if not parts:
        msg = "Give start, end or both."
        raise ValueError(msg)
    return parts[0] if len(parts) == 1 else f"({' AND '.join(parts)})"


def _bound(value: dt.date | str, name: str) -> dt.date:
    """
    This function reads one bound of :func:`date_range`.

    Args:
        value (dt.date | str): A date, a datetime or ISO 8601 text.
        name (str): The argument name, for the error message.

    Returns:
        dt.date: A ``date`` for a date-only text, else a ``datetime``.

    Raises:
        ValueError: If the text is not an ISO 8601 date or datetime.
    """
    if not isinstance(value, str):
        return value
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        pass
    try:
        return dt.datetime.fromisoformat(value)
    except ValueError as exc:
        msg = f"{name}={value!r} is not an ISO 8601 date or datetime (2024-01-31)."
        raise ValueError(msg) from exc


# --------------------------------------------------------------------------- #
# Query parameters
# --------------------------------------------------------------------------- #
class Query(NamedTuple):
    """
    This class holds the filtering context of a records or exports request.

    The clauses are ODSQL written by the wrapper: put user values in them
    with :func:`literal` and :func:`field`. The same query serves the records
    and the exports endpoint, which differ only in paging.

    Attributes:
        select (str | None): The ``select`` clause (``field1, field2``).
        where (str | Sequence[str] | None): A ``where`` clause, or several,
            which the portal combines with AND.
        group_by (str | None): The ``group_by`` clause.
        order_by (str | None): The ``order_by`` clause (``date desc``).
        refine (Mapping[str, str | int] | Sequence[tuple[str, str | int]] | None):
            Facet values to keep, as facet name to value or as (name, value)
            pairs; one ``refine=facet:value`` parameter each.
        exclude (Mapping[str, str | int] | Sequence[tuple[str, str | int]] | None):
            Facet values to leave out, in the same form.
        lang (str | None): One of :data:`LANGUAGES`, for formatted text.
        timezone (str | None): The time zone of datetimes in the answer
            (``Europe/Paris``); the portal uses UTC by default.
    """

    select: str | None = None
    where: str | Sequence[str] | None = None
    group_by: str | None = None
    order_by: str | None = None
    refine: Mapping[str, str | int] | Sequence[tuple[str, str | int]] | None = None
    exclude: Mapping[str, str | int] | Sequence[tuple[str, str | int]] | None = None
    lang: str | None = None
    timezone: str | None = None


def records_params(
    query: Query | None = None, *, limit: int | None = None, offset: int | None = None
) -> list[tuple[str, str]]:
    """
    This function returns the parameters of one records request, checked against the limits.

    Without a ``group_by`` a page holds at most :data:`MAX_LIMIT` records and
    ``offset + limit`` may not pass :data:`WINDOW`; with one, both go up to
    :data:`GROUPED_LIMIT`. Past that, use the exports endpoint.

    Args:
        query (Query | None): The filtering context, or ``None`` for none.
        limit (int | None): The page size, or ``None`` for the portal's
            default (10).
        offset (int | None): The index of the first record, or ``None`` for 0.

    Returns:
        list[tuple[str, str]]: (name, value) pairs; ``where``, ``refine`` and
        ``exclude`` may repeat.

    Raises:
        ValueError: If the limit or offset is out of range, or a facet or
            language is not valid.
    """
    query = query or Query()
    grouped = query.group_by is not None
    max_limit = GROUPED_LIMIT if grouped else MAX_LIMIT
    window = GROUPED_LIMIT if grouped else WINDOW
    if limit is not None and not 0 <= limit <= max_limit:
        msg = f"limit={limit} is out of range; the records endpoint takes 0 to {max_limit}."
        raise ValueError(msg)
    if offset is not None and offset < 0:
        msg = f"offset={offset} is negative."
        raise ValueError(msg)
    end = (offset or 0) + (_DEFAULT_LIMIT if limit is None else limit)
    if end > window:
        msg = (
            f"offset + limit = {end} passes the records endpoint's window of {window}; "
            "use the exports endpoint for more."
        )
        raise ValueError(msg)
    paging = [("limit", str(limit))] if limit is not None else []
    if offset is not None:
        paging.append(("offset", str(offset)))
    return _clauses(query) + paging + _options(query)


def export_params(
    query: Query | None = None, *, limit: int | None = None
) -> list[tuple[str, str]]:
    """
    This function returns the parameters of an exports request.

    The exports endpoint has no page window: it returns every matching
    record unless given a limit. It takes no offset.

    Args:
        query (Query | None): The filtering context, or ``None`` for none.
        limit (int | None): The most records to return, ``-1`` or ``None``
            for all.

    Returns:
        list[tuple[str, str]]: (name, value) pairs; ``where``, ``refine`` and
        ``exclude`` may repeat.

    Raises:
        ValueError: If the limit is below -1, or a facet or language is not
            valid.
    """
    query = query or Query()
    if limit is not None and limit < -1:
        msg = f"limit={limit} is out of range; use -1 (all) or more."
        raise ValueError(msg)
    paging = [("limit", str(limit))] if limit is not None else []
    return _clauses(query) + paging + _options(query)


def _clauses(query: Query) -> list[tuple[str, str]]:
    """
    This function returns the ODSQL clauses of a query as parameters.

    Args:
        query (Query): The query.

    Returns:
        list[tuple[str, str]]: ``select``, ``where`` (one per clause),
        ``group_by`` and ``order_by``, those that are set.
    """
    wheres = [query.where] if isinstance(query.where, str) else list(query.where or ())
    params = [("select", query.select)] if query.select is not None else []
    params += [("where", w) for w in wheres]
    params += [
        (k, v)
        for k, v in (("group_by", query.group_by), ("order_by", query.order_by))
        if v is not None
    ]
    return params


def _options(query: Query) -> list[tuple[str, str]]:
    """
    This function returns the facet filters, language and time zone of a query as parameters.

    Args:
        query (Query): The query.

    Returns:
        list[tuple[str, str]]: ``refine`` and ``exclude`` (one per facet
        value), then ``lang`` and ``timezone``, those that are set.

    Raises:
        ValueError: If the language is not one of :data:`LANGUAGES`.
    """
    params = _facets("refine", query.refine) + _facets("exclude", query.exclude)
    if query.lang is not None:
        if query.lang not in LANGUAGES:
            msg = f"lang={query.lang!r} is not supported; use one of {', '.join(sorted(LANGUAGES))}."
            raise ValueError(msg)
        params.append(("lang", query.lang))
    if query.timezone is not None:
        params.append(("timezone", query.timezone))
    return params


def _facets(
    name: str, values: Mapping[str, str | int] | Sequence[tuple[str, str | int]] | None
) -> list[tuple[str, str]]:
    """
    This function returns ``refine`` or ``exclude`` parameters, one per facet value.

    Args:
        name (str): ``refine`` or ``exclude``.
        values (Mapping[str, str | int] | Sequence[tuple[str, str | int]] | None):
            Facet name to value, or (name, value) pairs.

    Returns:
        list[tuple[str, str]]: ``(name, "facet:value")`` pairs.

    Raises:
        ValueError: If a facet name is not a field name or a value is empty.
        TypeError: If a value is not text or an integer.
    """
    pairs = list(values.items()) if isinstance(values, Mapping) else list(values or ())
    params = []
    for facet, value in pairs:
        if not isinstance(facet, str) or not _FIELD.fullmatch(facet):
            msg = f"{name}: {facet!r} is not a facet name (letters, digits and underscores only)."
            raise ValueError(msg)
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            msg = f"{name}: the value of {facet!r} must be text or an integer, not {value!r}."
            raise TypeError(msg)
        if isinstance(value, str) and not value:
            msg = f"{name}: the value of {facet!r} is empty."
            raise ValueError(msg)
        params.append((name, f"{facet}:{value}"))
    return params


# --------------------------------------------------------------------------- #
# Paging
# --------------------------------------------------------------------------- #
class Page(NamedTuple):
    """
    This class holds one page of the records endpoint.

    Attributes:
        offset (int): The index of its first record.
        limit (int): How many records it asks for.
    """

    offset: int
    limit: int


def needs_export(total: int, *, grouped: bool = False) -> bool:
    """
    This function tells whether a result may be too long for the records endpoint's window.

    With a ``group_by`` it always may. ``total_count`` then never passes
    :data:`GROUPED_LIMIT`, and portals have been seen to count only the
    groups in the answer (100 for a page of 100 out of 296), so it cannot
    show that no group is left out. The exports endpoint returns every group.

    Args:
        total (int): The ``total_count`` of the query.
        grouped (bool): Whether the query has a ``group_by``.

    Returns:
        bool: ``True`` if the records endpoint cannot page through all of it,
        or the total cannot tell, so the wrapper should use the exports
        endpoint.
    """
    return grouped or total > WINDOW


def pages(total: int, *, limit: int = MAX_LIMIT, grouped: bool = False) -> list[Page]:
    """
    This function returns the pages that read a result of ``total`` records.

    The last page asks only for the records left, so no page passes the
    window.

    Args:
        total (int): The ``total_count`` of the query.
        limit (int): The page size, at most :data:`MAX_LIMIT`.
        grouped (bool): Whether the query has a ``group_by``. It is refused
            then, because its total does not tell how many pages there are.

    Returns:
        list[Page]: The pages in order; none for an empty result.

    Raises:
        ValueError: If the query is grouped, the total is negative or the
            limit out of range, or if the result does not fit the window (see
            :func:`needs_export`).
    """
    if grouped:
        msg = (
            "The total_count of a query with a group_by may leave groups out; "
            "use the exports endpoint."
        )
        raise ValueError(msg)
    if not 1 <= limit <= MAX_LIMIT:
        msg = f"limit={limit} is out of range; use 1 to {MAX_LIMIT}."
        raise ValueError(msg)
    if total < 0:
        msg = f"total={total} is negative."
        raise ValueError(msg)
    if needs_export(total):
        msg = (
            f"{total} records do not fit the records endpoint's window of {WINDOW}; "
            "use the exports endpoint."
        )
        raise ValueError(msg)
    return [Page(start, min(limit, total - start)) for start in range(0, total, limit)]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
def raise_for_error(
    data: object,
    *,
    status: int | None = None,
    source: str = "the service",
    error: type[Exception] = OpendatasoftError,
) -> None:
    """
    This function raises the error a portal reported, if it reported one.

    The portal answers a bad request with ``{"error_code": ..., "message":
    ...}`` and an exhausted quota with ``{"errorcode": ..., "error": ...,
    "call_limit": ..., "limit_time_unit": ..., "reset_time": ...}``.

    Args:
        data (object): The decoded JSON answer.
        status (int | None): The HTTP status, if known; any status of 400 or
            more raises even when the answer is not an error message.
        source (str): The service, for the message (``"the portal"``).
        error (type[Exception]): The exception class to raise.

    Raises:
        error: If the answer is an error message or the status is 400 or
            more.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    detail = _error_text(data)
    http = f" HTTP {status}" if status is not None else ""
    if detail is not None:
        msg = f"{_capital(source)} answered{http}: {detail}"
        raise error(msg)
    if status is not None and status >= _HTTP_ERROR:
        msg = f"{_capital(source)} answered{http}: {str(data)[:200]!r}"
        raise error(msg)


def _error_text(data: object) -> str | None:
    """
    This function returns the text of a portal's error message, or ``None`` if it is not one.

    Args:
        data (object): The decoded JSON answer.

    Returns:
        str | None: Such as ``ODSQL query is malformed: ... (ODSQLError)``.
    """
    if not isinstance(data, dict):
        return None
    if "error_code" in data and "message" in data:
        return f"{data['message']} ({data['error_code']})"
    if "errorcode" in data and "error" in data:
        quota = []
        if data.get("call_limit") is not None:
            unit = data.get("limit_time_unit")
            quota.append(
                f"call limit {data['call_limit']}" + (f" per {unit}" if unit else "")
            )
        if data.get("reset_time"):
            quota.append(f"resets at {data['reset_time']}")
        return f"{data['error']} ({'; '.join(quota)})" if quota else str(data["error"])
    return None


def _capital(text: str) -> str:
    """
    This function capitalises the first letter of a source name for the start of a sentence.

    Args:
        text (str): Such as ``"the service"``.

    Returns:
        str: ``"The service"``.
    """
    return text[:1].upper() + text[1:]


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def parse_records(
    data: object,
    *,
    types: Mapping[str, str] | None = None,
    source: str = "the service",
    error: type[Exception] = OpendatasoftError,
) -> tuple[int, pd.DataFrame]:
    """
    This function reads one page of the records endpoint.

    Columns keep the field names the portal sent. Nested values (a
    ``geo_point_2d`` as ``{"lat": ..., "lon": ...}``, multivalued fields)
    stay as Python objects.

    Args:
        data (object): The decoded JSON answer.
        types (Mapping[str, str] | None): Field name to the type the portal
            declares (see :func:`field_types`); ``date`` becomes a naive
            timestamp, ``datetime`` a UTC timestamp, ``int`` ``Int64``,
            ``double`` float and ``boolean`` ``boolean``. ``None`` converts
            nothing. In a column that is not converted, whole numbers above
            2**53 beside a missing value are ``Int64``, because the floats
            pandas uses there would round them.
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        tuple[int, pd.DataFrame]: The ``total_count`` of the query and the
        page's records, one row each. With a ``group_by`` the count may cover
        only the groups on this page: a page as long as its limit may have
        left some out (see :func:`needs_export`).

    Raises:
        error: If the answer is an error message or not a records page, or a
            declared type does not fit the values.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    total, rows = _page(data, source, error)
    return total, _frame(rows, types, source, error)


def parse_export(
    data: object,
    *,
    types: Mapping[str, str] | None = None,
    source: str = "the service",
    error: type[Exception] = OpendatasoftError,
) -> pd.DataFrame:
    """
    This function reads a JSON export (``exports/json``), a list of records.

    Args:
        data (object): The decoded JSON answer.
        types (Mapping[str, str] | None): Field name to declared type, as in
            :func:`parse_records`.
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        pd.DataFrame: One row per record, columns as the portal named them.

    Raises:
        error: If the answer is an error message or not a list of records, or
            a declared type does not fit the values.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    raise_for_error(data, source=source, error=error)
    if not isinstance(data, list):
        msg = f"Unexpected answer from {source} (not a list of records): {str(data)[:200]!r}"
        raise error(msg)
    return _frame(data, types, source, error)


def parse_catalog(
    data: object,
    *,
    source: str = "the service",
    error: type[Exception] = OpendatasoftError,
) -> tuple[int, pd.DataFrame]:
    """
    This function reads one page of a portal's catalog (``catalog/datasets``).

    Each row is a dataset: ``dataset_id``, ``has_records``, then the
    dataset's default metadata under the names the portal uses (``title``,
    ``description``, ``modified``, ``records_count``, ``publisher``,
    ``license``, ``theme``, ``keyword``...). ``records_count`` is ``Int64``;
    ``modified``, ``data_processed`` and ``metadata_processed`` are UTC
    timestamps; the rest is kept as sent. The fields of each dataset are left
    out: read them with :func:`field_types`.

    Args:
        data (object): The decoded JSON answer.
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        tuple[int, pd.DataFrame]: The ``total_count`` of datasets matched and
        the page's datasets.

    Raises:
        error: If the answer is an error message or not a catalog page.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    total, items = _page(data, source, error)
    if not all(isinstance(item, dict) and "dataset_id" in item for item in items):
        msg = f"Unexpected answer from {source} (a dataset without a dataset_id)."
        raise error(msg)
    rows = [
        {
            "dataset_id": item["dataset_id"],
            "has_records": item.get("has_records"),
            **((item.get("metas") or {}).get("default") or {}),
        }
        for item in items
    ]
    return total, _frame(rows, _CATALOG_TYPES, source, error)


def field_types(
    dataset: object,
    *,
    source: str = "the service",
    error: type[Exception] = OpendatasoftError,
) -> dict[str, str]:
    """
    This function returns the declared type of each field of a dataset.

    Args:
        dataset (object): A dataset as the dataset endpoint (or one item of
            the catalog) sends it, with its ``fields`` list.
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        dict[str, str]: Field name to type (``text``, ``int``, ``double``,
        ``date``, ``datetime``, ``geo_point_2d``...), in the dataset's order.

    Raises:
        error: If the answer is an error message or has no list of fields.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    raise_for_error(dataset, source=source, error=error)
    fields = dataset.get("fields") if isinstance(dataset, dict) else None
    if not isinstance(fields, list) or not all(
        isinstance(f, dict) and "name" in f for f in fields
    ):
        msg = f"Unexpected answer from {source} (not a dataset with fields): {str(dataset)[:200]!r}"
        raise error(msg)
    return {str(f["name"]): str(f.get("type", "")) for f in fields}


def _page(data: object, source: str, error: type[Exception]) -> tuple[int, list[Any]]:
    """
    This function checks a paged answer (records or catalog) and returns its parts.

    Args:
        data (object): The decoded JSON answer.
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        tuple[int, list[Any]]: ``total_count`` and ``results``.

    Raises:
        error: If the answer is an error message or not a page.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    raise_for_error(data, source=source, error=error)
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("total_count"), int)
        or not isinstance(data.get("results"), list)
    ):
        msg = f"Unexpected answer from {source} (not a page of results): {str(data)[:200]!r}"
        raise error(msg)
    return data["total_count"], data["results"]


def _frame(
    rows: list[Any],
    types: Mapping[str, str] | None,
    source: str,
    error: type[Exception],
) -> pd.DataFrame:
    """
    This function builds a frame from records and converts the columns of declared types.

    Args:
        rows (list[Any]): The records, each a JSON object.
        types (Mapping[str, str] | None): Field name to declared type.
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        pd.DataFrame: One row per record.

    Raises:
        error: If a record is not an object or a declared type does not fit.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    if not all(isinstance(row, dict) for row in rows):
        msg = f"Unexpected answer from {source} (a record is not a JSON object)."
        raise error(msg)
    frame = keep_long_numbers(pd.DataFrame(rows), rows)
    for name, kind in (types or {}).items():
        if name in frame.columns and kind in _CONVERTED:
            try:
                frame[name] = _convert(cells(rows, name), kind)
            except (TypeError, ValueError, OverflowError) as exc:
                msg = f"{_capital(source)} sent {kind} field {name!r} with values that are not {kind}: {exc}"
                raise error(msg) from exc
    return frame


def _convert(column: pd.Series, kind: str) -> pd.Series:
    """
    This function converts a column to the pandas type of a declared field type.

    Args:
        column (pd.Series): The values as decoded from JSON (an object
            column).
        kind (str): One of ``boolean``, ``date``, ``datetime``, ``double``,
            ``int``.

    Returns:
        pd.Series: The converted values.
    """
    if kind == "date":
        return read_dates(column)
    if kind == "datetime":
        return read_dates(column, utc=True)
    if kind == "double":
        return decimals(column)
    if kind == "int":
        return whole_numbers(column)
    return column.astype("boolean")
