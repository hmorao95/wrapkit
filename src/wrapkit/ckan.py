"""
This module provides helpers for data portals that run CKAN's Action API and its DataStore.

A CKAN portal answers every call at ``{base}/api/3/action/{action}`` with the
same envelope: ``{"success": true, "result": ...}`` or ``{"success": false,
"error": {"__type": ..., ...}}``. Tabular resources loaded into the DataStore
are read with ``datastore_search`` (filters, paging) or, where the portal
allows it, ``datastore_search_sql`` (one PostgreSQL ``SELECT``). This module
holds the code the wrappers of such portals share: action URLs, unwrapping
the envelope, ``package_search`` and ``datastore_search`` query parameters
(checked against CKAN's documented maximums), quoting of SQL literals and
identifiers, and parsers that turn package metadata and DataStore results
into typed pandas frames.

It sends no request: a wrapper fetches the JSON with :mod:`wrapkit.http`,
decodes it and hands it here. Query parameters come back as a list of
(name, value) string pairs, the form :func:`wrapkit.log.loggable` takes. It
covers reading only: no actions that create or change data, no API keys, and
DataStore records in the ``objects`` or ``lists`` format, not ``csv`` or
``tsv``.

Errors a portal reports, and answers that are not what CKAN sends, are raised
as :class:`CKANError` unless the caller passes its own exception class
(``error=GridDataError``), and their messages name the portal
(``source="the grid data portal"``), so a wrapper keeps the errors its users
already catch. Bad arguments raise ``TypeError`` (a list where a number
goes) or ``ValueError`` (a negative offset, a limit over the maximum, an
identifier PostgreSQL cannot hold).

Column and field names are kept as the portal sends them. DataStore columns
are converted only where the portal declares their type (see
:func:`parse_datastore`).
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For writing dates as SQL literals
import decimal  # For writing Decimal numbers as SQL literals
import json  # For encoding the filters and the query object as JSON
import math  # For rejecting non-finite floats
import numbers  # For recognising integers and real numbers, NumPy's included
import re  # For the pattern that checks action names
from collections.abc import Mapping  # For recognising JSON objects in answers
from typing import TYPE_CHECKING, Any, NamedTuple  # For type hints and DatastorePage

import pandas as pd  # For the metadata and DataStore frames

from wrapkit._columns import (
    EXACT,  # For the numbers floats hold exactly
    cells,  # For the values of a column as sent
    decimals,  # For float columns
    keep_long_numbers,  # For whole numbers floats round
    read_dates,  # For dates nanoseconds cannot hold
    whole_numbers,  # For integer columns
)
from wrapkit._urls import next_page_link  # For checking the next link's host

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence  # For type hints

__all__ = [
    "MAX_LIMIT",
    "MAX_ROWS",
    "CKANError",
    "DatastorePage",
    "action_url",
    "datastore_params",
    "package_search_params",
    "packages_frame",
    "page_offsets",
    "parse_datastore",
    "resources_frame",
    "sql_identifier",
    "sql_literal",
    "unwrap",
]

#: The most rows ``datastore_search`` and ``datastore_search_sql`` return in
#: one call, unless the portal sets ``ckan.datastore.search.rows_max``.
MAX_LIMIT = 32000
#: The most packages ``package_search`` returns in one call, unless the portal
#: sets ``ckan.search.rows_max``.
MAX_ROWS = 1000

# An action name, such as ``package_show`` or ``datastore_search_sql``.
_ACTION = re.compile(r"^[a-z][a-z0-9_]*$")

# The DataStore's internal columns: the row id, and the full-text index that
# ``SELECT *`` in ``datastore_search_sql`` returns.
_INTERNAL = frozenset({"_id", "_full_text"})

# PostgreSQL keeps the first 63 bytes of an identifier (NAMEDATALEN - 1) and
# drops the rest, so a longer name could select a different column.
_MAX_IDENTIFIER = 63

# Longest error message kept from a portal's answer.
_MAX_DETAIL = 500

# How deep an error object is rendered; deeper parts show as "...".
_MAX_DEPTH = 50

# The columns of the package and resource frames, in order: CKAN's standard
# fields.
_PACKAGE_COLUMNS = (
    "id",
    "name",
    "title",
    "notes",
    "organization",
    "license_id",
    "num_resources",
    "metadata_created",
    "metadata_modified",
)
_RESOURCE_COLUMNS = (
    "package_id",
    "id",
    "name",
    "description",
    "format",
    "url",
    "mimetype",
    "size",
    "datastore_active",
    "created",
    "last_modified",
    "metadata_modified",
)
# Their timestamp, count and flag columns. CKAN writes timestamps in UTC,
# without an offset.
_STAMPS = ("metadata_created", "metadata_modified", "created", "last_modified")
_COUNTS = ("num_resources", "size")
_FLAGS = ("datastore_active",)


class CKANError(RuntimeError):
    """This class signals that a CKAN portal reported an error or sent something CKAN does not send."""


# --------------------------------------------------------------------------- #
# Actions and the response envelope
# --------------------------------------------------------------------------- #
def action_url(base: str, action: str, *, version: int | None = 3) -> str:
    """
    This function returns the URL of an Action API call.

    Args:
        base (str): The portal's root URL, such as ``https://ckan.example.org``
            (a trailing slash is ignored).
        action (str): The action, such as ``package_show`` or
            ``datastore_search``.
        version (int | None): The API version in the path. CKAN has only
            version 3; ``None`` leaves it out (``{base}/api/action/...``), for
            portals that answer only there.

    Returns:
        str: ``{base}/api/3/action/{action}``.

    Raises:
        ValueError: If ``action`` is not an action name.
    """
    if not _ACTION.fullmatch(action):
        msg = f"{action!r} is not a CKAN action name, such as 'package_show'."
        raise ValueError(msg)
    api = "api" if version is None else f"api/{version}"
    return f"{base.rstrip('/')}/{api}/action/{action}"


def _detail(value: object, depth: int = 0) -> str:
    """
    This function renders a part of an error object as text.

    Args:
        value (object): A message, a list of messages (one field's validation
            errors) or a mapping of them.
        depth (int): How deep ``value`` is nested; past ``_MAX_DEPTH`` levels
            it is shown as ``...``, so a hostile answer cannot exhaust
            Python's recursion limit.

    Returns:
        str: The text: list items joined by ``; ``, mapping items as
        ``key: text`` joined by ``, ``.
    """
    if isinstance(value, Mapping | list) and depth >= _MAX_DEPTH:
        return "..."
    if isinstance(value, Mapping):
        return ", ".join(f"{k}: {_detail(v, depth + 1)}" for k, v in value.items())
    if isinstance(value, list):
        return "; ".join(_detail(v, depth + 1) for v in value)
    return str(value)


def _shown(payload: object) -> str:
    """
    This function returns the start of an unexpected answer, for an error message.

    Args:
        payload (object): The decoded answer.

    Returns:
        str: Its first 200 characters as ``str`` gives them, or a note when it
        nests too deeply for ``str``.
    """
    try:
        return str(payload)[:200]
    except RecursionError:
        return "(nested too deeply to show)"


def _error_text(err: object) -> str:
    """
    This function renders the ``error`` object of a failed call.

    CKAN writes ``{"__type": "Not Found Error", "message": "..."}``; a
    validation error lists messages per field instead (``{"__type":
    "Validation Error", "limit": ["Invalid integer"]}``).

    Args:
        err (object): The envelope's ``error`` value.

    Returns:
        str: ``<type>: <message>`` with any field errors, at most 500
        characters.
    """
    if not isinstance(err, Mapping):
        text = _detail(err) if err else "no details"
        return text[:_MAX_DETAIL]
    kind = str(err.get("__type") or "Error")
    parts = [_detail(err["message"])] if err.get("message") else []
    parts += [
        f"{k}: {_detail(v)}" for k, v in err.items() if k not in {"__type", "message"}
    ]
    text = f"{kind}: {'; '.join(parts)}" if parts else kind
    return text[:_MAX_DETAIL]


def unwrap(
    payload: object,
    *,
    source: str = "the service",
    error: type[Exception] = CKANError,
) -> Any:  # ruff: ignore[any-type] - the result of an action is any JSON value
    """
    This function returns the ``result`` of an Action API answer, or raises its error.

    CKAN answers failed calls with HTTP 400, 403, 404, 409 or 500 and the
    error in the body, so call this on the decoded body before checking the
    status: the message then says what went wrong.

    Args:
        payload (object): The decoded JSON body.
        source (str): The portal, for the error message.
        error (type[Exception]): The exception class to raise.

    Returns:
        Any: The ``result`` value (a dict for most actions, a list for
        ``package_list``).

    Raises:
        error: If the call failed (the message gives CKAN's error type, its
            message and any field errors), or the body is not an Action API
            answer.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    if not isinstance(payload, Mapping) or "success" not in payload:
        msg = f"Unexpected answer from {source} (not a CKAN Action API answer): {_shown(payload)!r}"
        raise error(msg)
    if payload["success"] is not True:
        msg = f"Error from {source}: {_error_text(payload.get('error'))}"
        raise error(msg)
    if "result" not in payload:
        msg = f"Unexpected answer from {source} (success without a result)."
        raise error(msg)
    return payload["result"]


# --------------------------------------------------------------------------- #
# Packages and resources
# --------------------------------------------------------------------------- #
def _check_count(
    name: str, value: int | None, *, most: int | None = None, required: bool = False
) -> None:
    """
    This function checks that a count argument is a whole number in range.

    Args:
        name (str): The argument name, for the error message.
        value (int | None): The value; ``None`` passes unless ``required``.
        most (int | None): The largest value allowed, if any.
        required (bool): Refuse ``None``.

    Raises:
        TypeError: If the value is not an int (a bool is not), or is
            ``None`` when required.
        ValueError: If the value is negative or larger than ``most``.
    """
    if value is None and not required:
        return
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"{name} must be a whole number, not {value!r}."
        raise TypeError(msg)
    if value < 0 or (most is not None and value > most):
        top = f"0 to {most}" if most is not None else "0 or more"
        msg = f"{name}={value} is out of range; use {top}."
        raise ValueError(msg)


def package_search_params(
    q: str | None = None,
    *,
    fq: str | None = None,
    rows: int | None = None,
    start: int | None = None,
    sort: str | None = None,
    max_rows: int = MAX_ROWS,
) -> list[tuple[str, str]]:
    """
    This function builds the query parameters of a ``package_search`` call.

    ``q`` and ``fq`` are Solr queries, passed as given: CKAN parses them, so
    they cannot reach the database.

    Args:
        q (str | None): The search, such as ``"wind"`` or ``"tags:energy"``.
        fq (str | None): A filter query, such as ``"organization:grid"``.
        rows (int | None): Packages per call, up to ``max_rows`` (CKAN's
            default is 10).
        start (int | None): Packages to skip.
        sort (str | None): The order, such as ``"metadata_modified desc"``.
        max_rows (int): The portal's ``ckan.search.rows_max``.

    Returns:
        list[tuple[str, str]]: The parameters given, in this order.

    Raises:
        TypeError: If ``rows`` or ``start`` is not an int.
        ValueError: If ``rows`` is over ``max_rows``, or either is negative.
    """  # ruff: ignore[extraneous-docstring-exception] - _check_count raises them
    _check_count("rows", rows, most=max_rows)
    _check_count("start", start)
    given = {"q": q, "fq": fq, "rows": rows, "start": start, "sort": sort}
    return [(k, str(v)) for k, v in given.items() if v is not None]


def _cell(column: str, value: object) -> object:
    """
    This function returns a metadata value for a frame cell.

    Args:
        column (str): The field.
        value (object): Its value.

    Returns:
        object: The value as sent, except that an organization, or any object
        with a ``name``, becomes its name, and empty text in a typed column (a
        size, a flag, a time) ``None``.
    """
    if isinstance(value, Mapping) and (column == "organization" or "name" in value):
        return value.get("name")
    typed = column in _STAMPS or column in _COUNTS or column in _FLAGS
    if typed and isinstance(value, str) and not value.strip():
        return None
    return value


def _is_readable(value: object, convert: Callable[[pd.Series], pd.Series]) -> bool:
    """
    This function tells whether a metadata value can be converted.

    Args:
        value (object): The value.
        convert (Callable[[pd.Series], pd.Series]): The conversion of its
            column.

    Returns:
        bool: ``True`` when it can.
    """
    try:
        convert(pd.Series([value], dtype=object))
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _metadata_frame(
    items: Sequence[Any],
    columns: Sequence[str],
    what: str,
    source: str,
    error: type[Exception],
) -> pd.DataFrame:
    """
    This function builds a frame of package or resource metadata with typed columns.

    Args:
        items (Sequence[Any]): The packages or resources.
        columns (Sequence[str]): The fields to keep, in order.
        what (str): ``package`` or ``resource``, for the error message.
        source (str): The portal, for the error message.
        error (type[Exception]): The exception class to raise.

    Returns:
        pd.DataFrame: One row per item; a field an item lacks is missing.

    Raises:
        error: If an item is not a JSON object, or a count, a flag or a time
            is not one (the message gives the item's ``id``, if one item
            is at fault).
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    rows = []
    for item in items:
        if not isinstance(item, Mapping):
            msg = (
                f"Unexpected {what} from {source} (not an object): {str(item)[:200]!r}"
            )
            raise error(msg)
        rows.append([_cell(c, item.get(c)) for c in columns])
    frame = pd.DataFrame(rows, columns=list(columns), dtype=object)
    convert = {
        **dict.fromkeys(_STAMPS, _to_utc),
        **dict.fromkeys(_COUNTS, whole_numbers),
        **dict.fromkeys(_FLAGS, _to_bool),
    }
    for col in (c for c in columns if c in convert):
        try:
            frame[col] = convert[col](frame[col])
        except (TypeError, ValueError, OverflowError) as exc:
            # No item is named when each value alone can be read (``True``, ``1``).
            unread = (
                f" (id {item.get('id')!r})"
                for item, value in zip(items, frame[col], strict=True)
                if not _is_readable(value, convert[col])
            )
            msg = f"{source} sent a {what}{next(unread, '')} whose {col!r} cannot be read: {exc}"
            raise error(msg) from exc
    return frame


def packages_frame(
    packages: Sequence[Mapping[str, Any]],
    *,
    source: str = "the service",
    error: type[Exception] = CKANError,
) -> pd.DataFrame:
    """
    This function builds a frame of packages (datasets) from ``package_search`` or ``package_show``.

    Args:
        packages (Sequence[Mapping[str, Any]]): The packages: a
            ``package_search`` result's ``results``, or ``[package_show
            result]``.
        source (str): The portal, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        pd.DataFrame: One row per package: ``id``, ``name``, ``title``,
        ``notes``, ``organization`` (its name), ``license_id``,
        ``num_resources`` (Int64), ``metadata_created`` and
        ``metadata_modified`` (UTC timestamps). Text is kept as sent: a
        portal in several languages may send ``title`` and ``notes`` as a
        mapping of language to text.

    Raises:
        error: If a package is not a JSON object, or its count or a time
            cannot be read.
    """  # ruff: ignore[extraneous-docstring-exception] - _metadata_frame raises the caller's class, `error`
    return _metadata_frame(packages, _PACKAGE_COLUMNS, "package", source, error)


def resources_frame(
    packages: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    source: str = "the service",
    error: type[Exception] = CKANError,
) -> pd.DataFrame:
    """
    This function builds a frame of the resources (files and tables) of one or more packages.

    Args:
        packages (Mapping[str, Any] | Sequence[Mapping[str, Any]]): A
            ``package_show`` result, or several packages (a
            ``package_search`` result's ``results``).
        source (str): The portal, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        pd.DataFrame: One row per resource, in package order: ``package_id``,
        ``id``, ``name``, ``description``, ``format``, ``url``,
        ``mimetype``, ``size`` (Int64), ``datastore_active`` (boolean; true
        when ``datastore_search`` can read it), ``created``,
        ``last_modified`` and ``metadata_modified`` (UTC timestamps). Text is
        kept as sent, as in :func:`packages_frame`.

    Raises:
        error: If a package's ``resources`` is not a list of JSON objects, or
            a resource's size, flag or time cannot be read (a size of
            ``1.2 MB``, say).
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    items = [packages] if isinstance(packages, Mapping) else packages
    resources: list[Any] = []
    for package in items:
        found = package.get("resources", []) if isinstance(package, Mapping) else None
        if not isinstance(found, list):
            msg = f"Unexpected package from {source} (no resource list): {str(package)[:200]!r}"
            raise error(msg)
        resources.extend(found)
    return _metadata_frame(resources, _RESOURCE_COLUMNS, "resource", source, error)


# --------------------------------------------------------------------------- #
# datastore_search
# --------------------------------------------------------------------------- #
_SCALARS = (str, int, float, bool)


def _filters_json(filters: Mapping[str, Any]) -> str:
    """
    This function encodes ``datastore_search`` filters as JSON, checking their shape.

    Args:
        filters (Mapping[str, Any]): Column to a value, or to a list of values
            (any of them matches).

    Returns:
        str: The JSON object, with sorted keys (the same filters always give
        the same query, for caches and logs).

    Raises:
        TypeError: If ``filters`` is not a mapping, or a value is not text, a
            number, a bool or a list of them.
        ValueError: If a column name is empty, a list of values is empty or
            a number is NaN or infinite.
    """
    if not isinstance(filters, Mapping):
        msg = (
            "filters must be a mapping of column to value, such as "
            f"{{'region': 'North'}}, not {type(filters).__name__} {filters!r}."
        )
        raise TypeError(msg)
    for name, value in filters.items():
        values = value if isinstance(value, list | tuple) else [value]
        if not isinstance(name, str) or not name or not values:
            msg = f"filters: {name!r} needs a column name and at least one value."
            raise ValueError(msg)
        if not all(isinstance(v, _SCALARS) for v in values):
            msg = f"filters: the value of {name!r} must be text, a number, a bool or a list of them, not {value!r}."
            raise TypeError(msg)
        if any(isinstance(v, float) and not math.isfinite(v) for v in values):
            msg = f"filters: the value of {name!r} must be a finite number, not {value!r}."
            raise ValueError(msg)
    return json.dumps(
        {k: list(v) if isinstance(v, tuple) else v for k, v in filters.items()},
        sort_keys=True,
        ensure_ascii=False,
    )


def _names(value: str | Iterable[str], what: str) -> str:
    """
    This function joins column names (or sort clauses) with commas, checking each.

    Args:
        value (str | Iterable[str]): One string, which may hold several
            comma-separated items, or the items.
        what (str): The argument name, for the error message.

    Returns:
        str: The items, stripped, joined by ``,``.

    Raises:
        ValueError: If an item is empty, or holds a comma (it would read as
            two).
    """
    items = value.split(",") if isinstance(value, str) else list(value)
    names = [str(i).strip() for i in items]
    if not names or any(not n or "," in n for n in names):
        msg = f"{what}={value!r} needs names separated by commas, none of them empty."
        raise ValueError(msg)
    return ",".join(names)


def datastore_params(  # ruff: ignore[too-many-parameters] - one keyword per datastore_search parameter
    resource_id: str,
    *,
    filters: Mapping[str, Any] | None = None,
    q: str | Mapping[str, str] | None = None,
    fields: str | Iterable[str] | None = None,
    sort: str | Iterable[str] | None = None,
    limit: int | None = None,
    offset: int | None = None,
    include_total: bool | None = None,
    max_limit: int = MAX_LIMIT,
) -> list[tuple[str, str]]:
    """
    This function builds the query parameters of a ``datastore_search`` call.

    The DataStore quotes column names and binds values itself, so none of
    these can change the query it runs.

    Args:
        resource_id (str): The resource's id (or alias).
        filters (Mapping[str, Any] | None): Exact matches: column to a value,
            or to a list of values (any of them matches), such as
            ``{"region": ["North", "South"], "year": 2024}``.
        q (str | Mapping[str, str] | None): Full-text search: a string
            searches every column, a mapping searches named columns.
        fields (str | Iterable[str] | None): The columns to return (all by
            default); a string may hold several, comma-separated.
        sort (str | Iterable[str] | None): The order, such as
            ``"date desc"`` or ``["region", "date desc"]``.
        limit (int | None): Rows per call, 0 to ``max_limit`` (CKAN's
            default is 100; 0 returns only the total).
        offset (int | None): Rows to skip.
        include_total (bool | None): Whether to count the matching rows
            (CKAN's default is true; counting a large table is slow).
        max_limit (int): The portal's ``ckan.datastore.search.rows_max``.

    Returns:
        list[tuple[str, str]]: The parameters given, ``resource_id`` first.

    Raises:
        TypeError: If an argument has the wrong type (see the checks of
            ``filters``, ``limit`` and ``offset``).
        ValueError: If ``resource_id`` is empty, a name in ``fields`` or
            ``sort`` is empty, or ``limit`` or ``offset`` is out of range.
    """  # ruff: ignore[extraneous-docstring-exception] - the helpers raise TypeError
    if not isinstance(resource_id, str) or not resource_id.strip():
        msg = f"resource_id must be a resource's id, not {resource_id!r}."
        raise ValueError(msg)
    _check_count("limit", limit, most=max_limit)
    _check_count("offset", offset)
    params = [("resource_id", resource_id.strip())]
    if filters is not None:
        params.append(("filters", _filters_json(filters)))
    if q is not None:
        text = (
            q
            if isinstance(q, str)
            else json.dumps(dict(q), sort_keys=True, ensure_ascii=False)
        )
        params.append(("q", text))
    if fields is not None:
        params.append(("fields", _names(fields, "fields")))
    if sort is not None:
        params.append(("sort", _names(sort, "sort")))
    params += [
        (k, str(v)) for k, v in (("limit", limit), ("offset", offset)) if v is not None
    ]
    if include_total is not None:
        params.append(("include_total", "true" if include_total else "false"))
    return params


def page_offsets(total: int, *, limit: int, offset: int = 0) -> list[int]:
    """
    This function returns the offsets of the calls that read ``total`` rows, ``limit`` at a time.

    Args:
        total (int): The number of matching rows (a result's ``total``).
        limit (int): Rows per call (at least 1).
        offset (int): The first row to read.

    Returns:
        list[int]: ``offset``, ``offset + limit``, ... while below ``total``;
        empty when there is nothing to read.

    Raises:
        TypeError: If an argument is not an int.
        ValueError: If ``limit`` is below 1, or ``total`` or ``offset`` is
            negative.
    """  # ruff: ignore[extraneous-docstring-exception] - _check_count raises TypeError
    _check_count("total", total, required=True)
    _check_count("offset", offset, required=True)
    _check_count("limit", limit, required=True)
    if limit < 1:
        msg = f"limit={limit} is out of range; use 1 or more."
        raise ValueError(msg)
    return list(range(offset, total, limit))


# --------------------------------------------------------------------------- #
# datastore_search_sql
# --------------------------------------------------------------------------- #
def sql_identifier(name: str) -> str:
    """
    This function quotes a column name or resource id for ``datastore_search_sql``.

    The name is wrapped in double quotes, with any double quote in it doubled
    (PostgreSQL's rule), so it is read as one identifier whatever it holds and
    keeps its case. A resource id is the table name: ``SELECT * FROM
    {sql_identifier(resource_id)}``.

    Args:
        name (str): The column name or resource id, as the portal spells it.

    Returns:
        str: The quoted identifier, such as ``"Settlement Date"``.

    Raises:
        TypeError: If the name is not a string.
        ValueError: If the name is empty, holds a NUL character or is longer
            than PostgreSQL's 63 bytes (it would be cut to another name).
    """
    if not isinstance(name, str):
        msg = f"A column name or resource id must be a string, not {name!r}."
        raise TypeError(msg)
    if not name or "\x00" in name:
        msg = f"{name!r} is not a column name or resource id."
        raise ValueError(msg)
    if len(name.encode()) > _MAX_IDENTIFIER:
        msg = f"{name!r} is longer than PostgreSQL's {_MAX_IDENTIFIER}-byte limit for a name."
        raise ValueError(msg)
    return '"' + name.replace('"', '""') + '"'


def _number(value: object) -> str | None:
    """
    This function renders a number as a literal, or returns ``None`` if it is not one.

    Args:
        value (object): The value.

    Returns:
        str | None: The literal, or ``None`` for anything but a number.

    Raises:
        ValueError: If it is NaN or infinite.
    """
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, decimal.Decimal | numbers.Real):
        if not math.isfinite(value):
            msg = f"{value!r} has no SQL literal; use None for a missing value."
            raise ValueError(msg)
        if isinstance(value, decimal.Decimal):
            return format(value, "f")
        return repr(float(value))
    return None


def sql_literal(value: object) -> str:
    r"""
    This function renders a value as a PostgreSQL literal for ``datastore_search_sql``.

    Text is wrapped in single quotes with any single quote doubled. Text with
    a backslash is written as an escape string (``E'...'``) with the
    backslashes doubled, which reads the same whatever the server's
    ``standard_conforming_strings`` setting, so no value can end the literal
    early. Dates and times are written as quoted ISO text, which PostgreSQL
    casts to the column's type when compared with a date or timestamp column.

    Args:
        value (object): ``None``, a bool, a finite number (NumPy's and
            ``Decimal`` included), a string, a date or a datetime.

    Returns:
        str: The literal: ``NULL``, ``TRUE``, ``42``, ``1.5``, ``'O''Brien'``,
        ``E'C:\\data'`` or ``'2024-06-01'``.

    Raises:
        TypeError: If the value's type has no literal here.
        ValueError: If the value is NaN, infinite or ``NaT``, or text holds a
            NUL character.
    """
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if (number := _number(value)) is not None:
        return number
    if value is pd.NaT:
        msg = "NaT is not a date; use None for a missing value."
        raise ValueError(msg)
    if isinstance(value, dt.date):
        value = value.isoformat()
    if not isinstance(value, str):
        msg = f"No SQL literal for {type(value).__name__} {value!r}; pass text, a number, a bool, a date or None."
        raise TypeError(msg)
    if "\x00" in value:
        msg = f"{value!r} holds a NUL character, which PostgreSQL text cannot."
        raise ValueError(msg)
    quoted = value.replace("'", "''")
    if "\\" in value:
        return "E'" + quoted.replace("\\", "\\\\") + "'"
    return f"'{quoted}'"


# --------------------------------------------------------------------------- #
# DataStore results
# --------------------------------------------------------------------------- #
class DatastorePage(NamedTuple):
    """
    This class holds one ``datastore_search`` or ``datastore_search_sql`` result.

    Attributes:
        total (int | None): The rows that match the query, ``None`` when
            the result has no count (``include_total=false``, or SQL).
        frame (pd.DataFrame): The rows, typed (see :func:`parse_datastore`).
        next (str | None): The ``_links.next`` URL (made absolute when a
            base was given), or ``None``. CKAN sends it even after the last
            page: stop on ``total`` or a short page, not on this.
        truncated (bool): Whether ``datastore_search_sql`` cut the rows at
            the portal's maximum (``records_truncated``).
    """

    total: int | None
    frame: pd.DataFrame
    next: str | None
    truncated: bool


def _to_float(values: pd.Series) -> pd.Series:
    """
    This function converts a column to floats.

    PostgreSQL writes a number that is none as the text ``"NaN"`` in JSON,
    which has no such number.

    Args:
        values (pd.Series): JSON numbers (or numeric text) and ``None``.

    Returns:
        pd.Series: A ``float64`` column.
    """
    sent = [
        None if isinstance(v, str) and v.strip().lower() == "nan" else v for v in values
    ]
    return decimals(pd.Series(sent, index=values.index, dtype=object))


def _to_numeric(values: pd.Series) -> pd.Series:
    """
    This function converts a ``numeric`` column, whose digits have no limit.

    CKAN's loaders declare numbers ``numeric``, long ids included.

    Args:
        values (pd.Series): JSON numbers (or numeric text) and ``None``.

    Returns:
        pd.Series: A ``float64`` column, or ``Int64`` when every value was
        sent as a whole number and floats would round one.
    """
    column = _to_float(values)
    numbers_sent = values[column.notna()]
    if not (column.abs() >= EXACT).any() or any(
        isinstance(v, float) for v in numbers_sent
    ):
        return column
    try:
        return whole_numbers(numbers_sent).reindex(values.index)
    except (ValueError, OverflowError):  # decimals sent as text, or past 64 bits
        return column


def _to_bool(values: pd.Series) -> pd.Series:
    """
    This function converts a column to nullable booleans.

    Args:
        values (pd.Series): JSON booleans and ``None``.

    Returns:
        pd.Series: A ``boolean`` column.
    """
    return pd.Series(pd.array(values.tolist(), dtype="boolean"), index=values.index)


def _to_utc(values: pd.Series) -> pd.Series:
    """
    This function converts a timestamp column with a time zone to UTC.

    Args:
        values (pd.Series): ISO 8601 text with offsets and ``None``.

    Returns:
        pd.Series: A UTC ``datetime64`` column.
    """
    return read_dates(values, utc=True)


# The DataStore's declared types (PostgreSQL's names and the aliases CKAN
# accepts) and their conversions. Other types, text and json included, are
# kept as sent.
_CONVERT: dict[str, Callable[[pd.Series], pd.Series]] = {
    **dict.fromkeys(
        ("int", "int2", "int4", "int8", "smallint", "integer", "bigint"),
        whole_numbers,
    ),
    **dict.fromkeys(
        ("float", "float4", "float8", "real", "double precision"), _to_float
    ),
    **dict.fromkeys(("numeric", "decimal"), _to_numeric),
    **dict.fromkeys(("bool", "boolean"), _to_bool),
    **dict.fromkeys(("date", "timestamp", "timestamp without time zone"), read_dates),
    **dict.fromkeys(("timestamptz", "timestamp with time zone"), _to_utc),
}


def parse_datastore(
    result: Mapping[str, Any],
    *,
    base: str | None = None,
    source: str = "the service",
    error: type[Exception] = CKANError,
) -> DatastorePage:
    """
    This function turns a ``datastore_search`` or ``datastore_search_sql`` result into a frame.

    The columns follow the result's ``fields``, in order, without the
    DataStore's internal ``_id`` and ``_full_text``. A column is converted
    where its declared type says how: integers (``int``, ``int4``,
    ``int8``...) to ``Int64``, ``numeric`` and floats (``float8``...) to
    ``float64``, ``bool`` to ``boolean``, ``date`` and ``timestamp`` to
    ``datetime64``, ``timestamptz`` to UTC ``datetime64``. A ``numeric``
    column of whole numbers is ``Int64`` when one is 2**53 or more, which
    floats would round. Other types
    (``text``, ``time``, ``json``, arrays) are kept as sent, so a portal that
    stores numbers as ``text`` gets text back. Records may be objects (the
    default ``records_format``) or lists. A name can stand for one column
    only: in a SQL query that returns two of the same name (a join, say),
    rename one with ``AS``.

    Args:
        result (Mapping[str, Any]): The call's result (see :func:`unwrap`).
        base (str | None): The portal's root URL, to make ``_links.next``
            absolute; ``None`` keeps it as sent (a path). The link must stay
            on this URL's host and port; one on the same host that drops
            ``https`` for ``http`` is moved back to ``https``.
        source (str): The portal, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        DatastorePage: The total, the frame (no rows, but the columns, when
        nothing matched), the next link and the SQL truncation flag.

    Raises:
        error: If the result has no field list or record list, two columns
            have the same name, a value does not fit its column's declared
            type, or the next link points at another host or cannot be read.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    fields = result.get("fields") if isinstance(result, Mapping) else None
    records = result.get("records") if isinstance(result, Mapping) else None
    if not isinstance(fields, list) or not isinstance(records, list):
        msg = f"Unexpected answer from {source} (not a DataStore result): {str(result)[:200]!r}"
        raise error(msg)
    if not all(isinstance(f, Mapping) and isinstance(f.get("id"), str) for f in fields):
        msg = f"Unexpected field list from {source}: {str(fields)[:200]!r}"
        raise error(msg)
    ids = [str(f["id"]) for f in fields]
    names = [i for i in ids if i not in _INTERNAL]
    if twice := sorted({n for n in names if names.count(n) > 1}):
        # A record holds one value per name, so one column would show the
        # other's values.
        msg = (
            f"{source} sent more than one column named {twice[0]!r}; give each "
            "its own name with AS in the query."
        )
        raise error(msg)
    types = {str(f["id"]): str(f.get("type", "")).lower() for f in fields}
    rows = [
        dict(zip(ids, r, strict=False)) if isinstance(r, list) else r for r in records
    ]
    if not all(isinstance(r, Mapping) for r in rows):
        msg = f"Unexpected records from {source}: {str(records)[:200]!r}"
        raise error(msg)
    frame = pd.DataFrame.from_records(rows, columns=list(dict.fromkeys(ids)))
    frame = frame.drop(columns=[c for c in frame.columns if c in _INTERNAL])
    frame = keep_long_numbers(frame, rows)
    for col in names:
        convert = _CONVERT.get(types[col])
        if convert is None:
            continue
        try:
            frame[col] = convert(cells(rows, col))
        except (TypeError, ValueError, OverflowError) as exc:
            msg = f"{source} sent a value in column {col!r} that is not {types[col]}: {exc}"
            raise error(msg) from exc
    total = result.get("total")
    links = result.get("_links")
    link = links.get("next") if isinstance(links, Mapping) else None
    if isinstance(link, str) and base is not None:
        root = base.rstrip("/") + "/"
        link = next_page_link(link, root, source=source, error=error)
    return DatastorePage(
        total=total if isinstance(total, int) and not isinstance(total, bool) else None,
        frame=frame,
        next=link if isinstance(link, str) else None,
        truncated=result.get("records_truncated") is True,
    )
