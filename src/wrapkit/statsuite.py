"""
This module builds requests to SDMX REST services that run on the .Stat Suite NSI web service.

The OECD Data Explorer, the ABS Data API, Istat and other statistics offices
publish their data through the .Stat Suite's NSI web service. Their wrappers
each built the same requests: the data, structure, dataflow-list and
``availableconstraint`` URLs, the ``startPeriod``/``lastNObservations``
parameters with their checks, the ``format`` parameter that asks for SDMX-CSV
with labels, and the reading of the service's error answers (a 404
``NoRecordsFound`` for a query that matched nothing, a 413 for one that is too
large). This module holds that code once.

It sends no request: a wrapper builds the URL, parameters and ``Accept``
header here, fetches the answer with :mod:`wrapkit.http`, hands the status
and body to :func:`answer_text`, and parses the text with :mod:`wrapkit.sdmx`
(dataflow references, keys, periods and the SDMX messages themselves live
there, not here). No service's base URL is written here: the wrapper passes
its own.

Every value that goes into a URL path or a query parameter is checked first,
so a user's argument can never add a path segment or another parameter.
Errors in what a service sent are raised as :class:`wrapkit.sdmx.SDMXError`
unless the caller passes its own exception class (``error=OECDError``), and
their messages name the service (``source="the OECD"``).
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the updatedAfter timestamps
import html  # For unescaping the title of an HTML error page
import json  # For reading JSON error answers
import numbers  # For checking that a count is an integer
import operator  # For picking the constraint with the latest start
import re  # For the id, URL and error-page patterns
from typing import TYPE_CHECKING, Any  # For type hints

import pandas as pd  # For the validity times of constraints

from wrapkit.sdmx import (
    FlowRef,  # For dataflow references
    SDMXError,  # For the default error class
    _json_errors,  # For the errors of an SDMX-JSON message
    _xml_errors,  # For the errors of an SDMX-ML message
    key_text,  # For checking series keys
    parse_flow,  # For parsing dataflow arguments
    parse_period,  # For the first day of the start period
    parse_xml,  # For reading an SDMX-ML error message
    period_after,  # For the day after the end period
    period_bound,  # For checking the start and end periods
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence  # For type hints

__all__ = [
    "CSV_V1",
    "CSV_V2",
    "JSON_DATA",
    "JSON_STRUCTURE",
    "XML_STRUCTURE",
    "answer_text",
    "availability_params",
    "availability_url",
    "current_constraint_json",
    "data_params",
    "data_url",
    "dataflows_url",
    "error_text",
    "no_data",
    "structure_params",
    "structure_url",
    "too_large",
]

# --------------------------------------------------------------------------- #
# Media types
# --------------------------------------------------------------------------- #
#: ``Accept`` header for SDMX-CSV 1.0, codes only (first column ``DATAFLOW``).
CSV_V1 = "application/vnd.sdmx.data+csv;version=1.0.0"
#: ``Accept`` header for SDMX-CSV 2.0, codes only (first column ``STRUCTURE``).
#: For codes with their labels, pass ``labels=True`` to :func:`data_params`
#: instead: asked for by ``Accept`` (``labels=both`` or ``labels=name``), the
#: NSI web service writes each cell as ``CODE: Label``, which
#: :func:`wrapkit.sdmx.typed_frame` does not read.
CSV_V2 = "application/vnd.sdmx.data+csv;version=2.0.0"
#: ``Accept`` header for SDMX-JSON data messages.
JSON_DATA = "application/vnd.sdmx.data+json"
#: ``Accept`` header for SDMX-JSON 1.0 structure messages (structure and
#: ``availableconstraint`` queries; read with :mod:`wrapkit.sdmx`).
JSON_STRUCTURE = "application/vnd.sdmx.structure+json;version=1.0"
#: ``Accept`` header for SDMX-ML 2.1 structure messages.
XML_STRUCTURE = "application/vnd.sdmx.structure+xml;version=2.1"

# The ``format`` parameter values of SDMX-CSV, which take precedence over the
# ``Accept`` header. With labels, every component (the period and value
# included) is followed by a column of its labels: SDMX-CSV 2.0 that
# ``wrapkit.sdmx.typed_frame(text, paired=True)`` reads.
_FORMAT_CODES = "csvfile"
_FORMAT_LABELS = "csvfilewithlabels"

# --------------------------------------------------------------------------- #
# Allowed values (SDMX REST 1.5)
# --------------------------------------------------------------------------- #
# The structural resources of a structure query.
_RESOURCES = frozenset(
    {
        "datastructure", "metadatastructure", "categoryscheme", "conceptscheme",
        "codelist", "hierarchicalcodelist", "organisationscheme", "agencyscheme",
        "dataproviderscheme", "dataconsumerscheme", "organisationunitscheme",
        "dataflow", "metadataflow", "reportingtaxonomy", "provisionagreement",
        "structureset", "process", "categorisation", "contentconstraint",
        "actualconstraint", "allowedconstraint", "attachmentconstraint",
        "transformationscheme", "rulesetscheme", "userdefinedoperatorscheme",
        "customtypescheme", "namepersonalisationscheme", "vtlmappingscheme",
        "structure",
    }
)  # fmt: skip
# ``references`` of a structure query: these, or one resource.
_STRUCTURE_REFERENCES = frozenset(
    {"none", "parents", "parentsandsiblings", "children", "descendants", "all"}
)
# ``detail`` of a structure query.
_STRUCTURE_DETAILS = frozenset(
    {
        "full", "allstubs", "referencestubs", "referencepartial",
        "allcompletestubs", "referencecompletestubs",
    }
)  # fmt: skip
# ``detail`` of a data query.
_DATA_DETAILS = frozenset({"full", "dataonly", "serieskeysonly", "nodata"})
# ``mode`` and ``references`` of an availability query.
_MODES = frozenset({"exact", "available"})
_AVAILABILITY_REFERENCES = frozenset(
    {"none", "all", "codelist", "conceptscheme", "datastructure", "dataflow",
     "dataproviderscheme"}
)  # fmt: skip

# ``dimensionAtObservation`` for a flat answer (no series grouping).
_ALL_DIMENSIONS = "AllDimensions"

# A component id (``REF_AREA``, ``TIME_PERIOD``).
_COMPONENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# An agency id (``OECD.SDD.STES``, ``ABS``).
_AGENCY = re.compile(r"^[A-Za-z0-9_@$\-]+(?:\.[A-Za-z0-9_@$\-]+)*$")
# The start of a base URL.
_SCHEME = re.compile(r"^https?://[^/?#\s]+", re.IGNORECASE)

# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
# The plain-text body of the 404 that means "the query matched nothing".
_NO_RECORDS = "NoRecordsFound"
_NOT_FOUND = 404
_TOO_LARGE = 413
_ERROR = 400
_DETAIL_CHARS = 300
# Bounded, so a page of unclosed <title> tags is searched in linear time.
_TITLE = re.compile(r"<title[^>]{0,200}>([^<]{0,500})</title>", re.IGNORECASE)
_SPACES = re.compile(r"\s+")
_TOO_LARGE_HINT = (
    "The query is too large for the service: narrow the key or the period, "
    "or fetch it in parts. Some services also refuse firstNObservations and "
    "lastNObservations on their largest dataflows."
)


# --------------------------------------------------------------------------- #
# URLs
# --------------------------------------------------------------------------- #
def _base(base: str) -> str:
    """
    This function checks a base REST URL and drops its trailing slash.

    Args:
        base (str): Such as ``https://example.org/rest``.

    Returns:
        str: The URL without a trailing slash.

    Raises:
        ValueError: If it is not an http(s) URL, or holds a query or fragment.
    """
    text = str(base).strip().rstrip("/")
    if not _SCHEME.match(text) or any(c in "?#" or c.isspace() for c in text):
        msg = f"{base!r} is not a base REST URL (such as https://example.org/rest)."
        raise ValueError(msg)
    return text


def _flow(flow: FlowRef | str) -> FlowRef:
    """
    This function turns a dataflow argument into a checked reference.

    Args:
        flow (FlowRef | str): A reference, or its text (``AGENCY,ID``).

    Returns:
        FlowRef: The reference.
    """
    return parse_flow(flow.text() if isinstance(flow, FlowRef) else flow)


def _flow_ref(flow: FlowRef) -> str:
    """
    This function writes a dataflow reference for a data or availability path.

    Args:
        flow (FlowRef): The dataflow.

    Returns:
        str: ``AGENCY,ID,VERSION`` (an empty version is the latest), or the
        bare id when the agency is unknown.
    """
    return flow.data_ref() if flow.agency else flow.id


def data_url(base: str, flow: FlowRef | str, key: str = "all") -> str:
    """
    This function builds the URL of a data query.

    Args:
        base (str): The service's base REST URL.
        flow (FlowRef | str): The dataflow (``AGENCY,ID`` or
            ``AGENCY,ID,VERSION``; a bare id leaves the agency to the
            service).
        key (str): The series key (codes joined by dots, ``+`` between
            alternatives); ``all`` or empty for every series.

    Returns:
        str: ``{base}/data/{AGENCY,ID,VERSION}/{key}``.
    """
    ref = _flow(flow)
    return f"{_base(base)}/data/{_flow_ref(ref)}/{key_text(key)}"


def structure_url(base: str, flow: FlowRef | str, *, resource: str = "dataflow") -> str:
    """
    This function builds the URL of a structure query for one artefact (a dataflow by default).

    Pair it with :func:`structure_params` (``references=all`` brings the data
    structure, concepts, code lists and actual constraints in one answer).

    Args:
        base (str): The service's base REST URL.
        flow (FlowRef | str): The artefact (``AGENCY,ID[,VERSION]``); an
            unknown agency is written ``all``, an unpinned version
            ``latest``.
        resource (str): The structural resource (``dataflow``,
            ``datastructure``, ``codelist``, ...).

    Returns:
        str: ``{base}/{resource}/{AGENCY}/{ID}/{VERSION}``.

    Raises:
        ValueError: If ``resource`` is not an SDMX structural resource.
    """
    if resource not in _RESOURCES:
        msg = f"{resource!r} is not an SDMX structural resource (such as dataflow)."
        raise ValueError(msg)
    return f"{_base(base)}/{resource}/{_flow(flow).structure_path()}"


def dataflows_url(base: str, agency: str | None = None) -> str:
    """
    This function builds the URL of the dataflow list (pair it with ``detail=allstubs``).

    Args:
        base (str): The service's base REST URL.
        agency (str | None): Only this agency's dataflows; ``None`` for all.

    Returns:
        str: ``{base}/dataflow/{agency or all}/all/latest``.

    Raises:
        ValueError: If ``agency`` is not an agency id.
    """
    if agency is None:
        agency = "all"
    elif not _AGENCY.fullmatch(str(agency)):
        msg = f"{agency!r} is not an agency id (such as OECD.SDD.STES)."
        raise ValueError(msg)
    return f"{_base(base)}/dataflow/{agency}/all/latest"


def availability_url(
    base: str, flow: FlowRef | str, key: str = "all", component: str = "all"
) -> str:
    """
    This function builds the URL of an ``availableconstraint`` query.

    The answer is an "actual" content constraint computed for the key: each
    dimension's codes that have data, the period range and (at the NSI web
    service) the observation count. Read it with
    :func:`wrapkit.sdmx.parse_json` and :func:`wrapkit.sdmx.availability_json`
    (or their SDMX-ML counterparts).

    Args:
        base (str): The service's base REST URL.
        flow (FlowRef | str): The dataflow.
        key (str): The series key; ``all`` for every series.
        component (str): The dimension to report on (``REF_AREA``), several
            joined by ``+``, or ``all``.

    Returns:
        str: ``{base}/availableconstraint/{AGENCY,ID,VERSION}/{key}/all/
        {component}`` (every data provider).

    Raises:
        ValueError: If ``component`` is not a component id.
    """
    ref = _flow(flow)
    comp = str(component).strip()
    if not all(_COMPONENT.fullmatch(p) for p in comp.split("+")):
        msg = (
            f"{component!r} is not a component id (such as REF_AREA, several "
            "joined by +, or all)."
        )
        raise ValueError(msg)
    path = f"{_flow_ref(ref)}/{key_text(key)}/all/{comp}"
    return f"{_base(base)}/availableconstraint/{path}"


# --------------------------------------------------------------------------- #
# Query parameters
# --------------------------------------------------------------------------- #
def _choice(value: str, allowed: frozenset[str], name: str) -> str:
    """
    This function checks that a parameter is one of its allowed values.

    Args:
        value (str): The value.
        allowed (frozenset[str]): The allowed values.
        name (str): The parameter, for the error message.

    Returns:
        str: The value.

    Raises:
        ValueError: If it is not allowed.
    """
    if value not in allowed:
        msg = (
            f"{name}={value!r} is not allowed; use one of {', '.join(sorted(allowed))}."
        )
        raise ValueError(msg)
    return value


def _count(value: object, name: str) -> str | None:
    """
    This function checks an observation count.

    Args:
        value (object): The count, or ``None``.
        name (str): The argument name, for the error message.

    Returns:
        str | None: The count as text, or ``None``.

    Raises:
        ValueError: If it is not a positive whole number.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        msg = f"{name} must be a positive whole number, got {value!r}."
        raise ValueError(msg)
    return str(int(value))


def _updated_after(value: str | dt.datetime | None) -> str | None:
    """
    This function checks an ``updatedAfter`` time and writes it in UTC.

    The service reads a time without a zone in its own local time, so one is
    required. Writing it in UTC (``...Z``) leaves no ``+`` to encode.

    Args:
        value (str | dt.datetime | None): An ISO 8601 date and time with a
            zone, or an aware datetime.

    Returns:
        str | None: ``YYYY-MM-DDTHH:MM:SSZ``, or ``None``.

    Raises:
        ValueError: If it is not a date and time with a zone.
    """
    if value is None:
        return None
    stamp: dt.datetime | None = None
    if isinstance(value, dt.datetime):
        stamp = value
    else:
        try:
            stamp = dt.datetime.fromisoformat(str(value).strip())
        except ValueError:
            stamp = None
    if stamp is None or stamp.tzinfo is None:
        msg = (
            f"updated_after={value!r} is not a date and time with a zone; "
            "use such as 2024-06-01T00:00:00Z."
        )
        raise ValueError(msg)
    return stamp.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _period_params(
    start: str | dt.date | None, end: str | dt.date | None
) -> list[tuple[str, str]]:
    """
    This function checks a period range and returns its ``startPeriod``/``endPeriod``.

    Args:
        start (str | dt.date | None): Inclusive first period.
        end (str | dt.date | None): Inclusive last period (its whole period:
            ``end="2024"`` runs to the end of 2024).

    Returns:
        list[tuple[str, str]]: The parameters that are set.

    Raises:
        ValueError: For a bound that is not a period, or a start after the
            end.
    """
    lo, hi = period_bound(start, "start"), period_bound(end, "end")
    if lo and hi and parse_period(lo) >= period_after(hi):
        msg = f"start={start!r} is after end={end!r}."
        raise ValueError(msg)
    return [(n, v) for n, v in (("startPeriod", lo), ("endPeriod", hi)) if v]


def data_params(  # ruff: ignore[too-many-parameters] - one keyword per data query parameter
    *,
    labels: bool | None = None,
    start: str | dt.date | None = None,
    end: str | dt.date | None = None,
    first_n: int | None = None,
    last_n: int | None = None,
    updated_after: str | dt.datetime | None = None,
    dimension_at_observation: str | None = None,
    detail: str | None = None,
    include_history: bool | None = None,
) -> list[tuple[str, str]]:
    """
    This function builds and checks the query parameters of a data query.

    Only the arguments given become parameters, in the order of this
    signature.

    Args:
        labels (bool | None): ``True`` asks for SDMX-CSV 2.0 with every
            code's label in the next column (``format=csvfilewithlabels``;
            read it with ``wrapkit.sdmx.typed_frame(text, paired=True)``),
            ``False`` for codes only (``format=csvfile``, SDMX-CSV 1.0), and
            ``None`` for no ``format`` parameter (the ``Accept`` header
            decides).
        start (str | dt.date | None): Inclusive first period (``2024``,
            ``2024-Q2``, ``2024-06``, a date, ...).
        end (str | dt.date | None): Inclusive last period.
        first_n (int | None): At most this many observations per series,
            from the first.
        last_n (int | None): At most this many observations per series,
            from the latest.
        updated_after (str | dt.datetime | None): Only observations added,
            revised or deleted after this time (with a zone; sent in UTC).
        dimension_at_observation (str | None): ``TIME_PERIOD``,
            ``AllDimensions`` or another dimension id.
        detail (str | None): ``full``, ``dataonly``, ``serieskeysonly`` or
            ``nodata``.
        include_history (bool | None): Also return earlier versions of the
            data.

    Returns:
        list[tuple[str, str]]: The parameters as (name, value) pairs.

    Raises:
        ValueError: For an argument the service would not accept.
    """
    params: list[tuple[str, str]] = []
    if labels is not None:
        params.append(("format", _FORMAT_LABELS if labels else _FORMAT_CODES))
    params += _period_params(start, end)
    for name, value in (
        ("firstNObservations", _count(first_n, "first_n")),
        ("lastNObservations", _count(last_n, "last_n")),
        ("updatedAfter", _updated_after(updated_after)),
    ):
        if value is not None:
            params.append((name, value))
    if dimension_at_observation is not None:
        dim = str(dimension_at_observation).strip()
        if not _COMPONENT.fullmatch(dim):
            msg = (
                f"dimension_at_observation={dimension_at_observation!r} is not "
                f"a dimension id (such as TIME_PERIOD or {_ALL_DIMENSIONS})."
            )
            raise ValueError(msg)
        params.append(("dimensionAtObservation", dim))
    if detail is not None:
        params.append(("detail", _choice(detail, _DATA_DETAILS, "detail")))
    if include_history is not None:
        params.append(("includeHistory", "true" if include_history else "false"))
    return params


def structure_params(
    *, references: str | None = "all", detail: str | None = None
) -> list[tuple[str, str]]:
    """
    This function builds and checks the query parameters of a structure query.

    Args:
        references (str | None): The artefacts to bring along: ``none``,
            ``parents``, ``parentsandsiblings``, ``children``,
            ``descendants``, ``all`` or one resource (``codelist``);
            ``None`` for the service's default (none).
        detail (str | None): ``full``, ``allstubs``, ``referencestubs``,
            ``referencepartial``, ``allcompletestubs`` or
            ``referencecompletestubs``; ``None`` for full.

    Returns:
        list[tuple[str, str]]: The parameters as (name, value) pairs.
    """
    params: list[tuple[str, str]] = []
    if references is not None:
        allowed = _STRUCTURE_REFERENCES | _RESOURCES
        params.append(("references", _choice(references, allowed, "references")))
    if detail is not None:
        params.append(("detail", _choice(detail, _STRUCTURE_DETAILS, "detail")))
    return params


def availability_params(
    *,
    mode: str | None = None,
    references: str | None = None,
    start: str | dt.date | None = None,
    end: str | dt.date | None = None,
) -> list[tuple[str, str]]:
    """
    This function builds and checks the query parameters of an ``availableconstraint`` query.

    Args:
        mode (str | None): ``exact`` (the codes the key itself returns, the
            default) or ``available`` (the codes that can still be added to
            the key).
        references (str | None): ``none``, ``all``, ``codelist``,
            ``conceptscheme``, ``datastructure``, ``dataflow`` or
            ``dataproviderscheme``.
        start (str | dt.date | None): Inclusive first period.
        end (str | dt.date | None): Inclusive last period.

    Returns:
        list[tuple[str, str]]: The parameters as (name, value) pairs.
    """
    params: list[tuple[str, str]] = []
    if mode is not None:
        params.append(("mode", _choice(mode, _MODES, "mode")))
    if references is not None:
        allowed = _AVAILABILITY_REFERENCES
        params.append(("references", _choice(references, allowed, "references")))
    return params + _period_params(start, end)


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
def _decode(body: str | bytes) -> str:
    """
    This function decodes an answer's body and drops a byte-order mark.

    Args:
        body (str | bytes): The body.

    Returns:
        str: The text.
    """
    if isinstance(body, bytes):
        return body.decode("utf-8-sig", errors="replace")
    return body.removeprefix("\ufeff")


def no_data(status: int, body: str | bytes) -> bool:
    """
    This function tells whether an answer means "the query matched nothing".

    The NSI web service answers a data query without observations with a
    404 whose plain-text body is ``NoRecordsFound``. A 404 for an unknown
    dataflow has another body and is an error.

    Args:
        status (int): The HTTP status.
        body (str | bytes): The body.

    Returns:
        bool: True for the 404 ``NoRecordsFound``.
    """
    return status == _NOT_FOUND and _decode(body).strip().startswith(_NO_RECORDS)


def too_large(status: int) -> bool:
    """
    This function tells whether an answer means "the query is too large".

    The NSI web service (or its server) answers 413 when a query would
    return too much, and some services also for ``firstNObservations`` or
    ``lastNObservations`` on their largest dataflows.

    Args:
        status (int): The HTTP status.

    Returns:
        bool: True for a 413.
    """
    return status == _TOO_LARGE


def error_text(body: str | bytes, reason: str = "") -> str:
    """
    This function extracts a short, one-line message from an error answer.

    The NSI web service writes errors as plain text (``Could not find
    Dataflow and/or DSD related with this data request``), or as an SDMX
    error message in XML or JSON; gateways in front of it write JSON
    (``{"message": "..."}``) or HTML pages.

    Args:
        body (str | bytes): The body.
        reason (str): The HTTP reason phrase, used when the body says
            nothing.

    Returns:
        str: The message, at most 300 characters.
    """
    text = _decode(body).strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):  # not JSON, or nested too deeply
            data = None
        if isinstance(data, dict):
            text = str(data.get("message") or "") or _json_errors(data) or text
    elif errors := _error_message(text):
        text = errors
    elif text.startswith("<"):
        title = _TITLE.search(text)
        text = html.unescape(title[1]) if title else ""
        text = text.strip() or f"{reason or 'error'} (an HTML error page)"
    text = _SPACES.sub(" ", text).strip()
    return text[:_DETAIL_CHARS] or reason or "no details"


def _error_message(text: str) -> str:
    """
    This function reads the errors of an SDMX-ML error message.

    Args:
        text (str): The body.

    Returns:
        str: The errors in one line, ``""`` for any other body.
    """
    if not text.startswith("<") or "ErrorMessage" not in text:
        return ""
    try:
        return _xml_errors(parse_xml(text))
    except SDMXError:  # a web page, or an answer cut short
        return ""


def answer_text(
    status: int,
    body: str | bytes,
    *,
    what: str,
    missing_ok: bool = False,
    source: str = "the service",
    error: type[Exception] = SDMXError,
) -> str:
    """
    This function returns an answer's text, or raises a clear error for an error status.

    Args:
        status (int): The HTTP status.
        body (str | bytes): The body.
        what (str): The query, for the error message (``data/AG,DF,/all``).
        missing_ok (bool): Return ``""`` for an answer that means "no data"
            (see :func:`no_data`) instead of raising.
        source (str): The service, for the error message (``"the OECD"``).
        error (type[Exception]): The exception class to raise.

    Returns:
        str: The body (without a byte-order mark); ``""`` for no data when
        ``missing_ok``.

    Raises:
        error: For a status of 400 or more (a 413 with advice on narrowing
            the query).
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    if status < _ERROR:
        return _decode(body)
    if missing_ok and no_data(status, body):
        return ""
    detail = error_text(body).rstrip(".")
    msg = f"{_capital(source)} answered {what} with HTTP {status}: {detail}."
    if too_large(status):
        msg = f"{msg} {_TOO_LARGE_HINT}"
    raise error(msg)


def _capital(text: str) -> str:
    """
    This function capitalises a source name's first letter to start a sentence.

    Args:
        text (str): Such as ``"the OECD"``.

    Returns:
        str: ``"The OECD"``.
    """
    return text[:1].upper() + text[1:]


def _utc(value: object) -> pd.Timestamp | None:
    """
    This function parses a constraint's ``validFrom``/``validTo``.

    Args:
        value (object): Such as ``2026-11-09T11:29:45Z``, or ``None``.

    Returns:
        pd.Timestamp | None: The time in UTC (UTC when no zone is given), or
        ``None``.
    """
    try:
        stamp = pd.Timestamp(str(value).strip()) if value else None
    except ValueError:
        return None
    if stamp is None or pd.isna(stamp):
        return None
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def current_constraint_json(
    data: Mapping[str, Any], *, now: pd.Timestamp | None = None
) -> Mapping[str, Any] | None:
    """
    This function picks the "actual" content constraint in force in an SDMX-JSON message.

    The NSI web service keeps two actual constraints per dataflow
    (``CR_A_<ID>`` and ``CR_B_<ID>``), one per release slot, each with a
    ``validFrom`` and, once replaced, a ``validTo``. The one in force has
    started and not ended; failing that, the one that started last. Unlike
    :func:`wrapkit.sdmx.actual_constraint_json`, which takes the first, this
    does not return a replaced constraint.

    Args:
        data (Mapping[str, Any]): A structure message's ``data`` object
            (from :func:`wrapkit.sdmx.parse_json`).
        now (pd.Timestamp | None): The time to judge by (UTC); the current
            time when ``None``.

    Returns:
        Mapping[str, Any] | None: The constraint (read it with
        :func:`wrapkit.sdmx.availability_json`), or ``None`` if there is no
        actual constraint.
    """
    found: Sequence[Mapping[str, Any]] = [
        c
        for key in ("contentConstraints", "dataConstraints")
        for c in data.get(key, [])
        if str(c.get("type", c.get("role", ""))).lower() == "actual"
    ]
    if not found:
        return None
    when = _utc(now) or pd.Timestamp.now(tz="UTC")
    earliest = pd.Timestamp.min.tz_localize("UTC")
    starts = [_utc(c.get("validFrom")) or earliest for c in found]
    live = [
        (start, i)
        for i, (c, start) in enumerate(zip(found, starts, strict=True))
        if start <= when and ((end := _utc(c.get("validTo"))) is None or end > when)
    ]
    pool = live or [(start, i) for i, start in enumerate(starts)]
    _, best = max(pool, key=operator.itemgetter(0))
    return found[best]
