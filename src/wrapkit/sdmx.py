"""
This module holds the SDMX parsing shared by the wrappers of SDMX REST services.

The ECB, BIS and OECD wrappers each carried the same SDMX code: period labels,
dataflow references and series keys, structure messages (SDMX-ML 2.1 or
SDMX-JSON), SDMX-CSV answers, the long frame built from them, and its wide and
tidy reshapes. This module holds that code once. It sends no request: a
wrapper fetches the text and hands it here.

Errors in what a service sent are raised as :class:`SDMXError` unless the
caller passes its own exception class (``error=OECDError``), and their
messages name the service (``source="the OECD"``), so a wrapper keeps the
errors its users already catch.

The long frame has one row per series and observation: ``key`` (the dimension
codes joined by dots), each dimension's code and, with labels, its label
(``<id>_label``), the raw ``time_period``, ``date`` (the period's first day),
``obs_value`` (float) and every attribute, as text. Column names are the
component ids in lower case; a component called ``DATE`` or ``KEY`` gets an
underscore after its name (``date_``), which the frame has a use for itself.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For period start dates and date bounds
import io  # For reading CSV text with pandas
import json  # For parsing SDMX-JSON messages
import logging  # For warning about text observations and undated rows
import math  # For spotting NaN cells
import re  # For the period, reference and key patterns
import xml.etree.ElementTree as ET  # For parsing SDMX-ML  # ruff: ignore[suspicious-xml-etree-import] - safe for this input; see parse_xml
from collections.abc import (
    Iterable,  # For telling code lists from single codes
    Mapping,  # For refusing a mapping given as a code
)
from itertools import (
    chain,  # For joining the codes of several regions
    starmap,  # For the unit labels, row by row
)
from typing import TYPE_CHECKING, Any, NamedTuple  # For type hints and result tuples

import pandas as pd  # For the CSV frames and timestamps

from wrapkit.frames import (
    TIDY_VALUE_COLUMNS,  # For the names the tidy shape has a use for itself
    empty_tidy,  # For the tidy shape without rows
    tidy_frame,  # For the tidy shape
)
from wrapkit.incremental import _to_number  # For reading decimals exactly

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence  # For type hints

__all__ = [
    "DATE",
    "KEY",
    "LABEL",
    "MULTIPLIERS",
    "PERIOD",
    "VALUE",
    "Availability",
    "Component",
    "FlowRef",
    "SDMXError",
    "Structure",
    "actual_constraint_json",
    "actual_constraints_xml",
    "availability_json",
    "availability_xml",
    "build_key",
    "cell_text",
    "codes_text",
    "concept_name",
    "csv_columns",
    "deleted",
    "dimension_columns",
    "key_text",
    "live",
    "parse_dataflows_json",
    "parse_dataflows_xml",
    "parse_flow",
    "parse_json",
    "parse_period",
    "parse_structure_json",
    "parse_structure_xml",
    "parse_xml",
    "period_after",
    "period_bound",
    "period_start",
    "read_csv",
    "spread_attributes",
    "to_tidy",
    "to_wide",
    "typed_frame",
    "unit_label",
    "with_dates",
]

# The logger of the warnings about text observations and undated rows.
_LOGGER = logging.getLogger("wrapkit.sdmx")

#: Column of the series key in the long frame.
KEY = "key"
#: Column of the raw period label.
PERIOD = "time_period"
#: Column of the period's first day.
DATE = "date"
#: Column of the observation value.
VALUE = "obs_value"
#: Suffix of a label column (``ref_area_label``).
LABEL = "_label"

#: The words for common ``UNIT_MULT`` powers of ten.
MULTIPLIERS = {
    "1": "tens",
    "2": "hundreds",
    "3": "thousands",
    "6": "millions",
    "9": "billions",
    "12": "trillions",
    "-2": "hundredths",
    "-3": "thousandths",
}

# The values of an ACTION column that mark a deleted observation: the ECB's
# ``csvdata`` writes "Delete", SDMX-CSV 2.0 writes "D".
_DELETE = frozenset({"Delete", "D"})
_ACTION = "action"

# Observation text that stands for a missing value: marks without a letter or a
# digit ("-", ":", "..") and the usual words.
_NO_VALUE = re.compile(r"[\W_]*|nan|n/?a|null|none", re.IGNORECASE)

# What the errors of the reshapes add: where the periods can still be read.
_LONG_HINT = (
    f" The long frame has them in its column {PERIOD}, but a stored long file "
    "updated by key and date would keep only one of them too."
)

# Period labels, by frequency. A year may carry SDMX's "-A1"; a month may be
# written "2024-06" or "2024-M06".
_YEAR = re.compile(r"^(\d{4})(?:-A1)?$")
_HALF = re.compile(r"^(\d{4})-S([12])$")
_QUARTER = re.compile(r"^(\d{4})-Q([1-4])$")
_MONTH = re.compile(r"^(\d{4})-M?(0[1-9]|1[0-2])$")
_WEEK = re.compile(r"^(\d{4})-W(\d{2})$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Each label pattern with the first day of its period.
_PERIODS: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], dt.date]], ...] = (
    (_YEAR, lambda m: dt.date(int(m[1]), 1, 1)),
    (_HALF, lambda m: dt.date(int(m[1]), 6 * int(m[2]) - 5, 1)),
    (_QUARTER, lambda m: dt.date(int(m[1]), 3 * int(m[2]) - 2, 1)),
    (_MONTH, lambda m: dt.date(int(m[1]), int(m[2]), 1)),
    (_WEEK, lambda m: dt.date.fromisocalendar(int(m[1]), int(m[2]), 1)),
    (_DAY, lambda m: dt.date.fromisoformat(m[0])),
)

# Each label pattern with the length of its period.
_LENGTHS: tuple[tuple[re.Pattern[str], pd.DateOffset], ...] = (
    (_YEAR, pd.DateOffset(years=1)),
    (_HALF, pd.DateOffset(months=6)),
    (_QUARTER, pd.DateOffset(months=3)),
    (_MONTH, pd.DateOffset(months=1)),
    (_WEEK, pd.DateOffset(days=7)),
    (_DAY, pd.DateOffset(days=1)),
)

# Labels that only answers hold. As the bound of a query they are refused:
# "T" is SDMX's trimester of four months, but "T2" is often typed for the
# second quarter. "D" is the day of the year.
_TRIMESTER = re.compile(r"^(\d{4})-T([1-3])$")
_YEAR_DAY = re.compile(r"^(\d{4})-D(\d{3})$")
_TIME = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?$"
)
# The end of a day, which Python reads only from version 3.13 on.
_MIDNIGHT = re.compile(r"T24:00(?::00(?:\.0+)?)?(?=$|Z|[+-])")
# A range: a date or a time, "/" and an XML duration (P1Y6M, P10D, PT1H30M).
_RANGE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[^/]*)/P(?=[\dT])(?:\d+Y)?(?:\d+M)?(?:\d+D)?"
    r"(?:T(?=\d)(?:\d+H)?(?:\d+M)?(?:\d+(?:\.\d+)?S)?)?$"
)
# A time zone, which any label may end in and which does not change a period.
_ZONE = re.compile(r"(?:Z|[+-]\d{2}:\d{2})$")

# A reporting period (2024-Q3, 2024-M06). pandas.Timestamp reads some of them
# as a time of day: 2024-M06 as six seconds past midnight on 1 January.
_REPORTING = re.compile(r"^\s*\d{4}-[ASTQMWD]\d", re.IGNORECASE)

# The last instant a date can hold, for a period that ends with the year 9999.
_LAST_INSTANT = pd.Timestamp("9999-12-31T23:59:59.999999")

_PERIOD_HINT = "use 2024, 2024-S1, 2024-Q2, 2024-06, 2024-W23 or 2024-06-03."

# A dataflow reference: ``ID``, ``AGENCY,ID`` or ``AGENCY,ID,VERSION``.
_ID = r"[A-Za-z0-9_@$\-]+(?:\.[A-Za-z0-9_@$\-]+)*"
_FLOW = re.compile(rf"^(?:({_ID}),)?({_ID})(?:,([0-9][0-9.]*|latest)?)?$")

# A series key: codes, ``+`` alternatives and dots between dimensions.
_KEY_TEXT = re.compile(r"^[A-Za-z0-9_@$\-+.]*$")

# The version of an SDMX artefact: numbers joined by dots.
_VERSION = re.compile(r"^\d+(?:\.\d+)*$")

# An SDMX component id: in capitals, as an SDMX-CSV header with label columns
# needs it to be told from a label; in one case or the other; in any case.
_COMPONENT = re.compile(r"^[A-Z][A-Z0-9_]*$")
_ONE_CASE = re.compile(r"^(?:[A-Z][A-Z0-9_\-]*|[a-z][a-z0-9_\-]*)$")
_ANY_CASE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]*$")

# The leading columns of SDMX-CSV 2.0, then 1.0's single one.
_LEAD = ("STRUCTURE", "STRUCTURE_ID", "STRUCTURE_NAME", "ACTION")
_LEAD_V1 = "DATAFLOW"

# An SDMX URN: ``urn:...Codelist=BIS:CL_FREQ(1.0)``, with ``.ITEM`` after it
# for an item of a scheme.
_URN = re.compile(r"=([^:=]+):([^(]+)\(([^)]*)\)(?:\.(.+))?$")

# SDMX-ML 2.1 namespaces of the structure messages.
_NS = {
    "mes": "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message",
    "str": "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/structure",
    "com": "http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common",
}
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


class SDMXError(RuntimeError):
    """This class signals that an SDMX service sent something that is not the SDMX message expected."""


# --------------------------------------------------------------------------- #
# Periods
# --------------------------------------------------------------------------- #
def period_start(label: object) -> pd.Timestamp | None:
    """
    This function returns the first day of an SDMX period label, or ``None`` if it is not one.

    Unlike :func:`wrapkit.frames.period_start`, which reads loose user input,
    this reads the labels SDMX services write, including half-years and ISO
    weeks. The labels that only answers hold (trimesters, days of the year,
    times and ranges) are dated by :func:`with_dates` and are ``None`` here,
    so a check of a query's bounds refuses them.

    Args:
        label (object): A label such as ``2024``, ``2024-A1``, ``2024-S2``,
            ``2024-Q3``, ``2024-07``, ``2024-M07``, ``2024-W27`` or
            ``2024-07-01``.

    Returns:
        pd.Timestamp | None: The period's first day (a week starts on its ISO
        Monday), or ``None``.
    """
    text = str(label).strip().upper()
    for pattern, first_day in _PERIODS:
        if m := pattern.match(text):
            try:
                return pd.Timestamp(first_day(m))
            except ValueError:  # week 53 of a 52-week year, 2024-02-30
                return None
    return None


def _moment(text: str) -> dt.datetime:
    """
    This function reads a point in time, in UTC when it names a zone.

    So two observations stay apart when their clocks read the same, as in the
    hour that repeats when summer time ends.

    Args:
        text (str): Such as ``2024-06-03T14:00:00+02:00``.

    Returns:
        dt.datetime: The time, without a zone.
    """
    text, late = _MIDNIGHT.subn("T00:00", text)
    moment = dt.datetime.fromisoformat(text) + dt.timedelta(days=late)
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(dt.UTC).replace(tzinfo=None)


def _label_start(label: object) -> pd.Timestamp | None:
    """
    This function returns the first day of a period label in an answer.

    Args:
        label (object): A label :func:`period_start` reads, or one that only
            answers hold: a trimester (``2024-T2`` starts in May), a day of
            the year (``2024-D183``), a time (``2024-07-01T14:00:00``) or a
            range (``2024-07-01/P10D``), any of them with a time zone.

    Returns:
        pd.Timestamp | None: The first day; for a time the time itself, in
        UTC when it names a zone; ``None`` for any other text.
    """
    text = str(label).strip().upper()
    if m := _RANGE.match(text):
        text = m[1]
    try:
        if _TIME.match(text):
            return pd.Timestamp(_moment(text))
        text = _ZONE.sub("", text)
        if m := _TRIMESTER.match(text):
            return pd.Timestamp(dt.date(int(m[1]), 4 * int(m[2]) - 3, 1))
        if m := _YEAR_DAY.match(text):
            date = dt.date(int(m[1]), 1, 1) + dt.timedelta(days=int(m[2]) - 1)
            return pd.Timestamp(date) if date.year == int(m[1]) else None
    except (ValueError, OverflowError):  # hour 25, or before the year 1 in UTC
        return None
    return period_start(text)


def parse_period(label: str) -> pd.Timestamp:
    """
    This function turns an SDMX period label into the first day of the period.

    Args:
        label (str): The label (see :func:`period_start`).

    Returns:
        pd.Timestamp: The period start.

    Raises:
        ValueError: If ``label`` is not a period label.
    """
    start = period_start(label)
    if start is None:
        msg = f"Cannot parse period {label!r}; {_PERIOD_HINT}"
        raise ValueError(msg)
    return start


def period_after(label: str) -> pd.Timestamp:
    """
    This function returns the first day after the period of a label.

    An end bound covers its whole period: ``end="2024"`` runs to the end of
    2024, so the day after is 2025-01-01.

    Args:
        label (str): A period label.

    Returns:
        pd.Timestamp: The first day of the next period; the last instant of
        the year 9999 for a period that ends with it (services write 9999 for
        "no end", and no later date exists).
    """
    start = parse_period(label)
    text = label.strip().upper()
    length = next(step for pattern, step in _LENGTHS if pattern.match(text))
    try:
        return start + length
    except (ValueError, OverflowError):  # past the year 9999
        return _LAST_INSTANT


def period_bound(value: str | dt.date | None, name: str) -> str | None:
    """
    This function checks a ``start``/``end`` argument and returns it as a query parameter.

    Args:
        value (str | dt.date | None): A period label or a date.
        name (str): The argument name, for the error message.

    Returns:
        str | None: The label in upper case (dates in ISO form), or ``None``.

    Raises:
        ValueError: If the value is not a period label.
    """
    if value is None:
        return None
    if isinstance(value, dt.date):
        day = value.date() if isinstance(value, dt.datetime) else value
        return day.isoformat()
    label = str(value).strip().upper()
    if period_start(label) is None:
        msg = f"{name}={value!r} is not a period; {_PERIOD_HINT}"
        raise ValueError(msg)
    return label


# --------------------------------------------------------------------------- #
# Dataflows and keys
# --------------------------------------------------------------------------- #
class FlowRef(NamedTuple):
    """
    This class holds a dataflow reference: agency (if known), id and version (if pinned).

    Attributes:
        agency (str | None): The maintenance agency, ``None`` when not given.
        id (str): The dataflow id.
        version (str | None): The version, ``None`` for the latest.
    """

    agency: str | None
    id: str
    version: str | None

    def data_ref(self) -> str:
        """
        This method returns the reference a data query takes.

        Returns:
            str: ``AGENCY,ID,VERSION`` (an empty version means the latest).
        """
        return f"{self.agency or ''},{self.id},{self.version or ''}"

    def structure_path(self) -> str:
        """
        This method returns the dataflow's path in a structure query.

        Returns:
            str: ``AGENCY/ID/VERSION``, with ``all`` for an unknown agency and
            ``latest`` for an unpinned version.
        """
        return f"{self.agency or 'all'}/{self.id}/{self.version or 'latest'}"

    def text(self) -> str:
        """
        This method returns the reference as a user writes it.

        Returns:
            str: ``AGENCY,ID`` or ``ID``, with ``,VERSION`` when pinned. A
            pinned reference without an agency is ``all,ID,VERSION``, because
            SDMX reads ``ID,VERSION`` as an agency and an id.
        """
        if self.version:
            return f"{self.agency or 'all'},{self.id},{self.version}"
        return f"{self.agency},{self.id}" if self.agency else self.id


def parse_flow(
    flow: str, *, default_agency: str | None = None, example: str = "AGENCY,ID"
) -> FlowRef:
    """
    This function parses and checks a dataflow reference.

    Case is kept: services match identifiers exactly.

    Args:
        flow (str): ``ID``, ``AGENCY,ID`` or ``AGENCY,ID,VERSION``;
            ``latest`` as the version means none.
        default_agency (str | None): The agency of a bare id (``"BIS"``), or
            ``None`` to leave it unknown.
        example (str): A reference shown in the error message.

    Returns:
        FlowRef: The parts.

    Raises:
        ValueError: If it is not a dataflow reference.
    """
    text = re.sub(r"\s+", "", str(flow))
    m = _FLOW.match(text)
    if not m:
        msg = (
            f"{flow!r} is not a dataflow reference; use the id, AGENCY,ID or "
            f"AGENCY,ID,VERSION ({example})."
        )
        raise ValueError(msg)
    version = m[3] if m[3] and m[3] != "latest" else None
    return FlowRef(m[1] or default_agency, m[2], version)


def codes_text(value: object) -> str:
    """
    This function renders one dimension's value in a key: a code, ``+`` alternatives or a wildcard.

    Args:
        value (object): A code (``"USA"`` or ``"USA+DEU"``), several codes,
            or ``None`` for any. Any other scalar (such as the int ``5``) is
            one code; ``5.0``, which pandas makes of 5 in a column with a
            gap, is the code ``5``.

    Returns:
        str: The key part (empty for a wildcard). ``ValueError`` is raised
        for what cannot be a code (see :func:`build_key`).
    """
    if value is None:
        return ""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        return _code(value)
    return "+".join(filter(None, map(_code, value)))


def _code(value: object) -> str:
    """
    This function returns the text of one code of a key.

    Args:
        value (object): The code, or text with several joined by ``+``.

    Returns:
        str: The code, trimmed.

    Raises:
        ValueError: If it is a missing value, bytes, a collection, or holds a
            dot, which would add a dimension to the key.
    """
    plain = isinstance(value, str) or not isinstance(value, Iterable)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if not plain or pd.isna(value) or "." in text:
        msg = (
            f"{value!r} is not a code of an SDMX key; give text without a dot, "
            "a list of codes, or None for any code."
        )
        raise ValueError(msg)
    return text


def build_key(dimensions: Sequence[str], values: Mapping[str, Any]) -> str:
    """
    This function builds a series key from dimension values, in the data structure's order.

    Dimension ids match ignoring case (``ref_area`` or ``REF_AREA``). A
    dimension left out, or given ``None`` or an empty list, is a wildcard.
    Codes are kept as given: services match them exactly.

    Args:
        dimensions (Sequence[str]): The dimension ids in key order.
        values (Mapping[str, Any]): Dimension id to a code, a ``+``-joined
            string of codes, a list of codes or ``None``.

    Returns:
        str: The key, such as ``USA+DEU.M.LI......``.

    Raises:
        ValueError: If a name is not one of the dimensions, or a value cannot
            be a code: a missing value in a list, bytes, a mapping, or text
            with a dot.
    """
    order = [d.upper() for d in dimensions]
    given = {str(k).strip().upper(): v for k, v in values.items()}
    if unknown := sorted(set(given) - set(order)):
        msg = (
            f"Unknown dimension(s) {', '.join(unknown)}; the key's dimensions "
            f"are {', '.join(order)}."
        )
        raise ValueError(msg)
    return ".".join(codes_text(given.get(d)) for d in order)


def key_text(key: str, *, example: str = "USA.M.LI") -> str:
    """
    This function normalises and checks a key string.

    Args:
        key (str): Codes joined by dots; ``all`` (or nothing) for every
            series.
        example (str): A key shown in the error message.

    Returns:
        str: The key without blanks (``all`` for an empty one, or one of
        dots only).

    Raises:
        ValueError: If it holds characters a key cannot have.
    """
    text = re.sub(r"\s+", "", str(key))
    # Dots alone leave every dimension open, the same as "all". Sent as is,
    # "." or ".." would be a dot segment, which requests and httpx remove
    # from the path (".../data/FLOW/.." would ask for ".../data/").
    if not text or text.lower() == "all" or not text.strip("."):
        return "all"
    if not _KEY_TEXT.match(text):
        msg = f"{key!r} is not a series key (codes joined by dots, such as {example})."
        raise ValueError(msg)
    return text


# --------------------------------------------------------------------------- #
# Structure messages
# --------------------------------------------------------------------------- #
class Component(NamedTuple):
    """
    This class describes a dimension or attribute of a data structure.

    Attributes:
        id (str): The component id (``REF_AREA``).
        position (int | None): The position the message states for it
            (dimensions only), for information: the place in the key is the
            order of :attr:`Structure.dimensions`.
        codelist (tuple[str, str, str] | None): Its code list as (agency,
            id, version), its concept's when it names none itself, or ``None``
            for free text. The measure dimension of SDMX 2.1 takes its codes
            from the concept scheme named here; their names are in
            :attr:`Structure.concepts`.
        concept (tuple[str, str]): Its concept as (scheme id, concept id).
    """

    id: str
    position: int | None
    codelist: tuple[str, str, str] | None
    concept: tuple[str, str]


class Availability(NamedTuple):
    """
    This class records what a dataflow (or a key of it) holds, from an "actual" content constraint.

    Attributes:
        flow (str): The dataflow, ``AGENCY,ID`` (empty when not attached).
        updated (pd.Timestamp | None): When the data last changed (the
            constraint's ``validFrom``, UTC), if given.
        observations (int | None): The number of observations (the
            ``obs_count`` annotation), if given.
        series (int | None): The number of series (the ``series_count``
            annotation), if given.
        start (pd.Timestamp | None): The first period with data, if given.
        end (pd.Timestamp | None): The last period with data, if given.
        codes (dict[str, tuple[str, ...]]): Each dimension's codes that have
            data, from every region of the constraint. A dimension that is
            missing is not limited, as far as the constraint says.
    """

    flow: str
    updated: pd.Timestamp | None
    observations: int | None
    series: int | None
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    codes: dict[str, tuple[str, ...]]


class Structure(NamedTuple):
    """
    This class holds the parts of a dataflow's structure message the wrappers use.

    Attributes:
        flow (FlowRef): The dataflow, with its agency.
        name (str): The dataflow's English name.
        dimensions (tuple[Component, ...]): The dimensions, in key order,
            which is the order the message lists them in.
        attributes (tuple[Component, ...]): The attributes.
        concepts (dict[tuple[str, str], str]): (scheme id, concept id) to
            the concept's name.
        codelists (dict[tuple[str, str, str], dict[str, str]]): (agency, id,
            version) to each code's name. One message can hold two versions
            of a list, hence the version in the key.
        availability (Availability | None): The "actual" content constraint,
            when the message has one.
    """

    flow: FlowRef
    name: str
    dimensions: tuple[Component, ...]
    attributes: tuple[Component, ...]
    concepts: dict[tuple[str, str], str]
    codelists: dict[tuple[str, str, str], dict[str, str]]
    availability: Availability | None


def concept_name(structure: Structure, component: Component) -> str:
    """
    This function returns a component's concept name.

    Args:
        structure (Structure): The structure.
        component (Component): A dimension or attribute.

    Returns:
        str: The name; a concept of the same id in another scheme when the
        exact one is missing; the component id when there is none.
    """
    if name := structure.concepts.get(component.concept):
        return name
    by_id = [
        n for (_, cid), n in structure.concepts.items() if cid == component.concept[1]
    ]
    return by_id[0] if by_id else component.id


def _utc(text: object) -> pd.Timestamp | None:
    """
    This function parses a timestamp from a structure message.

    Args:
        text (object): Such as ``2026-11-09T11:29:45Z``, or ``None``.

    Returns:
        pd.Timestamp | None: The time (UTC when no zone is given), or ``None``.
    """
    if not text:
        return None
    try:
        stamp = pd.Timestamp(str(text).strip())
    except ValueError:
        return None
    if pd.isna(stamp):
        return None
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _naive(stamp: pd.Timestamp | None) -> pd.Timestamp | None:
    """
    This function drops the zone of a UTC timestamp, for a period start or end.

    Args:
        stamp (pd.Timestamp | None): A UTC timestamp.

    Returns:
        pd.Timestamp | None: The same wall time without a zone.
    """
    return stamp.tz_localize(None) if stamp is not None else None


def _count(text: object) -> int | None:
    """
    This function reads a count from an annotation title.

    Args:
        text (object): The title.

    Returns:
        int | None: The count, or ``None`` when it is not a whole number.
    """
    title = str(text or "").strip()
    return int(title) if title.isdigit() else None


class _Region(NamedTuple):
    """
    This class holds a cube region of a content constraint, read from either format.

    Attributes:
        included (bool): Whether the region holds data; an excluded one names
            what is absent.
        codes (dict[str, tuple[str, ...]]): Dimension id to the codes listed,
            empty when they are the ones left out.
        span (tuple[object, object] | None): The first and the last period,
            as text, or ``None`` without a time range.
    """

    included: bool
    codes: dict[str, tuple[str, ...]]
    span: tuple[object, object] | None


def _flag(value: object) -> bool:
    """
    This function reads the flag that says whether a region or its values are included.

    Args:
        value (object): The flag, ``None`` when absent.

    Returns:
        bool: ``False`` only for a flag that says so: SDMX includes by default.
    """
    return str(value).strip().lower() not in {"false", "0"}


def _region_period(text: object) -> pd.Timestamp | None:
    """
    This function reads the start or the end of a region's time range.

    Args:
        text (object): A time or a period label, or ``None``.

    Returns:
        pd.Timestamp | None: The time in UTC, without a zone; the period's
        first day; or ``None``.
    """
    if _REPORTING.match(str(text)):
        return _label_start(text)
    return _naive(_utc(text))


def _coverage(
    regions: Sequence[_Region],
) -> tuple[pd.Timestamp | None, pd.Timestamp | None, dict[str, tuple[str, ...]]]:
    """
    This function joins the regions of a content constraint.

    A region holds every code of a dimension it does not name, so a dimension
    is listed only when every included region names it. An excluded region
    takes codes away only when it names a single dimension: with two, each of
    its codes may still have data with other codes of the other dimension.

    Args:
        regions (Sequence[_Region]): The regions.

    Returns:
        tuple[pd.Timestamp | None, pd.Timestamp | None, dict[str, tuple[str, ...]]]:
        The first period, the last period and each dimension's codes.
    """
    held = [r for r in regions if r.included]
    if not held:
        return None, None, {}
    absent: dict[str, set[str]] = {}
    for region in regions:
        if not region.included and len(region.codes) == 1:
            ((dim, values),) = region.codes.items()
            absent.setdefault(dim, set()).update(values)
    codes = {}
    for dim in held[0].codes:
        lists = [r.codes.get(dim, ()) for r in held]
        if all(lists):
            joined = dict.fromkeys(chain.from_iterable(lists))
            codes[dim] = tuple(c for c in joined if c not in absent.get(dim, ()))
    starts = [_region_period(r.span[0]) if r.span else None for r in held]
    ends = [_region_period(r.span[1]) if r.span else None for r in held]
    known_starts = [s for s in starts if s is not None]
    known_ends = [e for e in ends if e is not None]
    return (
        min(known_starts) if len(known_starts) == len(held) else None,
        max(known_ends) if len(known_ends) == len(held) else None,
        codes,
    )


def _version(value: object) -> tuple[int, ...] | str:
    """
    This function returns a version in a form that compares equal for equal versions.

    Args:
        value (object): Such as ``1.0``.

    Returns:
        tuple[int, ...] | str: Its numbers without the zeros at the end, so
        ``2``, ``2.0`` and ``2.0.0`` agree; the text when it is not numbers.
    """
    text = str(value)
    if not _VERSION.match(text):
        return text
    parts = [int(part) for part in text.split(".")]
    while parts and not parts[-1]:
        parts.pop()
    return tuple(parts)


def _pick_flow[A: (ET.Element, Mapping[str, Any])](
    flows: Iterable[A], flow: FlowRef, *, source: str, error: type[Exception]
) -> A:
    """
    This function picks the dataflow asked for from a structure message.

    Args:
        flows (Iterable[A]): The message's dataflows.
        flow (FlowRef): The dataflow asked for (its agency may be unknown).
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        A: The dataflow: the pinned version (or one that states none), the
        first one without a pinned version.

    Raises:
        error: If the message has no such dataflow, or not the pinned version.
        ValueError: If a bare id matches dataflows of several agencies.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    agency = None if flow.agency == "all" else flow.agency
    named = [
        d
        for d in flows
        if d.get("id", "") == flow.id
        and (agency is None or d.get("agencyID", agency) == agency)
    ]
    found = named
    if flow.version:
        wanted = _version(flow.version)
        found = [d for d in named if _version(d.get("version", "") or flow.version) == wanted]  # fmt: skip
    if not found:
        sent = ", ".join(str(d.get("version", "")) for d in named)
        msg = (
            f"{_capital(source)} sent no dataflow {flow.text()}"
            f"{f'; it sent version {sent}' if sent else ''}."
        )
        raise error(msg)
    if len(agencies := sorted({str(d.get("agencyID", "")) for d in found})) > 1:
        msg = (
            f"{flow.id} exists for several agencies ({', '.join(agencies)}); "
            f"use AGENCY,{flow.id}."
        )
        raise ValueError(msg)
    return found[0]


def _pick_structure[A: (ET.Element, Mapping[str, Any])](
    dsds: Sequence[A], dsd_id: str, version: str, *, what: str, error: type[Exception]
) -> A:
    """
    This function picks the data structure a dataflow names from a structure message.

    Args:
        dsds (Sequence[A]): The message's data structures.
        dsd_id (str): The id the dataflow names, ``""`` for none.
        version (str): The version it names, ``""`` for none.
        what (str): The start of the error message, which names the service
            and the dataflow.
        error (type[Exception]): The exception class to raise.

    Returns:
        A: The data structure; the first one when the message lacks it.

    Raises:
        error: If the message has no data structure.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    if not dsds:
        raise error(what)
    for dsd in dsds:
        same = not version or _version(dsd.get("version", "") or "") == _version(version)  # fmt: skip
        if same and dsd.get("id", "") == dsd_id:
            return dsd
    return dsds[0]


# --- SDMX-ML 2.1 ------------------------------------------------------------ #
def parse_xml(
    text: str, *, source: str = "the service", error: type[Exception] = SDMXError
) -> ET.Element:
    """
    This function parses an SDMX-ML message.

    The message comes from a statistics service over HTTPS. The standard-library
    parser (expat >= 2.4.1, bundled with every supported Python) never resolves
    external entities and caps entity expansion, which covers the attacks
    ``defusedxml`` guards against.

    Args:
        text (str): The XML document.
        source (str): The service, for the error message (``"the OECD"``).
        error (type[Exception]): The exception class to raise.

    Returns:
        ET.Element: The root element.

    Raises:
        error: If the text is not XML.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    try:
        return ET.fromstring(text)  # ruff: ignore[suspicious-xml-element-tree-usage] - see docstring
    except ET.ParseError as exc:
        msg = f"Unexpected answer from {source} (not XML): {text[:200]!r}"
        raise error(msg) from exc


def _message_text(parts: Iterable[tuple[object, object]]) -> str:
    """
    This function joins the errors of an SDMX error message into one line.

    Args:
        parts (Iterable[tuple[object, object]]): The text and the code of
            each error.

    Returns:
        str: Such as ``No results found (code 100)``.
    """
    lines = []
    for text, code in parts:
        line = " ".join(str(text or "no details").split())
        lines.append(f"{line} (code {code})" if code else line)
    return "; ".join(lines)


def _xml_errors(root: ET.Element) -> str:
    """
    This function returns the errors of an SDMX-ML error message.

    Args:
        root (ET.Element): The message.

    Returns:
        str: The errors in one line, ``""`` for any other message.
    """
    if root.tag.rpartition("}")[2] != "Error":
        return ""
    parts = []
    for item in root.findall("{*}ErrorMessage"):
        texts = item.findall("{*}Text")
        english = [t for t in texts if t.get(_XML_LANG) == "en"]
        text = (english or texts)[0].text if texts else None
        parts.append((text, item.get("code")))
    return _message_text(parts) or "no details"


def _structure_message(text: str, *, source: str, error: type[Exception]) -> ET.Element:
    """
    This function parses an SDMX-ML structure message, refusing any other document.

    Args:
        text (str): The XML document.
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        ET.Element: The root element.

    Raises:
        error: If it is not XML, an SDMX error message or not SDMX at all,
            such as a web page.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    root = parse_xml(text, source=source, error=error)
    if errors := _xml_errors(root):
        msg = f"{_capital(source)} sent an error message: {errors}."
        raise error(msg)
    if "sdmx" not in root.tag.lower():
        msg = f"Unexpected answer from {source} (not SDMX-ML): {text[:200]!r}"
        raise error(msg)
    return root


def _xml_ref(parent: ET.Element | None) -> tuple[str, str, str, str]:
    """
    This function reads a reference, written as a ``Ref``, a ``URN`` or both.

    Args:
        parent (ET.Element | None): The element that holds it, such as
            ``str:ConceptIdentity``.

    Returns:
        tuple[str, str, str, str]: Agency, id and version of the artefact and
        the item in it (``""`` where absent), as :func:`_urn`.
    """
    ref = parent.find("Ref") if parent is not None else None
    if parent is None or ref is None:
        return _urn(parent.findtext("URN") if parent is not None else None)
    agency, own = ref.get("agencyID", ""), ref.get("id", "")
    if scheme := ref.get("maintainableParentID"):
        return agency, scheme, ref.get("maintainableParentVersion", ""), own
    return agency, own, ref.get("version", ""), ""


def _xml_name(element: ET.Element) -> str:
    """
    This function returns an element's English name (or its first name, or its id).

    Args:
        element (ET.Element): A dataflow, concept, codelist or code.

    Returns:
        str: The name.
    """
    names = element.findall("com:Name", _NS)
    for name in names:
        if name.get(_XML_LANG) == "en" and name.text:
            return name.text.strip()
    if names and names[0].text:
        return names[0].text.strip()
    return element.get("id", "")


def parse_dataflows_xml(
    text: str, *, source: str = "the service", error: type[Exception] = SDMXError
) -> pd.DataFrame:
    """
    This function reads a dataflow list in SDMX-ML.

    Args:
        text (str): A ``dataflow/...`` structure message (stubs suffice).
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        pd.DataFrame: Columns ``[agency, flow, version, name, structure]``
        (``structure`` is the data structure's id), sorted by agency and flow.
    """
    rows = [
        {
            "agency": flow.get("agencyID", ""),
            "flow": flow.get("id", ""),
            "version": flow.get("version", ""),
            "name": _xml_name(flow),
            "structure": _xml_ref(flow.find("str:Structure", _NS))[1],
        }
        for flow in _structure_message(text, source=source, error=error).iter(f"{{{_NS['str']}}}Dataflow")
    ]  # fmt: skip
    frame = pd.DataFrame(
        rows, columns=["agency", "flow", "version", "name", "structure"]
    )
    return frame.sort_values(["agency", "flow"]).reset_index(drop=True)


def _xml_enumeration(
    representation: ET.Element | None,
) -> tuple[str, str, str] | None:
    """
    This function returns the code list a representation names.

    Args:
        representation (ET.Element | None): A ``str:LocalRepresentation`` or
            ``str:CoreRepresentation``.

    Returns:
        tuple[str, str, str] | None: (agency, id, version), or ``None``
        without one.
    """
    if representation is None:
        return None
    agency, list_id, version, _ = _xml_ref(representation.find("str:Enumeration", _NS))
    return (agency, list_id, version) if list_id else None


def _xml_component(
    element: ET.Element, core: Mapping[tuple[str, str], tuple[str, str, str]]
) -> Component:
    """
    This function reads a dimension or attribute definition.

    Args:
        element (ET.Element): A ``str:Dimension``, ``str:MeasureDimension``
            or ``str:Attribute``.
        core (Mapping[tuple[str, str], tuple[str, str, str]]): (scheme id,
            concept id) to the concept's code list, for a component without
            a representation of its own.

    Returns:
        Component: Its id, stated position, code list and concept.
    """
    local = element.find("str:LocalRepresentation", _NS)
    identity = element.find("str:ConceptIdentity", _NS)
    position = element.get("position")
    cid = element.get("id", "")
    _, scheme, _, item = _xml_ref(identity)
    concept = (scheme, item or cid)
    return Component(
        cid,
        int(position) if position else None,
        core.get(concept) if local is None else _xml_enumeration(local),
        concept,
    )


def availability_xml(constraint: ET.Element) -> Availability:
    """
    This function reads an "actual" content constraint in SDMX-ML.

    Args:
        constraint (ET.Element): A ``str:ContentConstraint`` of type Actual.

    Returns:
        Availability: Its update time, counts, period range and codes.
    """
    ref = constraint.find("str:ConstraintAttachment/str:Dataflow/Ref", _NS)
    flow = f"{ref.get('agencyID', '')},{ref.get('id', '')}" if ref is not None else ""
    counts: dict[str, int | None] = {}
    for note in constraint.findall("com:Annotations/com:Annotation", _NS):
        counts[note.get("id", "")] = _count(
            note.findtext("com:AnnotationTitle", "", _NS)
        )
    regions = []
    for region in constraint.findall("str:CubeRegion", _NS):
        codes: dict[str, tuple[str, ...]] = {}
        span = None
        for kv in region.findall("com:KeyValue", _NS):
            values = tuple((v.text or "").strip() for v in kv.findall("com:Value", _NS))
            listed = _flag(kv.get("include"))
            codes[kv.get("id", "")] = values if listed else ()
            if (r := kv.find("com:TimeRange", _NS)) is not None and listed:
                span = (
                    r.findtext("com:StartPeriod", None, _NS),
                    r.findtext("com:EndPeriod", None, _NS),
                )
        regions.append(_Region(_flag(region.get("include")), codes, span))
    start, end, held = _coverage(regions)
    return Availability(
        flow=flow,
        updated=_utc(constraint.get("validFrom")),
        observations=counts.get("obs_count"),
        series=counts.get("series_count"),
        start=start,
        end=end,
        codes=held,
    )


def actual_constraints_xml(root: ET.Element) -> list[ET.Element]:
    """
    This function returns the "actual" content constraints of an SDMX-ML message.

    Args:
        root (ET.Element): The message.

    Returns:
        list[ET.Element]: The ``str:ContentConstraint`` elements of type
        Actual.
    """
    return [
        c
        for c in root.iter(f"{{{_NS['str']}}}ContentConstraint")
        if c.get("type") == "Actual"
    ]


def parse_structure_xml(
    text: str,
    flow: FlowRef,
    *,
    source: str = "the service",
    error: type[Exception] = SDMXError,
) -> Structure:
    """
    This function reads a dataflow's SDMX-ML structure message (with its references).

    Only the dimensions of the dimension list count: ``str:Dimension`` also
    appears inside attribute relationships.

    Args:
        text (str): The structure message.
        flow (FlowRef): The dataflow asked for (its agency may be unknown).
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        Structure: The dataflow (with its agency), dimensions in key order,
        attributes, concept names, code lists and availability.

    Raises:
        error: If the message has no such dataflow or no data structure.
        ValueError: If a bare id matches dataflows of several agencies.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    root = _structure_message(text, source=source, error=error)
    dataflow = _pick_flow(
        root.iter(f"{{{_NS['str']}}}Dataflow"), flow, source=source, error=error
    )
    _, dsd_id, dsd_version, _ = _xml_ref(dataflow.find("str:Structure", _NS))
    dsd = _pick_structure(
        root.findall(".//str:DataStructures/str:DataStructure", _NS),
        dsd_id,
        dsd_version,
        what=f"{_capital(source)} sent no data structure for {flow.text()}.",
        error=error,
    )
    # The measure dimension is part of the key; the time dimension is not.
    dims = [
        d
        for d in dsd.findall(".//str:DimensionList/*", _NS)
        if d.tag.rpartition("}")[2] in {"Dimension", "MeasureDimension"}
    ]
    attrs = dsd.findall(".//str:AttributeList/str:Attribute", _NS)
    core = {
        (scheme.get("id", ""), c.get("id", "")): codelist
        for scheme in root.iter(f"{{{_NS['str']}}}ConceptScheme")
        for c in scheme.findall("str:Concept", _NS)
        if (codelist := _xml_enumeration(c.find("str:CoreRepresentation", _NS)))
    }
    concepts = {
        (scheme.get("id", ""), c.get("id", "")): _xml_name(c)
        for scheme in root.iter(f"{{{_NS['str']}}}ConceptScheme")
        for c in scheme.findall("str:Concept", _NS)
    }
    codelists = {
        (cl.get("agencyID", ""), cl.get("id", ""), cl.get("version", "")): {
            c.get("id", ""): _xml_name(c) for c in cl.findall("str:Code", _NS)
        }
        for cl in root.iter(f"{{{_NS['str']}}}Codelist")
    }
    actual = actual_constraints_xml(root)
    return Structure(
        flow=FlowRef(dataflow.get("agencyID", ""), flow.id, flow.version),
        name=_xml_name(dataflow),
        dimensions=tuple(_xml_component(d, core) for d in dims),
        attributes=tuple(_xml_component(a, core) for a in attrs),
        concepts=concepts,
        codelists=codelists,
        availability=availability_xml(actual[0]) if actual else None,
    )


# --- SDMX-JSON -------------------------------------------------------------- #
def parse_json(
    text: str, *, source: str = "the service", error: type[Exception] = SDMXError
) -> dict[str, Any]:
    """
    This function parses an SDMX-JSON structure message and returns its ``data`` part.

    Args:
        text (str): The SDMX-JSON document.
        source (str): The service, for the error message.
        error (type[Exception]): The exception class to raise.

    Returns:
        dict[str, Any]: The message's ``data`` object (empty if missing).

    Raises:
        error: If the text is not an SDMX-JSON message, or holds errors and no
            data.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    try:
        message = json.loads(text)
    except (
        ValueError,
        RecursionError,
    ) as exc:  # RecursionError: JSON nested too deeply to parse
        msg = f"Unexpected answer from {source} (not JSON): {text[:200]!r}"
        raise error(msg) from exc
    if not isinstance(message, dict):
        msg = f"Unexpected answer from {source} (not an SDMX-JSON message): {text[:200]!r}"
        raise error(msg)
    data = message.get("data")
    if not isinstance(data, dict):
        data = {}
    if not any(data.values()) and (errors := _json_errors(message)):
        msg = f"{_capital(source)} sent an error message: {errors}."
        raise error(msg)
    return data


def _json_errors(message: Mapping[str, Any]) -> str:
    """
    This function returns the errors of an SDMX-JSON message.

    Args:
        message (Mapping[str, Any]): The message.

    Returns:
        str: The errors in one line, ``""`` for a message without any.
    """
    errors = message.get("errors")
    if not isinstance(errors, list):
        return ""
    return _message_text(
        (e.get("detail") or e.get("title"), e.get("code"))
        if isinstance(e, dict)
        else (e, None)
        for e in errors
    )


def _urn(urn: object) -> tuple[str, str, str, str]:
    """
    This function splits an SDMX URN.

    Args:
        urn (object): Such as ``urn:...Codelist=BIS:CL_FREQ(1.0)`` or
            ``urn:...Concept=BIS:STANDALONE_CONCEPT_SCHEME(1.0).FREQ``.

    Returns:
        tuple[str, str, str, str]: Agency, id, version and item (``""`` where
        absent; all empty for anything that is not a URN).
    """
    m = _URN.search(str(urn or ""))
    if not m:
        return "", "", "", ""
    return m[1], m[2], m[3], m[4] or ""


def _json_name(item: Mapping[str, Any]) -> str:
    """
    This function returns an item's English name (or its name, or its id).

    Args:
        item (Mapping[str, Any]): A dataflow, concept, codelist or code.

    Returns:
        str: The name.
    """
    names = item.get("names")
    if isinstance(names, dict) and names.get("en"):
        return str(names["en"]).strip()
    if item.get("name"):
        return str(item["name"]).strip()
    return str(item.get("id", ""))


def parse_dataflows_json(
    text: str, *, source: str = "the service", error: type[Exception] = SDMXError
) -> pd.DataFrame:
    """
    This function reads a dataflow list in SDMX-JSON.

    Args:
        text (str): A ``dataflow/...`` structure message (stubs suffice).
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        pd.DataFrame: Columns ``[agency, flow, version, name, structure]``,
        sorted by agency and flow.
    """
    rows = [
        {
            "agency": str(flow.get("agencyID", "")),
            "flow": str(flow.get("id", "")),
            "version": str(flow.get("version", "")),
            "name": _json_name(flow),
            "structure": _urn(flow.get("structure"))[1],
        }
        for flow in parse_json(text, source=source, error=error).get("dataflows", [])
    ]
    frame = pd.DataFrame(
        rows, columns=["agency", "flow", "version", "name", "structure"]
    )
    return frame.sort_values(["agency", "flow"]).reset_index(drop=True)


def _json_enumeration(representation: object) -> tuple[str, str, str] | None:
    """
    This function returns the code list a representation names.

    Args:
        representation (object): A ``localRepresentation`` or
            ``coreRepresentation`` object.

    Returns:
        tuple[str, str, str] | None: (agency, id, version), or ``None``
        without one.
    """
    if not isinstance(representation, dict):
        return None
    agency, list_id, version, _ = _urn(representation.get("enumeration"))
    return (agency, list_id, version) if list_id else None


def _json_component(
    item: Mapping[str, Any], core: Mapping[tuple[str, str], tuple[str, str, str]]
) -> Component:
    """
    This function reads a dimension or attribute definition.

    Args:
        item (Mapping[str, Any]): A dimension or attribute object.
        core (Mapping[tuple[str, str], tuple[str, str, str]]): (scheme id,
            concept id) to the concept's code list, for a component without
            a representation of its own.

    Returns:
        Component: Its id, stated position, code list and concept.
    """
    cid = str(item.get("id", ""))
    local = item.get("localRepresentation")
    _, scheme, _, concept_id = _urn(item.get("conceptIdentity"))
    concept = (scheme, concept_id or cid)
    position = item.get("position")
    return Component(
        cid,
        int(position) if position is not None else None,
        _json_enumeration(local) if local else core.get(concept),
        concept,
    )


def _json_dimensions(listed: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """
    This function returns the dimensions of a data structure in key order.

    SDMX-JSON 1.0 lists the measure dimension apart from the others, so only
    its position tells where in the key it goes.

    Args:
        listed (Mapping[str, Any]): The ``dimensionList`` object.

    Returns:
        list[Mapping[str, Any]]: The dimension objects, without the time
        dimension.
    """
    dims = list(listed.get("dimensions") or [])
    places = [d.get("position", i) for i, d in enumerate(dims)]
    for measure in listed.get("measureDimensions") or []:
        own = measure.get("position")
        later = (
            i for i, place in enumerate(places) if own is not None and place >= own
        )
        at = next(later, len(dims))
        dims.insert(at, measure)
        places.insert(at, own)
    return dims


def availability_json(constraint: Mapping[str, Any]) -> Availability:
    """
    This function reads an "actual" content constraint in SDMX-JSON.

    Args:
        constraint (Mapping[str, Any]): A content constraint of type actual.

    Returns:
        Availability: Its update time, counts, period range and codes.
    """
    attached = (constraint.get("constraintAttachment") or {}).get("dataflows") or [""]
    agency, flow_id, _, _ = _urn(attached[0])
    counts = {
        str(note.get("id", "")): _count(note.get("title"))
        for note in constraint.get("annotations", [])
    }
    regions = []
    for region in constraint.get("cubeRegions", []):
        codes: dict[str, tuple[str, ...]] = {}
        span = None
        for kv in region.get("keyValues", []):
            values = tuple(
                str(v.get("value", "") if isinstance(v, dict) else v).strip()
                for v in kv.get("values", [])
            )
            listed = _flag(kv.get("include"))
            codes[str(kv.get("id", ""))] = values if listed else ()
            if isinstance(r := kv.get("timeRange"), dict) and listed:
                span = (
                    (r.get("startPeriod") or {}).get("period"),
                    (r.get("endPeriod") or {}).get("period"),
                )
        # SDMX-JSON 1.0 calls the flag isIncluded, 2.0 include.
        included = _flag(region.get("isIncluded", region.get("include")))
        regions.append(_Region(included, codes, span))
    start, end, held = _coverage(regions)
    return Availability(
        flow=f"{agency},{flow_id}" if flow_id else "",
        updated=_utc(constraint.get("validFrom")),
        observations=counts.get("obs_count"),
        series=counts.get("series_count"),
        start=start,
        end=end,
        codes=held,
    )


def actual_constraint_json(data: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """
    This function picks the "actual" content constraint of an SDMX-JSON message.

    Args:
        data (Mapping[str, Any]): A structure message's ``data`` object.

    Returns:
        Mapping[str, Any] | None: The first constraint of type (or role)
        actual, or ``None`` if there is none.
    """
    for key in ("contentConstraints", "dataConstraints"):
        for c in data.get(key, []):
            if str(c.get("type", c.get("role", ""))).lower() == "actual":
                found: Mapping[str, Any] = c
                return found
    return None


def parse_structure_json(
    text: str,
    flow: FlowRef,
    *,
    source: str = "the service",
    error: type[Exception] = SDMXError,
) -> Structure:
    """
    This function reads a dataflow's SDMX-JSON structure message (with its references).

    Args:
        text (str): The structure message.
        flow (FlowRef): The dataflow asked for (its agency may be unknown).
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        Structure: The dataflow (with its agency), dimensions in key order,
        attributes, concept names, code lists and availability.

    Raises:
        error: If the message has no such dataflow or no data structure.
        ValueError: If a bare id matches dataflows of several agencies.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    data = parse_json(text, source=source, error=error)
    dataflow = _pick_flow(data.get("dataflows", []), flow, source=source, error=error)
    _, dsd_id, dsd_version, _ = _urn(dataflow.get("structure"))
    dsd = _pick_structure(
        data.get("dataStructures", []),
        dsd_id,
        dsd_version,
        what=f"{_capital(source)} sent no data structure for {flow.text()}.",
        error=error,
    )
    parts = dsd.get("dataStructureComponents", {})
    dims = _json_dimensions(parts.get("dimensionList") or {})
    attrs = (parts.get("attributeList") or {}).get("attributes", [])
    core = {
        (str(scheme.get("id", "")), str(c.get("id", ""))): codelist
        for scheme in data.get("conceptSchemes", [])
        for c in scheme.get("concepts", [])
        if (codelist := _json_enumeration(c.get("coreRepresentation")))
    }
    actual = actual_constraint_json(data)
    return Structure(
        flow=FlowRef(
            str(dataflow.get("agencyID", flow.agency or "")), flow.id, flow.version
        ),
        name=_json_name(dataflow),
        dimensions=tuple(_json_component(d, core) for d in dims),
        attributes=tuple(_json_component(a, core) for a in attrs),
        concepts=_json_concepts(data),
        codelists=_json_codelists(data),
        availability=availability_json(actual) if actual is not None else None,
    )


def _json_concepts(data: Mapping[str, Any]) -> dict[tuple[str, str], str]:
    """
    This function reads the concept names of an SDMX-JSON message.

    Args:
        data (Mapping[str, Any]): The message's ``data`` object.

    Returns:
        dict[tuple[str, str], str]: (scheme id, concept id) to its name.
    """
    return {
        (str(scheme.get("id", "")), str(c.get("id", ""))): _json_name(c)
        for scheme in data.get("conceptSchemes", [])
        for c in scheme.get("concepts", [])
    }


def _json_codelists(
    data: Mapping[str, Any],
) -> dict[tuple[str, str, str], dict[str, str]]:
    """
    This function reads the code lists of an SDMX-JSON message.

    Args:
        data (Mapping[str, Any]): The message's ``data`` object.

    Returns:
        dict[tuple[str, str, str], dict[str, str]]: (agency, id, version) to
        each code's name.
    """
    return {
        (
            str(cl.get("agencyID", "")),
            str(cl.get("id", "")),
            str(cl.get("version", "")),
        ): {str(c.get("id", "")): _json_name(c) for c in cl.get("codes", [])}
        for cl in data.get("codelists", [])
    }


def _capital(text: str) -> str:
    """
    This function capitalises a source name's first letter to start a sentence.

    Args:
        text (str): Such as ``"the OECD"``.

    Returns:
        str: ``"The OECD"``.
    """
    return text[:1].upper() + text[1:]


# --------------------------------------------------------------------------- #
# SDMX-CSV
# --------------------------------------------------------------------------- #
def read_csv(text: str) -> pd.DataFrame:
    """
    This function reads an SDMX-CSV answer as text, header row included as the first row.

    Only empty cells count as missing: ``NA`` is a code (Namibia). Keeping
    the header as a row lets repeated label names survive.

    Args:
        text (str): The CSV body; empty for a query without observations.

    Returns:
        pd.DataFrame: Every column as text (missing cells as NaN).
    """
    if not text.strip():
        return pd.DataFrame()
    return pd.read_csv(
        io.StringIO(text), dtype=str, keep_default_na=False, na_values=[""],
        header=None,
    )  # fmt: skip


def csv_columns(
    header: Sequence[str],
    *,
    paired: bool = False,
    source: str = "the service",
    error: type[Exception] = SDMXError,
) -> tuple[list[str], list[str], bool]:
    """
    This function names the columns of an SDMX-CSV answer.

    SDMX-CSV 2.0 starts with ``STRUCTURE``, ``STRUCTURE_ID``, (with labels)
    ``STRUCTURE_NAME`` and ``ACTION``; SDMX-CSV 1.0 with ``DATAFLOW``. A
    column of the service's own with a blank in its name (``LAST UPDATE``) may
    follow. Then come the components: the dimensions, ``TIME_PERIOD``,
    ``OBS_VALUE`` and the attributes.

    With labels, a coded component is followed by a column of its labels
    headed by the concept's name; free-text components (and, at some
    services, the period and value) are not. A cell is a label column when it
    follows a component and either is not an upper-case identifier
    (``Reference area``) or repeats the component's id.

    The labels of SDMX-CSV come with a ``STRUCTURE_NAME``. An answer without
    one has label columns only if a dimension is followed by such a cell; and
    when its first dimension is in lower case, as at Eurostat, lower-case
    cells are components too. ``FREQ,Geo`` can still be read both ways, and
    counts as a dimension with its label here; :func:`typed_frame` decides by
    the rows.

    A service that labels every component, the period and value included,
    can pass ``paired=True``: then every second column is a label column,
    whatever its header says (a concept named ``GDP`` stays a label).

    Args:
        header (Sequence[str]): The header row.
        paired (bool): With labels, every component is followed by its
            label column.
        source (str): The service, for the error message.
        error (type[Exception]): The exception class to raise.

    Returns:
        tuple[list[str], list[str], bool]: The new column names (lower-case
        ids, with an underscore after ``date`` and ``key``;
        ``<id>_label`` for label columns; ``""`` for the leading columns), the
        dimension columns in key order, and whether labels are present.

    Raises:
        error: If the header is not SDMX-CSV.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    cells = [str(c).strip() for c in header]
    if not cells or cells[0] not in {_LEAD[0], _LEAD_V1} or "TIME_PERIOD" not in cells:
        msg = (
            f"Unexpected answer from {source} (not SDMX-CSV): {','.join(cells)[:200]!r}"
        )
        raise error(msg)
    lead = _lead_count(cells)
    if _LEAD[2] in cells[:lead]:
        if paired:
            return _paired_columns(cells, lead)
        return _name_columns(cells, lead, _COMPONENT)
    first = cells[lead]
    ids = _ANY_CASE
    if first.isupper():
        ids = _COMPONENT
    elif first.islower():
        ids = _ONE_CASE
    dimensions = cells[lead : cells.index("TIME_PERIOD")]
    _, _, labels = _name_columns(dimensions, 0, ids)
    return _name_columns(cells, lead, ids if labels else None)


def _name_columns(
    cells: Sequence[str], lead: int, ids: re.Pattern[str] | None
) -> tuple[list[str], list[str], bool]:
    """
    This function names the columns of an SDMX-CSV header.

    Args:
        cells (Sequence[str]): The header cells.
        lead (int): The number of leading columns.
        ids (re.Pattern[str] | None): What tells a component id from a label,
            or ``None`` when no column holds labels.

    Returns:
        tuple[list[str], list[str], bool]: As :func:`csv_columns`.
    """
    names = [""] * lead
    dims: list[str] = []
    in_dims = True
    labels = False
    previous: str | None = None
    for cell in cells[lead:]:
        if previous and ids and (cell == previous or not ids.match(cell)):
            names.append(f"{_column(previous)}{LABEL}")
            labels = True
            previous = None
            continue
        if cell == "TIME_PERIOD":
            in_dims = False
        elif in_dims and cell:
            dims.append(_column(cell))
        names.append(_column(cell))
        previous = cell
    return names, dims, labels


def _are_labels(
    frame: pd.DataFrame, cells: Sequence[str], names: Sequence[str], dims: Sequence[str]
) -> bool:
    """
    This function checks the columns read as labels against the rows.

    Args:
        frame (pd.DataFrame): The answer's rows, columns named.
        cells (Sequence[str]): The header cells.
        names (Sequence[str]): The column names given to them.
        dims (Sequence[str]): The dimension columns.

    Returns:
        bool: ``False`` when every label header could be a component id
        (``FREQ,Geo``) and a code has more than one label, so the column is a
        dimension.
    """
    pairs = [(d, f"{d}{LABEL}") for d in dims if f"{d}{LABEL}" in names]
    heads = [(cells[names.index(d)], cells[names.index(label)]) for d, label in pairs]
    if _LEAD[2] in cells or any(
        head == own or not _ANY_CASE.match(head) for own, head in heads
    ):
        return True
    return not any(
        frame[[d, label]].dropna().drop_duplicates()[d].duplicated().any()
        for d, label in pairs
    )


def _lead_count(cells: Sequence[str]) -> int:
    """
    This function counts the columns of an SDMX-CSV header that come before the components.

    Args:
        cells (Sequence[str]): The header cells.

    Returns:
        int: The number of leading columns.
    """
    lead = 1
    if cells[0] == _LEAD[0]:
        # Each of them once: a second ACTION is a dimension of that name.
        while cells[lead] in _LEAD and cells[lead] not in cells[:lead]:
            lead += 1
    # "FREQ: Frequency" is a component with its label in the same cell.
    while " " in cells[lead] and ":" not in cells[lead]:
        lead += 1
    return lead


def _column(component: str) -> str:
    """
    This function returns the column name of a component in the long frame.

    Args:
        component (str): The component id.

    Returns:
        str: The id in lower case, with an underscore after a name the frame
        gives to a column of its own.
    """
    name = component.lower()
    return f"{name}_" if name in {KEY, DATE} else name


def _paired_columns(
    cells: Sequence[str], lead: int
) -> tuple[list[str], list[str], bool]:
    """
    This function names the columns of an SDMX-CSV header whose components all have labels.

    Args:
        cells (Sequence[str]): The header cells.
        lead (int): The number of leading columns.

    Returns:
        tuple[list[str], list[str], bool]: As :func:`csv_columns`.
    """
    names = [""] * lead
    dims: list[str] = []
    in_dims = True
    for cid in cells[lead::2]:
        if cid == "TIME_PERIOD":
            in_dims = False
        elif in_dims:
            dims.append(_column(cid))
        names += [_column(cid), f"{_column(cid)}{LABEL}"]
    return names[: len(cells)], dims, True


def spread_attributes(frame: pd.DataFrame, dims: Sequence[str]) -> pd.DataFrame:
    """
    This function spreads attribute-only rows over the observations they describe.

    An attribute attached to some of the dimensions comes as a row of its
    own: the dimensions it is attached to, the attribute, and no period or
    value. Each such row fills that attribute (and its label) in the
    observation rows with the same codes in those dimensions; the row itself
    is dropped. When several of them state the same attribute, the last one
    counts.

    A row marked as deleted neither fills nor is filled. It is kept when it
    has no period, because it then deletes every period (see
    :func:`deleted`).

    Args:
        frame (pd.DataFrame): The answer's rows, columns named.
        dims (Sequence[str]): The dimension columns.

    Returns:
        pd.DataFrame: The observation rows and the deletions, attributes
        filled in.
    """
    gone = _is_deleted(frame)
    attribute_row = frame[PERIOD].isna() & ~gone
    extra = frame[attribute_row]
    rows = frame[~attribute_row].copy()
    if extra.empty or rows.empty:
        return rows
    filled = rows.notna()
    filled[gone[~attribute_row]] = True
    fixed = {PERIOD, VALUE, *dims, *(f"{d}{LABEL}" for d in dims)}
    fill = [c for c in frame.columns if c not in fixed]
    pattern = extra[list(dims)].notna().astype(int).astype(str).agg("".join, axis=1)
    for mask, group in extra.groupby(pattern, sort=False):
        on = [d for d, bit in zip(dims, str(mask), strict=True) if bit == "1"]
        cols = [c for c in fill if group[c].notna().any()]
        if not cols:
            continue
        if on:
            # last() skips the blank cells, so each row adds what it states.
            table = group.groupby(on, sort=False, as_index=False)[cols].last()
            found = rows[on].merge(table, on=on, how="left")[cols]
            found.index = rows.index
        else:
            last = group[cols].ffill().iloc[-1]
            found = pd.DataFrame({c: last[c] for c in cols}, index=rows.index)
        for c in cols:
            rows[c] = rows[c].where(filled[c], found[c])
            filled[c] |= found[c].notna()
    return rows


def _numbers(text: pd.Series) -> pd.Series:
    """
    This function reads the observation values, warning about those that are text.

    Args:
        text (pd.Series): The values.

    Returns:
        pd.Series: The numbers, exact to the last digit; missing for
        anything else.
    """
    text = text.reset_index(drop=True)
    numbers = _to_number(text).astype("float64")
    lost = text[numbers.isna() & text.notna()].astype(str).str.strip()
    words = lost[[_NO_VALUE.fullmatch(cell) is None for cell in lost]]
    if len(words):
        _LOGGER.warning(
            "%d of %d observations are text, such as %r; %s holds numbers "
            "only, so it has no value for them.",
            len(words),
            len(text),
            words.iloc[0],
            VALUE,
        )
    return numbers


def with_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function adds ``date`` after ``time_period``, types ``obs_value`` and sorts.

    Useful on its own for a service whose CSV is not SDMX-CSV (the ECB's
    ``csvdata`` has a ``key`` column of its own).

    ``obs_value`` holds numbers only: an observation that is text (a name, a
    security's code) becomes a missing value, and a warning in the log of
    ``wrapkit.sdmx`` says how many there are.

    Besides the labels of :func:`period_start`, trimesters (``2024-T2``),
    days of the year (``2024-D183``), times and ranges (``2024-07-01/P10D``)
    get a date. A time that names a zone is dated in UTC, so
    ``2024-07-01T00:00:00+02:00`` falls on 30 June. A label that is not read
    leaves the date missing, and a warning names it: a file updated by key and
    date keeps only one such observation per series.

    Args:
        frame (pd.DataFrame): Rows with ``key`` and ``time_period`` (and
            usually ``obs_value``), as text.

    Returns:
        pd.DataFrame: A copy with ``date`` (the period start, NaT for an
        unknown label), ``obs_value`` as float, sorted by key then date.
        ``date`` has nanosecond resolution, or microsecond resolution when a
        period lies outside the years 1678 to 2261 that nanoseconds cover.

    Raises:
        ValueError: If two periods of a series start on the same day and one
            of them is a trimester, a day of the year, a time or a range
            (``2024-Q1`` and ``2024-T1``): a table by date would lose one.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by _check_dates
    out = frame.copy()
    labels = _period_labels(out)
    starts = {label: _label_start(label) for label in labels.unique()}
    known = [start for start in starts.values() if start is not None]
    near = all(pd.Timestamp.min < start < pd.Timestamp.max for start in known)
    dates = pd.Series(starts, dtype="datetime64[ns]" if near else "datetime64[us]")
    out.insert(
        list(out.columns).index(PERIOD) + 1, DATE, dates.reindex(labels).to_numpy()
    )
    kept = ~_is_deleted(out)
    _check_dates(out[kept & out[DATE].notna()], [KEY])
    if len(undated := labels[kept & out[DATE].isna()]):
        _LOGGER.warning(
            "%d observation(s) have a period label that is not read as a date "
            "(%s), so their date is missing; a file updated by key and date "
            "keeps only one of them per series.",
            len(undated),
            _some(undated),
        )
    if VALUE in out.columns:
        out[VALUE] = _numbers(out[VALUE]).to_numpy()
    return out.sort_values([KEY, DATE], kind="stable").reset_index(drop=True)


def typed_frame(
    text: str,
    *,
    paired: bool = False,
    source: str = "the service",
    error: type[Exception] = SDMXError,
) -> tuple[pd.DataFrame, list[str]]:
    """
    This function builds the typed long frame from an SDMX-CSV answer (1.0 or 2.0).

    The leading columns are dropped, except ``ACTION`` (as ``action``) when
    it marks deletions; a deletion that covers all periods has no
    ``time_period`` and no ``date`` (see :func:`deleted`). Label columns of
    the period and value, which some services send empty, are dropped.
    Attribute-only rows are spread over the observations they describe (see
    :func:`spread_attributes`).

    Args:
        text (str): The CSV body.
        paired (bool): Every component has a label column (see
            :func:`csv_columns`).
        source (str): The service, for error messages.
        error (type[Exception]): The exception class to raise.

    Returns:
        tuple[pd.DataFrame, list[str]]: The rows (empty, without columns, for
        no observations), sorted by key then date, and the dimension
        columns in key order.

    Raises:
        error: If the text is not SDMX-CSV, such as a web page or an answer
            that ends inside a quoted cell, or if a component called
            ``ACTION`` cannot be told from the deletion mark.
        ValueError: If two periods of a series start on the same day (see
            :func:`with_dates`).
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    try:
        raw = read_csv(text)
    except pd.errors.ParserError as exc:
        msg = f"Unexpected answer from {source} (not SDMX-CSV): {str(exc).strip()} {text[:200]!r}"
        raise error(msg) from exc
    if raw.empty:
        return raw, []
    cells = [str(c).strip() for c in raw.iloc[0].fillna("")]
    names, dims, labels = csv_columns(cells, paired=paired, source=source, error=error)
    frame = raw.iloc[1:].copy()
    frame.columns = pd.Index(names)
    if labels and not _are_labels(frame, cells, names, dims):
        names, dims, _ = _name_columns(cells, _lead_count(cells), None)
        frame.columns = pd.Index(names)
    action = cells.index("ACTION") if "ACTION" in cells else None
    keep = [n for n in names if n and n not in {f"{PERIOD}{LABEL}", f"{VALUE}{LABEL}"}]
    rows = frame.loc[:, keep]
    acts = None if action is None else frame.iloc[:, action]
    marked = acts is not None and acts.isin(_DELETE).any()
    # A dimension of that name, or a component that is not the ACTION column itself:
    # one next to it, or one in other letters (``Action``).
    if _ACTION in dims or (_ACTION in keep and (action is None or not names[action])):
        if marked or rows[_ACTION].isin(_DELETE).any():
            msg = (
                f"{_capital(source)} sent a component called ACTION, whose codes "
                "cannot be told from the marks of deleted observations."
            )
            raise error(msg)
    elif acts is not None and marked:
        rows = rows.assign(**{_ACTION: acts.to_numpy()})
    rows = spread_attributes(rows, dims)
    if rows.empty:
        return pd.DataFrame(), dims
    key = rows[dims].fillna("").astype(str).agg(".".join, axis=1) if dims else ""
    rows.insert(0, KEY, key)
    return with_dates(rows), dims


# --------------------------------------------------------------------------- #
# Reshapes
# --------------------------------------------------------------------------- #
def cell_text(value: object) -> str:
    """
    This function returns a cell as trimmed text, with missing values as ``""``.

    Args:
        value (object): A cell (text, NaN, ``pd.NA`` or ``None``).

    Returns:
        str: The text.
    """
    if (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and math.isnan(value))
    ):
        return ""
    return str(value).strip()


def unit_label(unit: object, mult: object) -> object:
    """
    This function combines a unit code and a ``UNIT_MULT`` power of ten into the tidy ``unit``.

    Args:
        unit (object): The unit code (``USD``, ``IX``) or NaN.
        mult (object): The power of ten (``6``, or ``6.0`` from a column
            pandas read as decimals) or NaN.

    Returns:
        object: ``USD`` for a multiplier of 0 or none, ``USD millions`` for
        6, ``USD x 10^5`` for a power without a word; NA without a unit.
    """
    code, power = cell_text(unit), re.sub(r"\.0+$", "", cell_text(mult))
    if not code:
        return pd.NA
    if power in {"", "0"}:
        return code
    word = MULTIPLIERS.get(power, f"x 10^{power}")
    return f"{code} {word}"


def dimension_columns(frame: pd.DataFrame) -> list[str]:
    """
    This function returns a long frame's dimension code columns.

    They sit between ``key`` and ``time_period``, each possibly followed by
    its label column.

    Args:
        frame (pd.DataFrame): A long frame.

    Returns:
        list[str]: The dimension code columns in key order (empty without
        rows).
    """
    if frame.empty or KEY not in frame.columns or PERIOD not in frame.columns:
        return []
    cols = list(frame.columns)
    middle = cols[cols.index(KEY) + 1 : cols.index(PERIOD)]
    return [c for c in middle if not c.endswith(LABEL)]


def _is_deleted(frame: pd.DataFrame) -> pd.Series:
    """
    This function says which rows an answer marks as deleted.

    Args:
        frame (pd.DataFrame): A long frame.

    Returns:
        pd.Series: One truth value per row.
    """
    if _ACTION not in frame.columns:
        return pd.Series(data=False, index=frame.index)
    return frame[_ACTION].isin(_DELETE)


def deleted(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function returns the rows an answer marks as deleted.

    A blank in such a row covers everything there: without ``time_period``
    it is about every period of the series, and without a code in a dimension
    (a gap between the dots of ``key``) about every code of it. A row that
    fills an attribute deletes that attribute only; the observations stay.

    Args:
        frame (pd.DataFrame): A long frame.

    Returns:
        pd.DataFrame: The rows whose ``action`` is ``Delete`` or ``D``,
        without ``action`` (none when there is no such column).
    """
    gone = frame[_is_deleted(frame).to_numpy()]
    return gone.drop(columns=_ACTION, errors="ignore")


def live(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function drops the rows an answer marks as deleted.

    Args:
        frame (pd.DataFrame): A long frame.

    Returns:
        pd.DataFrame: The frame without rows whose ``action`` is ``Delete``
        or ``D``.
    """
    if _ACTION not in frame.columns:
        return frame
    return frame[~_is_deleted(frame).to_numpy()]


def _period_labels(frame: pd.DataFrame) -> pd.Series:
    """
    This function returns the period labels of a frame as text.

    Args:
        frame (pd.DataFrame): Rows with ``time_period``.

    Returns:
        pd.Series: The labels, ``""`` where there is none.
    """
    return frame[PERIOD].astype(str).mask(frame[PERIOD].isna(), "")


def _check_dates(frame: pd.DataFrame, by: Sequence[str], hint: str = "") -> None:
    """
    This function refuses observations of a series that their dates do not tell apart.

    Different labels that :func:`period_start` reads may share a date, as a
    year and its first month do in a series that mixes frequencies.

    Args:
        frame (pd.DataFrame): Rows of a long frame.
        by (Sequence[str]): The columns that name a series.
        hint (str): What to add to the error message.

    Raises:
        ValueError: If two labels of a series share a date, or have none, and
            :func:`period_start` does not read one of them.
    """
    if PERIOD not in frame.columns:
        return
    labels = _period_labels(frame)
    other = [label for label in labels.unique() if period_start(label) is None]
    if not other:
        return
    rows = frame.assign(**{PERIOD: labels})[[*by, DATE, PERIOD]].drop_duplicates()
    rows = rows[rows.duplicated([*by, DATE], keep=False)]
    groups = [rows[col] for col in (*by, DATE)]
    mixed = rows[PERIOD].isin(other).groupby(groups, dropna=False).transform("any")
    if mixed.any():
        msg = (
            f"Periods {_some(rows.loc[mixed, PERIOD])} of one series have the same "
            f"date or none, so a table by date cannot tell their observations apart.{hint}"
        )
        raise ValueError(msg)


def _some(labels: pd.Series) -> str:
    """
    This function lists period labels for a message, the first five of a long list.

    Args:
        labels (pd.Series): The labels.

    Returns:
        str: The different labels, joined by commas.
    """
    names = [label or "blank" for label in labels.unique()]
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""  # ruff: ignore[magic-value-comparison] - see the docstring
    return ", ".join(names[:5]) + more


def to_tidy(
    frame: pd.DataFrame,
    *,
    unit: str = "unit_measure",
    unit_labels: bool = False,
    dims: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    This function reshapes a long frame to the tidy shape.

    Columns ``date``, the key's dimensions (their codes), ``value`` and
    ``unit`` (the unit column with ``unit_mult`` folded in, see
    :func:`unit_label`). Deleted observations are left out. Rows are sorted
    by the dimensions, then date.

    A dimension called ``unit`` or ``value`` becomes ``unit_`` or ``value_``,
    since the shape has a column of that name. An observation whose period
    label is not read as a date is kept with a missing date.

    Args:
        frame (pd.DataFrame): The typed long frame.
        unit (str): The unit column: ``unit_measure`` in SDMX's standard
            names, ``unit`` at the ECB.
        unit_labels (bool): Use the unit's label column (``Per cent per
            year``) when the frame has one, its code otherwise.
        dims (Sequence[str] | None): The dimension columns;
            :func:`dimension_columns` when ``None``.

    Returns:
        pd.DataFrame: The tidy frame.

    Raises:
        ValueError: If two periods of a series have no date to tell them
            apart.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by _check_dates
    dims = list(dimension_columns(frame) if dims is None else dims)
    columns = {d: f"{d}_" if d in TIDY_VALUE_COLUMNS else d for d in dims}
    frame = live(frame)
    if frame.empty:
        return empty_tidy(list(columns.values()))
    _check_dates(frame, dims, _LONG_HINT)
    mult = (
        frame["unit_mult"]
        if "unit_mult" in frame.columns
        else pd.Series(pd.NA, index=frame.index)
    )
    if unit_labels and f"{unit}{LABEL}" in frame.columns:
        unit = f"{unit}{LABEL}"
    units = (
        list(starmap(unit_label, zip(frame[unit], mult, strict=True)))
        if unit in frame.columns
        else [pd.NA] * len(frame)
    )
    long = pd.DataFrame(
        {
            DATE: frame[DATE].to_numpy(),
            **{columns[d]: frame[d].to_numpy() for d in dims},
            "value": frame[VALUE].to_numpy(),
            "unit": units,
        }
    )
    return tidy_frame(long, list(columns.values()))


def to_wide(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function pivots a long frame to one column per series key.

    Args:
        frame (pd.DataFrame): The typed long frame.

    Returns:
        pd.DataFrame: ``date`` and one float column per key, sorted by date.
        Deleted observations are left out. One whose period label is not read
        as a date is in a row without a date.

    Raises:
        ValueError: If two periods of a series have no date to tell them
            apart.
    """  # ruff: ignore[extraneous-docstring-exception] - raised by _check_dates
    frame = live(frame)
    if frame.empty:
        return pd.DataFrame({DATE: pd.Series(dtype="datetime64[ns]")})
    _check_dates(frame, [KEY], _LONG_HINT)
    wide = frame.pivot_table(
        index=DATE, columns=KEY, values=VALUE, aggfunc="last", dropna=False
    )
    wide.columns.name = None
    return wide.reset_index()
