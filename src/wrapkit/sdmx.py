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
component ids in lower case.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For period start dates and date bounds
import io  # For reading CSV text with pandas
import json  # For parsing SDMX-JSON messages
import math  # For spotting NaN cells
import re  # For the period, reference and key patterns
import xml.etree.ElementTree as ET  # For parsing SDMX-ML  # ruff: ignore[suspicious-xml-etree-import] - safe for this input; see parse_xml
from collections.abc import Iterable  # For telling code lists from single codes
from itertools import starmap  # For the unit labels, row by row
from typing import TYPE_CHECKING, Any, NamedTuple  # For type hints and result tuples

import pandas as pd  # For the CSV frames and timestamps

from wrapkit.frames import empty_tidy, tidy_frame  # For the tidy shape

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence  # For type hints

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

_PERIOD_HINT = "use 2024, 2024-S1, 2024-Q2, 2024-06, 2024-W23 or 2024-06-03."

# A dataflow reference: ``ID``, ``AGENCY,ID`` or ``AGENCY,ID,VERSION``.
_ID = r"[A-Za-z0-9_@$\-]+(?:\.[A-Za-z0-9_@$\-]+)*"
_FLOW = re.compile(rf"^(?:({_ID}),)?({_ID})(?:,([0-9][0-9.]*|latest)?)?$")

# A series key: codes, ``+`` alternatives and dots between dimensions.
_KEY_TEXT = re.compile(r"^[A-Za-z0-9_@$\-+.]*$")

# An SDMX component id, as an SDMX-CSV header writes it.
_COMPONENT = re.compile(r"^[A-Z][A-Z0-9_]*$")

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
    weeks.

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
        pd.Timestamp: The first day of the next period.
    """
    start = parse_period(label)
    text = label.strip().upper()
    length = next(step for pattern, step in _LENGTHS if pattern.match(text))
    return start + length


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
            str: ``AGENCY,ID`` or ``ID``, with ``,VERSION`` when pinned.
        """
        head = f"{self.agency},{self.id}" if self.agency else self.id
        return f"{head},{self.version}" if self.version else head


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
            one code.

    Returns:
        str: The key part (empty for a wildcard).
    """
    if value is None:
        return ""
    if isinstance(value, str) or not isinstance(value, Iterable):
        return str(value).strip()
    return "+".join(str(v).strip() for v in value if str(v).strip())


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
        ValueError: If a name is not one of the dimensions.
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
        position (int | None): Its place in the key (dimensions only).
        codelist (tuple[str, str, str] | None): Its code list as (agency,
            id, version), or ``None`` for free text.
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
            data.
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
        dimensions (tuple[Component, ...]): The dimensions, in key order.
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
            "structure": ref.get("id", "") if (ref := flow.find("str:Structure/Ref", _NS)) is not None else "",
        }
        for flow in parse_xml(text, source=source, error=error).iter(f"{{{_NS['str']}}}Dataflow")
    ]  # fmt: skip
    frame = pd.DataFrame(
        rows, columns=["agency", "flow", "version", "name", "structure"]
    )
    return frame.sort_values(["agency", "flow"]).reset_index(drop=True)


def _xml_component(element: ET.Element) -> Component:
    """
    This function reads a dimension or attribute definition.

    Args:
        element (ET.Element): A ``str:Dimension`` or ``str:Attribute``.

    Returns:
        Component: Its id, key position, code list and concept.
    """
    ref = element.find("str:LocalRepresentation/str:Enumeration/Ref", _NS)
    concept = element.find("str:ConceptIdentity/Ref", _NS)
    position = element.get("position")
    cid = element.get("id", "")
    return Component(
        cid,
        int(position) if position else None,
        (ref.get("agencyID", ""), ref.get("id", ""), ref.get("version", ""))
        if ref is not None
        else None,
        (concept.get("maintainableParentID", ""), concept.get("id", cid))
        if concept is not None
        else ("", cid),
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
    codes: dict[str, tuple[str, ...]] = {}
    start = end = None
    for kv in constraint.findall("str:CubeRegion/com:KeyValue", _NS):
        values = tuple((v.text or "").strip() for v in kv.findall("com:Value", _NS))
        if values:
            codes[kv.get("id", "")] = values
        if (span := kv.find("com:TimeRange", _NS)) is not None:
            start = _utc(span.findtext("com:StartPeriod", None, _NS))
            end = _utc(span.findtext("com:EndPeriod", None, _NS))
    return Availability(
        flow=flow,
        updated=_utc(constraint.get("validFrom")),
        observations=counts.get("obs_count"),
        series=counts.get("series_count"),
        start=_naive(start),
        end=_naive(end),
        codes=codes,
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
    root = parse_xml(text, source=source, error=error)
    flows = [
        d
        for d in root.iter(f"{{{_NS['str']}}}Dataflow")
        if d.get("id") == flow.id and (flow.agency is None or d.get("agencyID") == flow.agency)
    ]  # fmt: skip
    if not flows:
        msg = f"{_capital(source)} sent no dataflow {flow.text()}."
        raise error(msg)
    if len(agencies := sorted({d.get("agencyID", "") for d in flows})) > 1:
        msg = (
            f"{flow.id} exists for several agencies ({', '.join(agencies)}); "
            f"use AGENCY,{flow.id}."
        )
        raise ValueError(msg)
    dataflow = flows[0]
    dsd_ref = dataflow.find("str:Structure/Ref", _NS)
    dsds = root.findall(".//str:DataStructures/str:DataStructure", _NS)
    wanted = [
        d
        for d in dsds
        if dsd_ref is None or (d.get("id"), d.get("version")) == (dsd_ref.get("id"), dsd_ref.get("version"))
    ]  # fmt: skip
    candidates = wanted or dsds
    if not candidates:
        msg = f"{_capital(source)} sent no data structure for {flow.text()}."
        raise error(msg)
    dsd = candidates[0]
    dims = dsd.findall(".//str:DimensionList/str:Dimension", _NS)
    attrs = dsd.findall(".//str:AttributeList/str:Attribute", _NS)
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
        dimensions=tuple(
            sorted(map(_xml_component, dims), key=lambda d: d.position or 0)
        ),
        attributes=tuple(map(_xml_component, attrs)),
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
        error: If the text is not an SDMX-JSON message.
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
    return data if isinstance(data, dict) else {}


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


def _json_component(item: Mapping[str, Any]) -> Component:
    """
    This function reads a dimension or attribute definition.

    Args:
        item (Mapping[str, Any]): A dimension or attribute object.

    Returns:
        Component: Its id, key position, code list and concept.
    """
    cid = str(item.get("id", ""))
    representation = item.get("localRepresentation") or {}
    agency, list_id, version, _ = _urn(representation.get("enumeration"))
    _, scheme, _, concept = _urn(item.get("conceptIdentity"))
    position = item.get("position")
    return Component(
        cid,
        int(position) if position is not None else None,
        (agency, list_id, version) if list_id else None,
        (scheme, concept or cid),
    )


def availability_json(constraint: Mapping[str, Any]) -> Availability:
    """
    This function reads an "actual" content constraint in SDMX-JSON.

    Args:
        constraint (Mapping[str, Any]): A content constraint of type actual.

    Returns:
        Availability: Its counts, period range and codes with data (the
        first cube region's).
    """
    attached = (constraint.get("constraintAttachment") or {}).get("dataflows") or [""]
    agency, flow_id, _, _ = _urn(attached[0])
    counts = {
        str(note.get("id", "")): _count(note.get("title"))
        for note in constraint.get("annotations", [])
    }
    codes: dict[str, tuple[str, ...]] = {}
    start = end = None
    for region in constraint.get("cubeRegions", [])[:1]:
        for kv in region.get("keyValues", []):
            values = tuple(
                str(v.get("value", "") if isinstance(v, dict) else v).strip()
                for v in kv.get("values", [])
            )
            if values:
                codes[str(kv.get("id", ""))] = values
            if isinstance(span := kv.get("timeRange"), dict):
                start = _utc((span.get("startPeriod") or {}).get("period"))
                end = _utc((span.get("endPeriod") or {}).get("period"))
    return Availability(
        flow=f"{agency},{flow_id}" if flow_id else "",
        updated=_utc(constraint.get("validFrom")),
        observations=counts.get("obs_count"),
        series=counts.get("series_count"),
        start=_naive(start),
        end=_naive(end),
        codes=codes,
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
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    data = parse_json(text, source=source, error=error)
    flows = [
        d
        for d in data.get("dataflows", [])
        if d.get("id") == flow.id
        and (flow.agency is None or d.get("agencyID", flow.agency) == flow.agency)
    ]
    if not flows:
        msg = f"{_capital(source)} sent no dataflow {flow.text()}."
        raise error(msg)
    dataflow = flows[0]
    _, dsd_id, dsd_version, _ = _urn(dataflow.get("structure"))
    dsds = data.get("dataStructures", [])
    wanted = [
        d for d in dsds if (d.get("id"), d.get("version")) == (dsd_id, dsd_version)
    ]
    candidates = wanted or dsds
    if not candidates:
        msg = f"{_capital(source)} sent no data structure for {flow.text()}."
        raise error(msg)
    parts = candidates[0].get("dataStructureComponents", {})
    dims = (parts.get("dimensionList") or {}).get("dimensions", [])
    attrs = (parts.get("attributeList") or {}).get("attributes", [])
    actual = actual_constraint_json(data)
    return Structure(
        flow=FlowRef(
            str(dataflow.get("agencyID", flow.agency or "")), flow.id, flow.version
        ),
        name=_json_name(dataflow),
        dimensions=tuple(
            sorted(map(_json_component, dims), key=lambda d: d.position or 0)
        ),
        attributes=tuple(map(_json_component, attrs)),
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
    ``STRUCTURE_NAME`` and ``ACTION``; SDMX-CSV 1.0 with ``DATAFLOW``. Then
    come the components: the dimensions, ``TIME_PERIOD``, ``OBS_VALUE`` and
    the attributes. With labels, a coded component is followed by a column
    of its labels headed by the concept's name; free-text components (and,
    at some services, the period and value) are not. A cell is a label
    column when it follows a component and either is not an upper-case
    identifier (``Reference area``) or repeats the component's id.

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
        ids, ``<id>_label`` for label columns, ``""`` for the leading
        columns), the dimension ids in key order, and whether labels are
        present.

    Raises:
        error: If the header is not SDMX-CSV.
    """  # ruff: ignore[extraneous-docstring-exception] - raises the caller's class, `error`
    cells = [str(c).strip() for c in header]
    if not cells or cells[0] not in {_LEAD[0], _LEAD_V1} or "TIME_PERIOD" not in cells:
        msg = (
            f"Unexpected answer from {source} (not SDMX-CSV): {','.join(cells)[:200]!r}"
        )
        raise error(msg)
    lead = 1
    if cells[0] == _LEAD[0]:
        while lead < len(cells) and cells[lead] in _LEAD[1:]:
            lead += 1
    names = [""] * lead
    dims: list[str] = []
    in_dims = True
    if paired and _LEAD[2] in cells[:lead]:
        return _paired_columns(cells, lead)
    labels = False
    previous: str | None = None
    for cell in cells[lead:]:
        if previous is not None and (cell == previous or not _COMPONENT.match(cell)):
            names.append(f"{previous.lower()}{LABEL}")
            labels = True
            previous = None
            continue
        if cell == "TIME_PERIOD":
            in_dims = False
        elif in_dims:
            dims.append(cell.lower())
        names.append(cell.lower())
        previous = cell
    return names, dims, labels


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
            dims.append(cid.lower())
        names += [cid.lower(), f"{cid.lower()}{LABEL}"]
    return names[: len(cells)], dims, True


def spread_attributes(frame: pd.DataFrame, dims: Sequence[str]) -> pd.DataFrame:
    """
    This function spreads attribute-only rows over the observations they describe.

    An attribute attached to some of the dimensions comes as a row of its
    own: the dimensions it is attached to, the attribute, and no period or
    value. Each such row fills that attribute (and its label) in the
    observation rows with the same codes in those dimensions; the row itself
    is dropped.

    Args:
        frame (pd.DataFrame): The answer's rows, columns named.
        dims (Sequence[str]): The dimension columns.

    Returns:
        pd.DataFrame: The observation rows only, attributes filled in.
    """
    has_period = frame[PERIOD].notna()
    extra = frame[~has_period]
    rows = frame[has_period].copy()
    if extra.empty or rows.empty:
        return rows
    fixed = {PERIOD, VALUE, *dims, *(f"{d}{LABEL}" for d in dims)}
    fill = [c for c in frame.columns if c not in fixed]
    pattern = extra[list(dims)].notna().astype(int).astype(str).agg("".join, axis=1)
    for mask, group in extra.groupby(pattern, sort=False):
        on = [d for d, bit in zip(dims, str(mask), strict=True) if bit == "1"]
        cols = [c for c in fill if group[c].notna().any()]
        if not cols:
            continue
        if on:
            table = group[[*on, *cols]].drop_duplicates(on, keep="last")
            found = rows[on].merge(table, on=on, how="left")[cols]
            found.index = rows.index
        else:
            last = group[cols].ffill().iloc[-1]
            found = pd.DataFrame({c: last[c] for c in cols}, index=rows.index)
        for c in cols:
            rows[c] = rows[c].fillna(found[c])
    return rows


def with_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function adds ``date`` after ``time_period``, types ``obs_value`` and sorts.

    Useful on its own for a service whose CSV is not SDMX-CSV (the ECB's
    ``csvdata`` has a ``key`` column of its own).

    Args:
        frame (pd.DataFrame): Rows with ``key`` and ``time_period`` (and
            usually ``obs_value``), as text.

    Returns:
        pd.DataFrame: A copy with ``date`` (the period start, NaT for an
        unknown label), ``obs_value`` as float, sorted by key then date.
    """
    out = frame.copy()
    labels = out[PERIOD].astype(str)
    starts = {label: period_start(label) for label in labels.unique()}
    dates = pd.to_datetime(labels.map(starts)).astype("datetime64[ns]")
    out.insert(list(out.columns).index(PERIOD) + 1, DATE, dates)
    if VALUE in out.columns:
        out[VALUE] = pd.to_numeric(out[VALUE], errors="coerce").astype("float64")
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
    it marks deletions. Label columns of the period and value, which some
    services send empty, are dropped. Attribute-only rows are spread over
    the observations they describe (see :func:`spread_attributes`).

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
    """
    raw = read_csv(text)
    if raw.empty:
        return raw, []
    header = raw.iloc[0].fillna("").tolist()
    names, dims, _ = csv_columns(header, paired=paired, source=source, error=error)
    frame = raw.iloc[1:].copy()
    frame.columns = pd.Index(names)
    cells = [str(c).strip() for c in header]
    action = cells.index("ACTION") if "ACTION" in cells else None
    keep = [n for n in names if n and n not in {f"{PERIOD}{LABEL}", f"{VALUE}{LABEL}"}]
    rows = frame.loc[:, keep]
    if action is not None:
        acts = frame.iloc[:, action]
        if acts.isin(_DELETE).any():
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
        mult (object): The power of ten (``6``) or NaN.

    Returns:
        object: ``USD`` for a multiplier of 0 or none, ``USD millions`` for
        6, ``USD x 10^5`` for a power without a word; NA without a unit.
    """
    code, power = cell_text(unit), cell_text(mult)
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


def deleted(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function returns the observations an answer marks as deleted.

    Args:
        frame (pd.DataFrame): A long frame.

    Returns:
        pd.DataFrame: The rows whose ``action`` is ``Delete`` or ``D``,
        without ``action`` (none when there is no such column).
    """
    if _ACTION not in frame.columns:
        return frame.iloc[0:0]
    gone = frame[frame[_ACTION].isin(_DELETE).to_numpy()]
    return gone.drop(columns=_ACTION)


def live(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function drops the observations an answer marks as deleted.

    Args:
        frame (pd.DataFrame): A long frame.

    Returns:
        pd.DataFrame: The frame without rows whose ``action`` is ``Delete``
        or ``D``.
    """
    if _ACTION not in frame.columns:
        return frame
    return frame[~frame[_ACTION].isin(_DELETE).to_numpy()]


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
    """
    dims = list(dimension_columns(frame) if dims is None else dims)
    frame = live(frame)
    if frame.empty:
        return empty_tidy(dims)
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
            **{d: frame[d].to_numpy() for d in dims},
            "value": frame[VALUE].to_numpy(),
            "unit": units,
        }
    )
    return tidy_frame(long, dims)


def to_wide(frame: pd.DataFrame) -> pd.DataFrame:
    """
    This function pivots a long frame to one column per series key.

    Args:
        frame (pd.DataFrame): The typed long frame.

    Returns:
        pd.DataFrame: ``date`` and one float column per key, sorted by date.
        Deleted observations are left out.
    """
    frame = live(frame)
    if frame.empty:
        return pd.DataFrame({DATE: pd.Series(dtype="datetime64[ns]")})
    wide = frame.pivot_table(
        index=DATE, columns=KEY, values=VALUE, aggfunc="last", dropna=False
    )
    wide.columns.name = None
    return wide.reset_index()
