"""This module tests :mod:`wrapkit.sdmx` on small synthetic SDMX messages."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the dates given as period bounds
import json  # For assembling SDMX-JSON structure messages
import logging  # For the levels of the captured warnings
import math  # For decimals of full precision
from itertools import starmap  # For the dimensions of a synthetic structure
from typing import TYPE_CHECKING, Any  # For type hints

import pandas as pd  # For timestamps, NA values and the frames
import pytest  # For parametrized tests and expected exceptions

from wrapkit import (
    sdmx,
    statsuite,
)  # For the module under test, and statsuite's URLs built on its keys
from wrapkit.incremental import update_frame  # For a stored long file

if TYPE_CHECKING:
    from collections.abc import Callable  # For the type hints of the reshapes
    from pathlib import Path  # For the type hint of the temporary folder


class _ServiceError(RuntimeError):
    """This class stands in for a wrapper's own error class."""


# --------------------------------------------------------------------------- #
# Messages
# --------------------------------------------------------------------------- #
_HEAD = (
    '<mes:Structure xmlns:mes="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"'
    ' xmlns:str="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/structure"'
    ' xmlns:com="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common">'
    "<mes:Structures>"
)
_TAIL = "</mes:Structures></mes:Structure>"

_FLOW_XML = (
    '<str:Dataflow id="DF_X" agencyID="AG" version="1.0">'
    '<com:Name xml:lang="fr">Flux X</com:Name>'
    '<com:Name xml:lang="en">Flow X</com:Name>'
    '<str:Structure><Ref id="DSD_X" version="1.0" agencyID="AG"/></str:Structure>'
    "</str:Dataflow>"
)

_DSD_XML = (
    "<str:DataStructures>"
    '<str:DataStructure id="DSD_OTHER" version="1.0" agencyID="AG"/>'
    '<str:DataStructure id="DSD_X" version="1.0" agencyID="AG">'
    "<str:DataStructureComponents>"
    '<str:DimensionList id="DimensionDescriptor">'
    '<str:Dimension id="FREQ" position="1"/>'
    '<str:Dimension id="REF_AREA" position="2">'
    '<str:ConceptIdentity><Ref id="REF_AREA" maintainableParentID="CS"/></str:ConceptIdentity>'
    "<str:LocalRepresentation><str:Enumeration>"
    '<Ref id="CL_AREA" agencyID="AG" version="1.0"/>'
    "</str:Enumeration></str:LocalRepresentation>"
    "</str:Dimension>"
    '<str:TimeDimension id="TIME_PERIOD" position="3"/>'
    "</str:DimensionList>"
    '<str:AttributeList id="AttributeDescriptor">'
    '<str:Attribute id="OBS_STATUS"><str:AttributeRelationship>'
    '<str:Dimension><Ref id="FREQ"/></str:Dimension>'
    "</str:AttributeRelationship></str:Attribute>"
    '<str:Attribute id="UNIT_MULT">'
    '<str:ConceptIdentity><Ref id="UNIT_MULT" maintainableParentID="OTHER"/></str:ConceptIdentity>'
    "</str:Attribute>"
    "</str:AttributeList>"
    "</str:DataStructureComponents>"
    "</str:DataStructure>"
    "</str:DataStructures>"
)

_LISTS_XML = (
    "<str:Codelists>"
    '<str:Codelist id="CL_AREA" agencyID="AG" version="1.0">'
    '<str:Code id="US"><com:Name xml:lang="en">United States</com:Name></str:Code>'
    '<str:Code id="NA"><com:Name xml:lang="fr">Namibie</com:Name></str:Code>'
    "</str:Codelist>"
    '<str:Codelist id="CL_AREA" agencyID="AG" version="1.1">'
    '<str:Code id="DE"><com:Name xml:lang="en">Germany</com:Name></str:Code>'
    "</str:Codelist>"
    "</str:Codelists>"
    "<str:Concepts>"
    '<str:ConceptScheme id="CS" agencyID="AG" version="1.0">'
    '<str:Concept id="REF_AREA"><com:Name xml:lang="en">Reference area</com:Name></str:Concept>'
    '<str:Concept id="FREQ"><com:Name xml:lang="en">Frequency</com:Name></str:Concept>'
    "</str:ConceptScheme>"
    "</str:Concepts>"
)


def _constraint_xml(valid_from: str = "2026-11-09T11:29:45") -> str:
    """
    This function returns an "actual" and an "allowed" content constraint.

    Args:
        valid_from (str): The actual constraint's ``validFrom``.

    Returns:
        str: The ``str:Constraints`` element.
    """
    return (
        "<str:Constraints>"
        '<str:ContentConstraint id="CR" type="Allowed"/>'
        f'<str:ContentConstraint id="CR_A" type="Actual" validFrom="{valid_from}">'
        "<com:Annotations>"
        '<com:Annotation id="obs_count"><com:AnnotationTitle>42</com:AnnotationTitle></com:Annotation>'
        '<com:Annotation id="series_count"><com:AnnotationTitle>n/a</com:AnnotationTitle></com:Annotation>'
        "</com:Annotations>"
        "<str:ConstraintAttachment><str:Dataflow>"
        '<Ref id="DF_X" agencyID="AG" version="1.0"/>'
        "</str:Dataflow></str:ConstraintAttachment>"
        '<str:CubeRegion include="true">'
        '<com:KeyValue id="REF_AREA"><com:Value>US</com:Value><com:Value>NA</com:Value></com:KeyValue>'
        '<com:KeyValue id="TIME_PERIOD"><com:TimeRange>'
        "<com:StartPeriod>2000-01-01T00:00:00</com:StartPeriod>"
        "<com:EndPeriod>2026-09-30T23:59:59+02:00</com:EndPeriod>"
        "</com:TimeRange></com:KeyValue>"
        "</str:CubeRegion>"
        "</str:ContentConstraint>"
        "</str:Constraints>"
    )


def _structure_xml(*flows: str, dsd: str = _DSD_XML, constraint: str = "") -> str:
    """
    This function assembles an SDMX-ML structure message.

    Args:
        *flows (str): The dataflow elements.
        dsd (str): The data structures.
        constraint (str): The constraints.

    Returns:
        str: The message.
    """
    return (
        f"{_HEAD}<str:Dataflows>{''.join(flows)}</str:Dataflows>"
        f"{_LISTS_XML}{dsd}{constraint}{_TAIL}"
    )


_URN = "urn:sdmx:org.sdmx.infomodel"


def _structure_json(**over: Any) -> str:
    """
    This function assembles an SDMX-JSON structure message.

    Args:
        **over (Any): Parts of ``data`` to replace.

    Returns:
        str: The message.
    """
    data: dict[str, Any] = {
        "dataflows": [
            {
                "id": "DF_X",
                "agencyID": "AG",
                "version": "1.0",
                "names": {"en": "Flow X"},
                "structure": f"{_URN}.datastructure.DataStructure=AG:DSD_X(1.0)",
            }
        ],
        "dataStructures": [
            {"id": "DSD_OTHER", "version": "1.0"},
            {
                "id": "DSD_X",
                "version": "1.0",
                "dataStructureComponents": {
                    "dimensionList": {
                        "dimensions": [
                            {"id": "FREQ", "position": 0},
                            {
                                "id": "REF_AREA",
                                "position": 1,
                                "conceptIdentity": f"{_URN}.conceptscheme.Concept=AG:CS(1.0).REF_AREA",
                                "localRepresentation": {
                                    "enumeration": f"{_URN}.codelist.Codelist=AG:CL_AREA(1.0)"
                                },
                            },
                        ]
                    },
                    "attributeList": {"attributes": [{"id": "UNIT_MULT"}]},
                },
            },
        ],
        "conceptSchemes": [
            {
                "id": "CS",
                "concepts": [
                    {"id": "REF_AREA", "name": "Reference area"},
                    {"id": "FREQ"},
                ],
            }
        ],
        "codelists": [
            {
                "agencyID": "AG",
                "id": "CL_AREA",
                "version": "1.0",
                "codes": [{"id": "US", "names": {"en": "United States"}}],
            }
        ],
        "dataConstraints": [
            {"role": "Allowed"},
            {
                "role": "Actual",
                "validFrom": "2026-11-09T11:29:45Z",
                "annotations": [{"id": "series_count", "title": "7"}],
                "constraintAttachment": {
                    "dataflows": [f"{_URN}.datastructure.Dataflow=AG:DF_X(1.0)"]
                },
                "cubeRegions": [
                    {
                        "keyValues": [
                            {"id": "REF_AREA", "values": ["US", {"value": "NA"}]},
                            {"id": "EMPTY", "values": []},
                            {
                                "id": "TIME_PERIOD",
                                "timeRange": {
                                    "startPeriod": {"period": "2000-01-01"},
                                    "endPeriod": {"period": "2026-09-30"},
                                },
                            },
                        ]
                    }
                ],
            },
        ],
    }
    data.update(over)
    return json.dumps({"meta": {}, "data": data})


# SDMX-CSV 2.0 with labels on coded components only (period and value bare,
# one free-text attribute, one label that repeats its id).
_CSV_LABELS = """\
STRUCTURE,STRUCTURE_ID,STRUCTURE_NAME,ACTION,FREQ,Frequency,REF_AREA,Reference area,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE,Unit of measure,UNIT_MULT,UNIT_MULT,COMMENT
dataflow,AG:DF_X(1.0),Flow X,I,M,Monthly,US,United States,2024-02,2.5,USD,US dollar,6,Millions,note
dataflow,AG:DF_X(1.0),Flow X,I,M,Monthly,NA,Namibia,2024-01,1.0,NAD,Namibia dollar,,,
dataflow,AG:DF_X(1.0),Flow X,I,M,Monthly,US,United States,2024-01,x,USD,US dollar,6,Millions,
"""

# SDMX-CSV 2.0 where every component, period and value included, has a label.
_CSV_PAIRED = """\
STRUCTURE,STRUCTURE_ID,STRUCTURE_NAME,ACTION,REF_AREA,GDP,TIME_PERIOD,Time period,OBS_VALUE,Observation value,UNIT_MEASURE,Unit of measure
DATAFLOW,AG:DF_X(1.0),Flow X,I,DEU,Germany,2024-Q1,,100.5,,IX,Index
"""

# SDMX-CSV 1.0, no labels.
_CSV_V1 = """\
DATAFLOW,REF_AREA,FREQ,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE,UNIT_MULT
AG:DF_X(1.0),US,A,2023,7,USD,3
AG:DF_X(1.0),US,A,2022,6,USD,3
"""

# Attribute rows with no period, attached to some dimensions or to none.
_CSV_ATTRIBUTES = """\
STRUCTURE,STRUCTURE_ID,ACTION,FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE,UNIT_MEASURE,SOURCE,EMPTY
dataflow,AG:DF_X(1.0),I,,US,,,IDX,,
dataflow,AG:DF_X(1.0),I,,,,,,Agency,
dataflow,AG:DF_X(1.0),I,,,,,,,
dataflow,AG:DF_X(1.0),I,M,,,,,,
dataflow,AG:DF_X(1.0),I,M,US,2024-01,1,,,
dataflow,AG:DF_X(1.0),I,M,GB,2024-01,2,,,
"""

# An answer that deletes one observation.
_CSV_DELETE = """\
STRUCTURE,STRUCTURE_ID,ACTION,REF_AREA,TIME_PERIOD,OBS_VALUE
dataflow,AG:DF_X(1.0),I,US,2024,1
dataflow,AG:DF_X(1.0),D,US,2023,
"""


# --------------------------------------------------------------------------- #
# Periods
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("2024", "2024-01-01"),
        ("2024-A1", "2024-01-01"),
        ("2024-S2", "2024-07-01"),
        ("2024-q3", "2024-07-01"),
        ("2024-07", "2024-07-01"),
        ("2024-M07", "2024-07-01"),
        ("2024-W01", "2024-01-01"),
        (" 2024-07-15 ", "2024-07-15"),
    ],
)
def test_period_start(label: str, expected: str) -> None:
    """This function checks that every SDMX label maps to its period's first day."""
    assert sdmx.period_start(label) == pd.Timestamp(expected)
    assert sdmx.parse_period(label) == pd.Timestamp(expected)


@pytest.mark.parametrize("label", ["2023-W53", "2024-02-30", "Jan 2024", "", None])
def test_period_start_rejects(label: object) -> None:
    """This function checks that impossible dates and non-SDMX text are not periods."""
    assert sdmx.period_start(label) is None


def test_parse_period_rejects() -> None:
    """This function checks that parse_period names the accepted forms."""
    with pytest.raises(ValueError, match="2024-W23"):
        sdmx.parse_period("soon")


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("2024", "2025-01-01"),
        ("2024-S2", "2025-01-01"),
        ("2024-Q4", "2025-01-01"),
        ("2024-02", "2024-03-01"),
        ("2024-W52", "2024-12-30"),
        ("2024-02-29", "2024-03-01"),
    ],
)
def test_period_after(label: str, expected: str) -> None:
    """This function checks that the day after covers the whole period."""
    assert sdmx.period_after(label) == pd.Timestamp(expected)


@pytest.mark.parametrize("label", ["9999", "9999-12", "9999-Q4", "9999-12-31"])
def test_period_after_the_last_year(label: str) -> None:
    """This function checks that a bound of 9999 ("no end") has an end that lies after every date."""
    after = sdmx.period_after(label)
    assert after > pd.Timestamp("9999-12-31")
    assert (pd.Series(pd.to_datetime(["2024-01-01"])) < after).all()
    assert statsuite.data_params(start="2020", end=label) == [
        ("startPeriod", "2020"),
        ("endPeriod", label),
    ]


@pytest.mark.parametrize(
    "label",
    ["2024-T2", "2024-D183", "2024-07-01T14:00:00", "2024-07-01/P1M", "2024-07-01Z"],
)
def test_labels_of_answers_are_no_bounds(label: str) -> None:
    """This function checks that a query's start or end refuses the labels only answers hold ("T2" may mean Q2)."""
    with pytest.raises(ValueError, match=r"is not a period; use 2024, .* 2024-Q2"):
        sdmx.period_bound(label, "end")
    with pytest.raises(ValueError, match="Cannot parse period"):
        sdmx.period_after(label)
    # A wrapper checks its own bounds with period_start.
    assert sdmx.period_start(label) is None


def test_period_bound() -> None:
    """This function checks that bounds are labels in upper case, dates in ISO form, or None."""
    assert sdmx.period_bound(None, "start") is None
    assert sdmx.period_bound(" 2024-q1 ", "start") == "2024-Q1"
    assert sdmx.period_bound(dt.date(2024, 5, 1), "start") == "2024-05-01"
    assert (
        sdmx.period_bound(dt.datetime(2024, 5, 1, 13, tzinfo=dt.UTC), "end")
        == "2024-05-01"
    )
    with pytest.raises(ValueError, match="end='May' is not a period"):
        sdmx.period_bound("May", "end")


# --------------------------------------------------------------------------- #
# Dataflows and keys
# --------------------------------------------------------------------------- #
def test_parse_flow() -> None:
    """This function checks that references parse to their parts, with a default agency for a bare id."""
    assert sdmx.parse_flow("DF_X") == sdmx.FlowRef(None, "DF_X", None)
    assert sdmx.parse_flow("DF_X", default_agency="AG").agency == "AG"
    assert sdmx.parse_flow(" OECD.SDD , DSD@DF , 4.1 ") == sdmx.FlowRef(
        "OECD.SDD", "DSD@DF", "4.1"
    )
    assert sdmx.parse_flow("AG,DF_X,latest").version is None
    assert sdmx.parse_flow("AG,DF_X,").version is None
    with pytest.raises(ValueError, match=r"\(AG,EXR\)"):
        sdmx.parse_flow("AG/EXR", example="AG,EXR")


def test_flow_ref_texts() -> None:
    """This function checks that a reference renders for data queries, structure paths and users."""
    bare = sdmx.FlowRef(None, "DF_X", None)
    full = sdmx.FlowRef("AG", "DF_X", "1.0")
    assert bare.data_ref() == ",DF_X,"
    assert full.data_ref() == "AG,DF_X,1.0"
    assert bare.structure_path() == "all/DF_X/latest"
    assert full.structure_path() == "AG/DF_X/1.0"
    assert bare.text() == "DF_X"
    assert full.text() == "AG,DF_X,1.0"


def test_flow_ref_with_a_version_and_no_agency() -> None:
    """This function checks that a pinned reference without an agency still names its dataflow."""
    ref = sdmx.FlowRef(None, "DF_X", "1.0")
    assert ref.text() == "all,DF_X,1.0"
    base = "https://x.test/rest"
    assert statsuite.data_url(base, ref) == f"{base}/data/all,DF_X,1.0/all"
    assert statsuite.structure_url(base, ref) == f"{base}/dataflow/all/DF_X/1.0"


def test_codes_text() -> None:
    """This function checks the text of a code, several codes, a number or a wildcard."""
    assert not sdmx.codes_text(None)
    assert sdmx.codes_text(" US+DE ") == "US+DE"
    assert sdmx.codes_text(["US", " ", "DE"]) == "US+DE"
    assert sdmx.codes_text(5) == "5"


def test_build_key() -> None:
    """This function checks that keys follow the structure's order and names match ignoring case."""
    dims = ["REF_AREA", "FREQ", "MEASURE"]
    assert sdmx.build_key(dims, {"freq": "M", "ref_area": ["US", "DE"]}) == "US+DE.M."
    with pytest.raises(ValueError, match="Unknown dimension"):
        sdmx.build_key(dims, {"colour": "red"})


def test_build_key_reads_whole_decimals_as_codes() -> None:
    """This function checks that a number pandas holds as a decimal gives the code, not two key parts."""
    codes = pd.Series([5, 7, None]).dropna().tolist()
    assert sdmx.build_key(["FREQ", "ITEM", "GEO"], {"item": codes}) == ".5+7."
    assert sdmx.codes_text(5.0) == "5"


@pytest.mark.parametrize(
    "value",
    [
        ["PT", None], ["PT", float("nan")], pd.NA, float("nan"), pd.NaT,
        b"PT", [b"PT"], {"PT": "Portugal"}, [["PT", "ES"]], 5.5, "1.1",
    ],
)  # fmt: skip
def test_build_key_refuses_what_is_not_a_code(value: object) -> None:
    """This function checks that a missing value, bytes, a mapping and a dot are refused, not spelled out."""
    with pytest.raises(ValueError, match="is not a code"):
        sdmx.build_key(["FREQ", "GEO"], {"geo": value})


def test_key_text() -> None:
    """This function checks that keys lose their blanks, empty means all and bad characters are refused."""
    assert sdmx.key_text("") == "all"
    assert sdmx.key_text("ALL") == "all"
    assert sdmx.key_text(" US . M ") == "US.M"
    with pytest.raises(ValueError, match=r"such as D\.USD"):
        sdmx.key_text("US/M", example="D.USD")


# --------------------------------------------------------------------------- #
# SDMX-ML
# --------------------------------------------------------------------------- #
def test_parse_xml_errors() -> None:
    """This function checks that text that is not XML raises the caller's error, naming the source."""
    with pytest.raises(sdmx.SDMXError, match="from the service"):
        sdmx.parse_xml("nope")
    with pytest.raises(_ServiceError, match="from the OECD"):
        sdmx.parse_xml("nope", source="the OECD", error=_ServiceError)


def test_parse_dataflows_xml() -> None:
    """This function checks the dataflow list, English names first, sorted by agency and flow."""
    other = '<str:Dataflow id="DF_A" agencyID="AA" version="2.0"><com:Name>Plain</com:Name></str:Dataflow>'
    nameless = '<str:Dataflow id="DF_B" agencyID="AG" version="1.0"/>'
    frame = sdmx.parse_dataflows_xml(_structure_xml(_FLOW_XML, other, nameless))
    assert frame.to_dict("records") == [
        {"agency": "AA", "flow": "DF_A", "version": "2.0", "name": "Plain", "structure": ""},
        {"agency": "AG", "flow": "DF_B", "version": "1.0", "name": "DF_B", "structure": ""},
        {"agency": "AG", "flow": "DF_X", "version": "1.0", "name": "Flow X", "structure": "DSD_X"},
    ]  # fmt: skip


def test_parse_structure_xml() -> None:
    """This function checks dimensions in key order, attributes, concepts, code lists and availability."""
    text = _structure_xml(_FLOW_XML, constraint=_constraint_xml())
    spec = sdmx.parse_structure_xml(text, sdmx.FlowRef(None, "DF_X", None))
    assert spec.flow == sdmx.FlowRef("AG", "DF_X", None)
    assert spec.name == "Flow X"
    assert [d.id for d in spec.dimensions] == ["FREQ", "REF_AREA"]
    area = spec.dimensions[1]
    assert area.codelist == ("AG", "CL_AREA", "1.0")
    assert area.concept == ("CS", "REF_AREA")
    assert spec.dimensions[0].concept == ("", "FREQ")
    assert [a.id for a in spec.attributes] == ["OBS_STATUS", "UNIT_MULT"]
    assert spec.codelists["AG", "CL_AREA", "1.0"] == {
        "US": "United States",
        "NA": "Namibie",
    }
    assert spec.codelists["AG", "CL_AREA", "1.1"] == {"DE": "Germany"}
    assert sdmx.concept_name(spec, area) == "Reference area"
    assert sdmx.concept_name(spec, spec.dimensions[0]) == "Frequency"
    assert sdmx.concept_name(spec, spec.attributes[1]) == "UNIT_MULT"
    avail = spec.availability
    assert avail is not None
    assert avail.flow == "AG,DF_X"
    assert avail.updated == pd.Timestamp("2026-11-09T11:29:45", tz="UTC")
    assert avail.observations == 42
    assert avail.series is None
    assert avail.codes == {"REF_AREA": ("US", "NA")}
    assert avail.start == pd.Timestamp("2000-01-01")
    assert avail.end == pd.Timestamp("2026-09-30T21:59:59")


def test_parse_structure_xml_without_constraint_or_dsd_ref() -> None:
    """This function checks that no constraint means no availability and no DSD reference takes the first."""
    flow = '<str:Dataflow id="DF_X" agencyID="AG" version="1.0"/>'
    spec = sdmx.parse_structure_xml(
        _structure_xml(flow), sdmx.FlowRef("AG", "DF_X", "1.0")
    )
    assert spec.availability is None
    assert spec.name == "DF_X"
    assert spec.dimensions == ()


@pytest.mark.parametrize("stamp", ["not a time", "NaT", ""])
def test_availability_xml_bad_time(stamp: str) -> None:
    """This function checks that an unreadable validFrom is None."""
    text = _structure_xml(_FLOW_XML, constraint=_constraint_xml(stamp))
    root = sdmx.parse_xml(text)
    found = sdmx.actual_constraints_xml(root)
    assert len(found) == 1
    assert sdmx.availability_xml(found[0]).updated is None


def test_parse_structure_xml_errors() -> None:
    """This function checks the errors for a missing dataflow, a missing structure and ambiguous ids."""
    with pytest.raises(_ServiceError, match="The OECD sent no dataflow AG,DF_Y"):
        sdmx.parse_structure_xml(
            _structure_xml(_FLOW_XML),
            sdmx.FlowRef("AG", "DF_Y", None),
            source="the OECD",
            error=_ServiceError,
        )
    with pytest.raises(sdmx.SDMXError, match="no data structure for DF_X"):
        sdmx.parse_structure_xml(
            _structure_xml(_FLOW_XML, dsd=""), sdmx.FlowRef(None, "DF_X", None)
        )
    twin = _FLOW_XML.replace('agencyID="AG"', 'agencyID="ZZ"', 1)
    with pytest.raises(ValueError, match=r"several agencies \(AG, ZZ\)"):
        sdmx.parse_structure_xml(
            _structure_xml(_FLOW_XML, twin), sdmx.FlowRef(None, "DF_X", None)
        )


def _dimensions_xml(body: str) -> tuple[sdmx.Component, ...]:
    """
    This function reads the dimensions of a structure with this dimension list.

    Args:
        body (str): The content of the ``str:DimensionList``.

    Returns:
        tuple[sdmx.Component, ...]: The dimensions.
    """
    dsd = (
        '<str:DataStructures><str:DataStructure id="DSD_X" version="1.0" agencyID="AG">'
        f"<str:DataStructureComponents><str:DimensionList>{body}</str:DimensionList>"
        "</str:DataStructureComponents></str:DataStructure></str:DataStructures>"
    )
    text = _structure_xml(_FLOW_XML, dsd=dsd)
    return sdmx.parse_structure_xml(text, sdmx.FlowRef("AG", "DF_X", None)).dimensions


def test_dimensions_xml_keep_the_listed_order() -> None:
    """This function checks that the order of the list decides, as SDMX 2.1 says, not the positions stated."""
    dims = _dimensions_xml(
        '<str:Dimension id="FREQ"/><str:Dimension id="GEO"/>'
        '<str:Dimension id="ITEM" position="3"/><str:Dimension id="UNIT"/>'
    )
    assert [d.id for d in dims] == ["FREQ", "GEO", "ITEM", "UNIT"]
    dims = _dimensions_xml(
        '<str:Dimension id="GEO" position="2"/><str:Dimension id="FREQ" position="1"/>'
    )
    assert [d.id for d in dims] == ["GEO", "FREQ"]


def test_measure_dimension_xml_is_part_of_the_key() -> None:
    """This function checks that the measure dimension takes its place in the key and names its concept scheme."""
    dims = _dimensions_xml(
        '<str:Dimension id="FREQ" position="1"/>'
        '<str:MeasureDimension id="MEASURE" position="2"><str:LocalRepresentation><str:Enumeration>'
        '<Ref id="CS_MEASURE" agencyID="AG" version="1.0"/>'
        "</str:Enumeration></str:LocalRepresentation></str:MeasureDimension>"
        '<str:Dimension id="GEO" position="3"/>'
        '<str:TimeDimension id="TIME_PERIOD" position="4"/>'
    )
    ids = [d.id for d in dims]
    assert ids == ["FREQ", "MEASURE", "GEO"]
    assert dims[1].codelist == ("AG", "CS_MEASURE", "1.0")
    assert sdmx.build_key(ids, {"freq": "A", "geo": "PT"}) == "A..PT"


_CORE = (
    "<str:Codelists>"
    '<str:Codelist id="CL_GEO" agencyID="AG" version="1.0"><str:Code id="PT"/></str:Codelist>'
    "</str:Codelists><str:Concepts>"
    '<str:ConceptScheme id="CS" agencyID="AG" version="1.0"><str:Concept id="GEO"><str:CoreRepresentation>'
    '<str:Enumeration><Ref id="CL_GEO" agencyID="AG" version="1.0"/></str:Enumeration>'
    "</str:CoreRepresentation></str:Concept></str:ConceptScheme></str:Concepts>"
)
_GEO_LIST = ("AG", "CL_GEO", "1.0")
_GEO_URN = f"{_URN}.conceptscheme.Concept=AG:CS(1.0).GEO"
_GEO_LIST_URN = f"{_URN}.codelist.Codelist=AG:CL_GEO(1.0)"


@pytest.mark.parametrize(
    ("concept", "local", "expected"),
    [
        ('<Ref id="GEO" maintainableParentID="CS" agencyID="AG"/>', "", _GEO_LIST),
        (f"<URN>{_GEO_URN}</URN>", "", _GEO_LIST),
        (
            f"<URN>{_GEO_URN}</URN>",
            '<str:LocalRepresentation><str:TextFormat textType="String"/></str:LocalRepresentation>',
            None,
        ),
        (
            '<Ref id="OTHER" maintainableParentID="CS" agencyID="AG"/>',
            f"<str:LocalRepresentation><str:Enumeration><URN>{_GEO_LIST_URN}</URN></str:Enumeration></str:LocalRepresentation>",
            _GEO_LIST,
        ),
    ],
)
def test_code_list_of_the_concept_xml(
    concept: str, local: str, expected: tuple[str, str, str] | None
) -> None:
    """This function checks that a dimension without a representation of its own takes its concept's."""
    text = _structure_xml(
        _FLOW_XML,
        dsd=f'{_CORE}<str:DataStructures><str:DataStructure id="DSD_X" version="1.0">'
        '<str:DataStructureComponents><str:DimensionList><str:Dimension id="GEO">'
        f"<str:ConceptIdentity>{concept}</str:ConceptIdentity>{local}"
        "</str:Dimension></str:DimensionList></str:DataStructureComponents>"
        "</str:DataStructure></str:DataStructures>",
    )
    spec = sdmx.parse_structure_xml(text, sdmx.FlowRef("AG", "DF_X", None))
    assert spec.dimensions[0].codelist == expected
    assert spec.dimensions[0].concept[0] == "CS"


def _versions_xml(ref: str = '<Ref id="DSD_X" version="{v}" agencyID="AG"/>') -> str:
    """
    This function returns a message with two versions of a dataflow and of its data structure.

    Args:
        ref (str): How a dataflow names its data structure, with ``{v}`` for
            the version.

    Returns:
        str: The message; version 2.0 lists its dimensions the other way.
    """
    flows, dsds = "", ""
    for version, dims in (("1.0", ("FREQ", "GEO")), ("2.0", ("GEO", "FREQ"))):
        flows += (
            f'<str:Dataflow id="DF_X" agencyID="AG" version="{version}">'
            f'<com:Name xml:lang="en">Version {version}</com:Name>'
            f"<str:Structure>{ref.format(v=version)}</str:Structure></str:Dataflow>"
        )
        listed = "".join(f'<str:Dimension id="{d}"/>' for d in dims)
        dsds += (
            f'<str:DataStructure id="DSD_X" agencyID="AG" version="{version}"><str:DataStructureComponents>'
            f"<str:DimensionList>{listed}</str:DimensionList></str:DataStructureComponents></str:DataStructure>"
        )
    return _structure_xml(flows, dsd=f"<str:DataStructures>{dsds}</str:DataStructures>")


@pytest.mark.parametrize(
    "ref",
    [
        '<Ref id="DSD_X" version="{v}" agencyID="AG"/>',
        f"<URN>{_URN}.datastructure.DataStructure=AG:DSD_X({{v}})</URN>",
    ],
)
def test_parse_structure_xml_reads_the_pinned_version(ref: str) -> None:
    """This function checks that a pinned version is the one read, whatever way it names its data structure."""
    text = _versions_xml(ref)
    spec = sdmx.parse_structure_xml(text, sdmx.FlowRef("AG", "DF_X", "2.0"))
    assert spec.name == "Version 2.0"
    assert [d.id for d in spec.dimensions] == ["GEO", "FREQ"]
    # "2" and "2.0.0" (SDMX 3.0) spell the same version.
    assert (
        sdmx.parse_structure_xml(text, sdmx.FlowRef("AG", "DF_X", "2")).name
        == "Version 2.0"
    )
    # What text() writes for a pinned reference without an agency reads back.
    pinned = sdmx.parse_flow(sdmx.FlowRef(None, "DF_X", "2.0").text())
    assert sdmx.parse_structure_xml(text, pinned).flow.agency == "AG"
    unpinned = sdmx.parse_structure_xml(text, sdmx.FlowRef("AG", "DF_X", None))
    assert unpinned.name == "Version 1.0"
    with pytest.raises(
        sdmx.SDMXError, match=r"no dataflow AG,DF_X,3\.0; .* 1\.0, 2\.0"
    ):
        sdmx.parse_structure_xml(text, sdmx.FlowRef("AG", "DF_X", "3.0"))


def test_parse_structure_xml_accepts_a_dataflow_without_a_version() -> None:
    """This function checks that a dataflow that states no version is taken for the one asked for."""
    flow = _FLOW_XML.replace('agencyID="AG" version="1.0"', 'agencyID="AG"', 1)
    spec = sdmx.parse_structure_xml(
        _structure_xml(flow), sdmx.FlowRef("AG", "DF_X", "2.0")
    )
    assert spec.name == "Flow X"


# Cube regions, as (included, dimension id to codes, ids whose codes are left out).
_REGIONS = [
    ([(True, {"GEO": ["PT"]}), (True, {"GEO": ["ES", "PT"]})], {"GEO": ("PT", "ES")}),
    ([(True, {"GEO": ["PT", "ES"]}), (False, {"GEO": ["US"]})], {"GEO": ("PT", "ES")}),
    ([(True, {"GEO": ["PT", "US"]}), (False, {"GEO": ["US"]})], {"GEO": ("PT",)}),
    ([(False, {"GEO": ["US"]})], {}),
    # Without FREQ the second region holds every frequency.
    ([(True, {"GEO": ["PT"], "FREQ": ["A"]}), (True, {"GEO": ["ES"]})], {"GEO": ("PT", "ES")}),
    # The excluded region leaves out US at one frequency only.
    (
        [(True, {"GEO": ["PT", "US"]}), (False, {"GEO": ["US"], "FREQ": ["A"]})],
        {"GEO": ("PT", "US")},
    ),
]  # fmt: skip


def _region_xml(body: str) -> sdmx.Availability:
    """
    This function reads the availability of an actual constraint with these cube regions.

    Args:
        body (str): The ``str:CubeRegion`` elements.

    Returns:
        sdmx.Availability: The availability.
    """
    root = sdmx.parse_xml(
        f'{_HEAD}<str:Constraints><str:ContentConstraint id="C" type="Actual">{body}'
        f"</str:ContentConstraint></str:Constraints>{_TAIL}"
    )
    return sdmx.availability_xml(sdmx.actual_constraints_xml(root)[0])


@pytest.mark.parametrize(("regions", "expected"), _REGIONS)
def test_availability_joins_included_regions(
    regions: list[tuple[bool, dict[str, list[str]]]],
    expected: dict[str, tuple[str, ...]],
) -> None:
    """This function checks that codes come from every included region and none from an excluded one."""
    body = ""
    for included, keys in regions:
        body += f'<str:CubeRegion include="{str(included).lower()}">'
        for dim, codes in keys.items():
            values = "".join(f"<com:Value> {c}\n</com:Value>" for c in codes)
            body += f'<com:KeyValue id="{dim}">{values}</com:KeyValue>'
        body += "</str:CubeRegion>"
    assert _region_xml(body).codes == expected
    # SDMX-JSON 1.0 writes "isIncluded", 2.0 "include".
    for flag in ("isIncluded", "include"):
        found = sdmx.availability_json(
            {
                "cubeRegions": [
                    {
                        flag: included,
                        "keyValues": [{"id": d, "values": [f" {c} " for c in v]} for d, v in keys.items()],
                    }
                    for included, keys in regions
                ]
            }
        )  # fmt: skip
        assert found.codes == expected


def test_availability_leaves_out_excluded_values() -> None:
    """This function checks that a region that lists the codes it does not hold makes none available."""
    body = (
        '<str:CubeRegion><com:KeyValue id="GEO" include="false"><com:Value>US</com:Value></com:KeyValue>'
        '<com:KeyValue id="FREQ"><com:Value>A</com:Value></com:KeyValue></str:CubeRegion>'
    )
    assert _region_xml(body).codes == {"FREQ": ("A",)}
    keys = [{"id": "GEO", "include": False, "values": ["US"]}, {"id": "FREQ", "values": ["A"]}]  # fmt: skip
    found = sdmx.availability_json({"cubeRegions": [{"keyValues": keys}]})
    assert found.codes == {"FREQ": ("A",)}


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2020-M01", "2024-M06", ("2020-01-01", "2024-06-01")),
        ("2020-S1", "2024-S2", ("2020-01-01", "2024-07-01")),
        ("2020-W05", "2024-Q3", ("2020-01-27", "2024-07-01")),
        ("2020-T2", "2024-D183", ("2020-05-01", "2024-07-01")),
        ("1960-01-01T00:00:00+01:00", "2024", ("1959-12-31T23:00", "2024-01-01")),
        ("2020", "9999-12-31T23:59:59.9999999Z", ("2020-01-01", None)),
    ],
)
def test_availability_reads_period_labels(
    start: str, end: str, expected: tuple[str, str | None]
) -> None:
    """This function checks that a time range in reporting periods is read as periods, not as times of day."""
    wanted = tuple(None if e is None else pd.Timestamp(e) for e in expected)
    body = (
        '<str:CubeRegion include="true"><com:KeyValue id="TIME_PERIOD"><com:TimeRange>'
        f"<com:StartPeriod>{start}</com:StartPeriod><com:EndPeriod>{end}</com:EndPeriod>"
        "</com:TimeRange></com:KeyValue></str:CubeRegion>"
    )
    found = _region_xml(body)
    assert (found.start, found.end) == wanted
    span = {"startPeriod": {"period": start}, "endPeriod": {"period": end}}
    region = {"keyValues": [{"id": "TIME_PERIOD", "timeRange": span}]}
    found = sdmx.availability_json({"cubeRegions": [region]})
    assert (found.start, found.end) == wanted


def test_availability_spans_every_region() -> None:
    """This function checks that the period range runs over all regions, and is open when one of them is."""

    def region(start: str, end: str) -> dict[str, Any]:
        """
        This function returns a cube region with a time range.

        Args:
            start (str): Its first period.
            end (str): Its last period.

        Returns:
            dict[str, Any]: The region.
        """
        span = {"startPeriod": {"period": start}, "endPeriod": {"period": end}}
        return {"keyValues": [{"id": "TIME_PERIOD", "timeRange": span}]}

    first, second = region("2010", "2024"), region("1999", "2005")
    found = sdmx.availability_json({"cubeRegions": [first, second]})
    assert (found.start, found.end) == (
        pd.Timestamp("1999-01-01"),
        pd.Timestamp("2024-01-01"),
    )
    found = sdmx.availability_json({"cubeRegions": [first, {"keyValues": []}]})
    assert (found.start, found.end) == (None, None)


# An SDMX error message (SDMX 2.1), as a service may send it with status 200.
_ERROR_XML = (
    '<mes:Error xmlns:mes="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"'
    ' xmlns:com="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common">'
    '<mes:ErrorMessage code="500"><com:Text>Internal server error</com:Text></mes:ErrorMessage>'
    '<mes:ErrorMessage code="1001"><com:Text>Try again\n later</com:Text></mes:ErrorMessage></mes:Error>'
)
_ERROR_JSON = json.dumps(
    {
        "errors": [
            {"code": 500, "title": "Internal server error"},
            {"code": 1001, "title": "Busy", "detail": "Try again\n later"},
        ]
    }
)
_ERROR_TEXT = "Internal server error (code 500); Try again later (code 1001)"


def test_error_message_is_no_empty_list() -> None:
    """This function checks that an SDMX error message raises with its text, in SDMX-ML and in SDMX-JSON."""
    flow = sdmx.FlowRef("AG", "DF_X", None)
    calls: list[Callable[[], object]] = [
        lambda: sdmx.parse_dataflows_xml(_ERROR_XML, error=_ServiceError),
        lambda: sdmx.parse_structure_xml(_ERROR_XML, flow, error=_ServiceError),
        lambda: sdmx.parse_dataflows_json(_ERROR_JSON, error=_ServiceError),
        lambda: sdmx.parse_structure_json(_ERROR_JSON, flow, error=_ServiceError),
    ]
    for call in calls:
        with pytest.raises(_ServiceError) as info:
            call()
        assert str(info.value) == f"The service sent an error message: {_ERROR_TEXT}."
    # parse_xml still reads it, for a wrapper that takes the message apart.
    assert sdmx.parse_xml(_ERROR_XML).tag.endswith("Error")


def test_errors_next_to_data_are_no_failure() -> None:
    """This function checks that an answer with data is read whatever its error list says."""
    message = json.loads(_structure_json())
    message["errors"] = [{"code": 1, "title": "Deprecated"}]
    assert len(sdmx.parse_dataflows_json(json.dumps(message))) == 1
    assert sdmx.parse_dataflows_json('{"data": {}, "errors": []}').empty


def test_a_web_page_is_no_empty_list() -> None:
    """This function checks that a page that happens to be valid XML is refused."""
    page = "<html><head><title>Maintenance</title></head><body/></html>"
    with pytest.raises(_ServiceError, match=r"from the OECD \(not SDMX-ML\): '<html>"):
        sdmx.parse_dataflows_xml(page, source="the OECD", error=_ServiceError)


# --------------------------------------------------------------------------- #
# SDMX-JSON
# --------------------------------------------------------------------------- #
def test_parse_json_errors() -> None:
    """This function checks that non-JSON and non-object answers raise and a missing data part is empty."""
    with pytest.raises(_ServiceError, match="from the BIS \\(not JSON\\)"):
        sdmx.parse_json("<html/>", source="the BIS", error=_ServiceError)
    with pytest.raises(sdmx.SDMXError, match="not an SDMX-JSON message"):
        sdmx.parse_json("[1, 2]")
    with pytest.raises(sdmx.SDMXError, match="not JSON"):
        sdmx.parse_json("[" * 200_000)  # past the recursion limit
    assert sdmx.parse_json('{"meta": {}}') == {}


def test_parse_dataflows_json() -> None:
    """This function checks the dataflow list from SDMX-JSON."""
    flows = [
        {"id": "DF_B", "agencyID": "AG", "version": "1.0", "name": " Plain "},
        {"id": "DF_A", "agencyID": "AG", "version": "1.0"},
    ]
    frame = sdmx.parse_dataflows_json(_structure_json(dataflows=flows))
    assert frame["flow"].tolist() == ["DF_A", "DF_B"]
    assert frame["name"].tolist() == ["DF_A", "Plain"]
    assert sdmx.parse_dataflows_json(_structure_json())["structure"].tolist() == [
        "DSD_X"
    ]


def test_parse_structure_json() -> None:
    """This function checks the same structure, read from SDMX-JSON."""
    spec = sdmx.parse_structure_json(
        _structure_json(), sdmx.FlowRef(None, "DF_X", "1.0")
    )
    assert spec.flow == sdmx.FlowRef("AG", "DF_X", "1.0")
    assert spec.name == "Flow X"
    assert [d.id for d in spec.dimensions] == ["FREQ", "REF_AREA"]
    area = spec.dimensions[1]
    assert area.codelist == ("AG", "CL_AREA", "1.0")
    assert area.concept == ("CS", "REF_AREA")
    assert spec.dimensions[0].codelist is None
    assert spec.dimensions[0].position == 0
    assert sdmx.concept_name(spec, area) == "Reference area"
    assert sdmx.concept_name(spec, spec.dimensions[0]) == "FREQ"
    assert spec.codelists == {("AG", "CL_AREA", "1.0"): {"US": "United States"}}
    avail = spec.availability
    assert avail is not None
    assert avail.flow == "AG,DF_X"
    assert avail.series == 7
    assert avail.observations is None
    assert avail.updated == pd.Timestamp("2026-11-09T11:29:45", tz="UTC")
    assert avail.codes == {"REF_AREA": ("US", "NA")}
    assert (avail.start, avail.end) == (
        pd.Timestamp("2000-01-01"),
        pd.Timestamp("2026-09-30"),
    )


def test_parse_structure_json_variants() -> None:
    """This function checks constraints under contentConstraints with a type, none at all, and an unattached one."""
    loose = {
        "type": "actual",
        "cubeRegions": [{"keyValues": [{"id": "A", "values": ["X"]}]}],
    }
    spec = sdmx.parse_structure_json(
        _structure_json(dataConstraints=[], contentConstraints=[loose]),
        sdmx.FlowRef("AG", "DF_X", None),
    )
    assert spec.availability == sdmx.Availability(
        "", None, None, None, None, None, {"A": ("X",)}
    )
    bare = sdmx.parse_structure_json(
        _structure_json(dataConstraints=[]), sdmx.FlowRef("AG", "DF_X", None)
    )
    assert bare.availability is None
    assert sdmx.actual_constraint_json({}) is None


def test_parse_structure_json_errors() -> None:
    """This function checks the errors for a missing dataflow and a missing structure."""
    with pytest.raises(_ServiceError, match="The BIS sent no dataflow ZZ,DF_X"):
        sdmx.parse_structure_json(
            _structure_json(),
            sdmx.FlowRef("ZZ", "DF_X", None),
            source="the BIS",
            error=_ServiceError,
        )
    with pytest.raises(sdmx.SDMXError, match="no data structure for AG,DF_X"):
        sdmx.parse_structure_json(
            _structure_json(dataStructures=[]), sdmx.FlowRef("AG", "DF_X", None)
        )


def _structure_with(dimension_list: dict[str, Any], **over: Any) -> sdmx.Structure:
    """
    This function reads an SDMX-JSON structure with this dimension list.

    Args:
        dimension_list (dict[str, Any]): The ``dimensionList`` object.
        **over (Any): Other parts of ``data`` to replace.

    Returns:
        sdmx.Structure: The structure.
    """
    parts = {"dimensionList": dimension_list}
    dsd = {"id": "DSD_X", "version": "1.0", "dataStructureComponents": parts}
    text = _structure_json(dataStructures=[dsd], **over)
    return sdmx.parse_structure_json(text, sdmx.FlowRef("AG", "DF_X", None))


@pytest.mark.parametrize(
    ("dims", "measure", "expected"),
    [
        ([("FREQ", 0), ("GEO", 2)], 1, ["FREQ", "MEASURE", "GEO"]),
        ([("FREQ", 1), ("GEO", 3)], 2, ["FREQ", "MEASURE", "GEO"]),
        ([("FREQ", None), ("GEO", None)], 1, ["FREQ", "MEASURE", "GEO"]),
        ([("FREQ", 0), ("GEO", 1)], 2, ["FREQ", "GEO", "MEASURE"]),
        ([("FREQ", 0), ("GEO", 1)], None, ["FREQ", "GEO", "MEASURE"]),
        # The order of the list decides, not the positions stated.
        ([("GEO", 1), ("FREQ", 0)], 2, ["GEO", "FREQ", "MEASURE"]),
    ],
)
def test_measure_dimension_json_is_part_of_the_key(
    dims: list[tuple[str, int | None]], measure: int | None, expected: list[str]
) -> None:
    """This function checks that the measure dimension, listed apart in SDMX-JSON 1.0, takes its place in the key."""

    def item(cid: str, position: int | None) -> dict[str, Any]:
        """
        This function returns a dimension, with its position if there is one.

        Args:
            cid (str): Its id.
            position (int | None): Its position.

        Returns:
            dict[str, Any]: The dimension.
        """
        return {"id": cid} if position is None else {"id": cid, "position": position}

    spec = _structure_with(
        {
            "dimensions": list(starmap(item, dims)),
            "measureDimensions": [item("MEASURE", measure)],
        }
    )
    assert [d.id for d in spec.dimensions] == expected


def test_parse_structure_xml_with_a_data_structure_named_without_a_version() -> None:
    """This function checks that the id alone finds the data structure when no version is named."""
    text = _versions_xml('<Ref id="DSD_Y" agencyID="AG"/>').replace(
        '<str:DataStructure id="DSD_X" agencyID="AG" version="2.0">',
        '<str:DataStructure id="DSD_Y" agencyID="AG" version="2.0">',
    )
    spec = sdmx.parse_structure_xml(text, sdmx.FlowRef("AG", "DF_X", None))
    assert [d.id for d in spec.dimensions] == ["GEO", "FREQ"]


def test_code_list_of_the_concept_json() -> None:
    """This function checks that a dimension without a representation of its own takes its concept's."""
    concept = {"id": "GEO", "coreRepresentation": {"enumeration": _GEO_LIST_URN}}
    text = {"textFormat": {"textType": "String"}}
    spec = _structure_with(
        {
            "dimensions": [
                {"id": "GEO", "conceptIdentity": _GEO_URN},
                {"id": "TEXT", "conceptIdentity": _GEO_URN, "localRepresentation": text},
                {"id": "EMPTY", "conceptIdentity": _GEO_URN, "localRepresentation": {}},
                {"id": "PLAIN"},
            ]
        },
        conceptSchemes=[{"id": "CS", "concepts": [concept]}],
    )  # fmt: skip
    assert [d.codelist for d in spec.dimensions] == [_GEO_LIST, None, _GEO_LIST, None]


def test_parse_structure_json_reads_the_pinned_version() -> None:
    """This function checks that a pinned version is the one read, and an absent one an error."""
    text = _structure_json(
        dataflows=[
            {
                "id": "DF_X", "agencyID": "AG", "version": v, "name": f"Version {v}",
                "structure": f"{_URN}.datastructure.DataStructure=AG:DSD_X({v})",
            }
            for v in ("1.0", "2.0")
        ],
        dataStructures=[
            {
                "id": "DSD_X", "version": v,
                "dataStructureComponents": {"dimensionList": {"dimensions": [{"id": d} for d in dims]}},
            }
            for v, dims in (("1.0", ("FREQ", "GEO")), ("2.0", ("GEO", "FREQ")))
        ],
    )  # fmt: skip
    spec = sdmx.parse_structure_json(text, sdmx.FlowRef("AG", "DF_X", "2.0"))
    assert spec.name == "Version 2.0"
    assert [d.id for d in spec.dimensions] == ["GEO", "FREQ"]
    with pytest.raises(sdmx.SDMXError, match=r"no dataflow AG,DF_X,3\.0"):
        sdmx.parse_structure_json(text, sdmx.FlowRef("AG", "DF_X", "3.0"))


def test_parse_structure_json_refuses_an_ambiguous_id() -> None:
    """This function checks that a bare id held by several agencies raises, as it does in SDMX-ML."""
    flows = [{"id": "DF_X", "agencyID": a} for a in ("ZZ", "AG")]
    with pytest.raises(ValueError, match=r"several agencies \(AG, ZZ\)"):
        sdmx.parse_structure_json(
            _structure_json(dataflows=flows), sdmx.FlowRef(None, "DF_X", None)
        )


# --------------------------------------------------------------------------- #
# SDMX-CSV
# --------------------------------------------------------------------------- #
def test_csv_columns_detects_labels() -> None:
    """This function checks that label columns follow coded components and free text has none."""
    header = _CSV_LABELS.splitlines()[0].split(",")
    names, dims, labels = sdmx.csv_columns(header)
    assert labels
    assert dims == ["freq", "ref_area"]
    assert names == [
        "", "", "", "",
        "freq", "freq_label", "ref_area", "ref_area_label",
        "time_period", "obs_value",
        "unit_measure", "unit_measure_label", "unit_mult", "unit_mult_label",
        "comment",
    ]  # fmt: skip


def test_csv_columns_paired_and_v1() -> None:
    """This function checks that paired labels are read whatever their header and SDMX-CSV 1.0 has one lead column."""
    header = _CSV_PAIRED.splitlines()[0].split(",")
    names, dims, labels = sdmx.csv_columns(header, paired=True)
    assert labels
    assert dims == ["ref_area"]
    assert names[4:6] == ["ref_area", "ref_area_label"]
    names, dims, labels = sdmx.csv_columns(_CSV_V1.splitlines()[0].split(","))
    assert not labels
    assert not names[0]
    assert dims == ["ref_area", "freq"]


@pytest.mark.parametrize("header", [[], ["KEY", "TIME_PERIOD"], ["STRUCTURE", "X"]])
def test_csv_columns_rejects(header: list[str]) -> None:
    """This function checks that a header that is not SDMX-CSV raises the caller's error."""
    with pytest.raises(_ServiceError, match="from the ECB \\(not SDMX-CSV\\)"):
        sdmx.csv_columns(header, source="the ECB", error=_ServiceError)


def test_typed_frame_keeps_ids_in_lower_case() -> None:
    """This function checks that every component of a lower-case answer without labels is read."""
    csv = (
        "DATAFLOW,LAST UPDATE,freq,unit,geo,TIME_PERIOD,OBS_VALUE,OBS_FLAG,conf_status,Last change\n"
        "AG:DF_X(1.0),x,A,EUR,PT,2023,10,p,F,y\nAG:DF_X(1.0),x,A,EUR,ES,2023,20,,F,y\n"
    )
    frame, dims = sdmx.typed_frame(csv)
    assert dims == ["freq", "unit", "geo"]
    assert frame["key"].tolist() == ["A.EUR.ES", "A.EUR.PT"]
    assert frame.columns[-3:].tolist() == ["obs_flag", "conf_status", "last change"]
    assert sdmx.to_wide(frame).columns.tolist() == ["date", "A.EUR.ES", "A.EUR.PT"]


def test_csv_columns_leaves_out_a_leading_column_of_the_service() -> None:
    """This function checks that a leading column that is no component does not enter the key."""
    header = ["DATAFLOW", "LAST UPDATE", "freq", "unit", "geo", "TIME_PERIOD", "OBS_VALUE"]  # fmt: skip
    names, dims, labels = sdmx.csv_columns(header)
    assert names == ["", "", "freq", "unit", "geo", "time_period", "obs_value"]
    assert dims == ["freq", "unit", "geo"]
    assert not labels


@pytest.mark.parametrize(
    ("header", "dims", "labels"),
    [
        ("DATAFLOW,FREQ,Frequency,REF_AREA,Reference area", ["freq", "ref_area"], True),
        ("DATAFLOW,FREQ,Frequency,GEO,Country", ["freq", "geo"], True),
        ("DATAFLOW,FREQ,,GEO,", ["freq", "geo"], True),
        # A nameless column after a component and its label is neither.
        ("DATAFLOW,FREQ,Frequency,,GEO", ["freq", "geo"], True),
        ("DATAFLOW,FREQ,FREQ,GEO,GEO", ["freq", "geo"], True),
        ("DATAFLOW,freq,Time frequency,geo,Country", ["freq", "geo"], True),
        ("DATAFLOW,freq,unit,GEO", ["freq", "unit", "geo"], False),
        ("DATAFLOW,freqCode,geoArea", ["freqcode", "geoarea"], False),
        ("DATAFLOW,1D,GEO", ["1d", "geo"], False),
        ("DATAFLOW,GEO@X,FREQ", ["geo@x", "freq"], False),
        # An id with its label in one cell is a component.
        ("DATAFLOW,FREQ: Frequency", ["freq: frequency"], False),
        ("STRUCTURE,STRUCTURE_ID,STRUCTURE_NAME,ACTION,freq,frequency", ["freq"], True),
    ],
)
def test_csv_columns_without_a_structure_name(
    header: str, dims: list[str], labels: bool
) -> None:
    """This function checks which cells of a header are dimensions and which are their labels."""
    cells = [*header.split(","), "TIME_PERIOD", "OBS_VALUE", "Last update"]
    names, found, has_labels = sdmx.csv_columns(cells)
    assert (found, has_labels) == (dims, labels)
    assert [n for n in names if n in dims] == dims


def test_typed_frame_tells_a_dimension_from_labels_by_the_rows() -> None:
    """This function checks that a column that varies within a code is a dimension, and one that does not its label."""
    rows = "X,A,PT,2024,1,p\nX,A,ES,2024,2,\n"
    frame, dims = sdmx.typed_frame(
        f"DATAFLOW,FREQ,Geo,TIME_PERIOD,OBS_VALUE,obsFlag\n{rows}"
    )
    assert dims == ["freq", "geo"]
    assert frame["key"].tolist() == ["A.ES", "A.PT"]
    assert frame["obsflag"].tolist()[1] == "p"
    frame, dims = sdmx.typed_frame(
        "DATAFLOW,FREQ,Frequency,GEO,Country,TIME_PERIOD,OBS_VALUE\n"
        "X,A,Annual,PT,Portugal,2024,1\nX,A,Annual,ES,Spain,2024,2\n"
    )
    assert dims == ["freq", "geo"]
    assert frame["geo_label"].tolist() == ["Spain", "Portugal"]
    # A label may be spelled in two ways; its header shows what it is.
    frame, dims = sdmx.typed_frame(
        "DATAFLOW,GEO,Reference area,TIME_PERIOD,OBS_VALUE\n"
        "X,PT,Portugal,2023,1\nX,PT,Portugal (EU),2024,2\n"
    )
    assert dims == ["geo"]


def test_typed_frame_with_blank_label_headers() -> None:
    """This function checks that label columns without a header are still the labels of the column before."""
    frame, dims = sdmx.typed_frame(
        "DATAFLOW,FREQ,,GEO,,TIME_PERIOD,OBS_VALUE,,\nX,A,Annual,PT,Portugal,2024,1,,\n"
    )
    assert dims == ["freq", "geo"]
    assert frame.columns.tolist() == [
        "key", "freq", "freq_label", "geo", "geo_label", "time_period", "date", "obs_value"
    ]  # fmt: skip


@pytest.mark.parametrize(
    "text",
    [
        "<html>\n<p>Maintenance</p>\n<p>Sorry, we are back soon, thanks</p></html>",
        'DATAFLOW,A,TIME_PERIOD,OBS_VALUE,NOTE\nx,US,2024,1,"cut',
        "DATAFLOW,A,TIME_PERIOD,OBS_VALUE\nx,US,2024,1,2,3\n",
    ],
)
def test_typed_frame_of_what_is_no_csv(text: str) -> None:
    """This function checks that a page, an answer cut in a quoted cell and a row too long raise the caller's error."""
    with pytest.raises(_ServiceError, match="from the OECD \\(not SDMX-CSV\\)"):
        sdmx.typed_frame(text, source="the OECD", error=_ServiceError)


def test_typed_frame_with_labels() -> None:
    """This function checks that rows are typed, keyed, dated and sorted and NA stays a code."""
    frame, dims = sdmx.typed_frame(_CSV_LABELS)
    assert dims == ["freq", "ref_area"]
    assert frame[sdmx.KEY].tolist() == ["M.NA", "M.US", "M.US"]
    assert frame[sdmx.DATE].tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-02-01"),
    ]
    assert frame[sdmx.VALUE].isna().tolist() == [False, True, False]
    assert frame[sdmx.VALUE].dtype == "float64"
    assert list(frame.columns[:6]) == [
        "key", "freq", "freq_label", "ref_area", "ref_area_label", "time_period"
    ]  # fmt: skip
    assert "action" not in frame.columns
    assert sdmx.dimension_columns(frame) == dims


def test_typed_frame_paired_drops_empty_period_labels() -> None:
    """This function checks that the period and value label columns are dropped."""
    frame, _ = sdmx.typed_frame(_CSV_PAIRED, paired=True)
    assert "time_period_label" not in frame.columns
    assert "obs_value_label" not in frame.columns
    assert frame.loc[0, "ref_area_label"] == "Germany"
    assert frame.loc[0, sdmx.DATE] == pd.Timestamp("2024-01-01")


def test_typed_frame_spreads_attributes() -> None:
    """This function checks that attribute rows fill matching observations, then disappear."""
    frame, _ = sdmx.typed_frame(_CSV_ATTRIBUTES)
    assert frame["ref_area"].tolist() == ["GB", "US"]
    assert frame["unit_measure"].fillna("").tolist() == ["", "IDX"]
    assert frame["source"].tolist() == ["Agency", "Agency"]


def test_spread_attributes_joins_the_rows_of_one_series() -> None:
    """This function checks that each attribute row fills its attributes and the last one wins a conflict."""
    csv = (
        "STRUCTURE,STRUCTURE_ID,ACTION,REF_AREA,TIME_PERIOD,OBS_VALUE,TITLE,DECIMALS\n"
        "dataflow,AG:DF_X(1.0),I,US,,,Prices,1\n"
        "dataflow,AG:DF_X(1.0),I,US,,,,2\n"
        "dataflow,AG:DF_X(1.0),I,US,2024,1,,\n"
    )
    frame, _ = sdmx.typed_frame(csv)
    assert frame[["title", "decimals"]].to_numpy().tolist() == [["Prices", "2"]]


_DELETE_HEAD = "STRUCTURE,STRUCTURE_ID,ACTION,REF_AREA,TIME_PERIOD,OBS_VALUE,TITLE\n"


def test_typed_frame_keeps_the_deletion_of_a_series() -> None:
    """This function checks that a deletion without a period, which covers every period, is not lost."""
    gone = "dataflow,AG:DF_X(1.0),D,US,,,\n"
    frame, _ = sdmx.typed_frame(
        f"{_DELETE_HEAD}dataflow,AG:DF_X(1.0),I,PT,2024,1,\n{gone}"
    )
    assert sdmx.live(frame)["key"].tolist() == ["PT"]
    dropped = sdmx.deleted(frame)
    assert dropped["key"].tolist() == ["US"]
    assert dropped[["time_period", "date", "obs_value"]].isna().all(axis=None)
    assert len(sdmx.to_tidy(frame)) == 1
    alone, _ = sdmx.typed_frame(_DELETE_HEAD + gone)
    assert sdmx.deleted(alone)["key"].tolist() == ["US"]
    assert sdmx.to_tidy(alone).empty


def test_deletions_and_live_rows_keep_their_own_attributes() -> None:
    """This function checks that a deletion fills no live row and an attribute row no deletion."""
    frame, _ = sdmx.typed_frame(
        f"{_DELETE_HEAD}dataflow,AG:DF_X(1.0),I,US,,,New title\n"
        "dataflow,AG:DF_X(1.0),I,US,2024,1,\n"
        "dataflow,AG:DF_X(1.0),D,US,,,Old title\n"
        "dataflow,AG:DF_X(1.0),D,US,2023,-,\n"
    )
    assert sdmx.live(frame)["title"].tolist() == ["New title"]
    assert sdmx.deleted(frame)["title"].fillna("").tolist() == ["", "Old title"]


def test_typed_frame_keeps_deletions() -> None:
    """This function checks that ACTION is kept when it marks deletions and live and deleted split them."""
    frame, _ = sdmx.typed_frame(_CSV_DELETE)
    assert frame["action"].tolist() == ["D", "I"]
    assert sdmx.deleted(frame)[sdmx.PERIOD].tolist() == ["2023"]
    assert "action" not in sdmx.deleted(frame).columns
    assert sdmx.live(frame)[sdmx.PERIOD].tolist() == ["2024"]
    assert sdmx.to_wide(frame).columns.tolist() == ["date", "US"]
    assert len(sdmx.to_tidy(frame)) == 1


def test_typed_frame_empty() -> None:
    """This function checks that no body, or a header alone, is an empty frame."""
    frame, dims = sdmx.typed_frame("  \n")
    assert frame.empty
    assert dims == []
    frame, dims = sdmx.typed_frame(_CSV_V1.splitlines()[0] + "\n")
    assert frame.empty
    assert dims == ["ref_area", "freq"]


def test_with_dates_on_a_foreign_csv() -> None:
    """This function checks that a non-SDMX-CSV frame with key and time_period gets dates and floats."""
    raw = pd.DataFrame(
        {
            "key": ["B", "A", "A"],
            "time_period": ["2024", "2024-Q2", "?"],
            "obs_value": ["1", "2", "3"],
        }
    )
    out = sdmx.with_dates(raw)
    assert out["key"].tolist() == ["A", "A", "B"]
    assert out[sdmx.DATE].isna().tolist() == [False, True, False]
    assert out.columns.tolist() == ["key", "time_period", "date", "obs_value"]
    no_value = sdmx.with_dates(raw.drop(columns="obs_value"))
    assert "obs_value" not in no_value.columns
    assert sdmx.with_dates(raw.iloc[:0])[sdmx.DATE].dtype == "datetime64[ns]"
    stamps = raw.iloc[:1].assign(time_period=pd.Timestamp("2024-02-01"))
    assert sdmx.with_dates(stamps)[sdmx.DATE].tolist() == [pd.Timestamp("2024-02-01")]
    # Rows joined from several answers repeat their index.
    twice = sdmx.with_dates(pd.concat([raw, raw]))
    assert twice["obs_value"].tolist() == [2.0, 2.0, 3.0, 3.0, 1.0, 1.0]


def _one_series(*rows: tuple[str, str]) -> str:
    """
    This function returns an SDMX-CSV answer with one series.

    Args:
        *rows (tuple[str, str]): The period and the value of each observation.

    Returns:
        str: The answer.
    """
    head = "DATAFLOW,REF_AREA,TIME_PERIOD,OBS_VALUE\n"
    return head + "".join(f"AG:DF_X(1.0),US,{p},{v}\n" for p, v in rows)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("2024-T1", "2024-01-01"),
        ("2024-t3", "2024-09-01"),
        ("2024-D001", "2024-01-01"),
        ("2024-D366", "2024-12-31"),
        ("2024-07-01T14:00:00", "2024-07-01T14:00:00"),
        ("2024-07-01T14:00:00.5Z", "2024-07-01T14:00:00.5"),
        ("2024-07-01T14:00:00+02:00", "2024-07-01T12:00:00"),
        ("2024-07-01T00:00:00+02:00", "2024-06-30T22:00:00"),
        ("2024-06-30T24:00:00", "2024-07-01"),
        ("2024-06-30T24:00:00.000+02:00", "2024-06-30T22:00:00"),
        ("2024-07-01/P1M", "2024-07-01"),
        ("2024-07-01T14:00:00/PT1H30M", "2024-07-01T14:00:00"),
        ("2024-Q3+02:00", "2024-07-01"),
        ("2024-07-01Z", "2024-07-01"),
        ("2024-M07", "2024-07-01"),
        ("2024-T4", None),
        ("2023-D366", None),
        ("2024-D000", None),
        ("2024-07-01T25:00:00", None),
        ("2024-07-01T24:30:00", None),
        ("0001-01-01T00:00:00+02:00", None),
        ("2024-07-01/P", None),
        ("2024-07/P1M", None),
        ("2024-B1", None),
    ],
)
def test_with_dates_reads_the_labels_of_answers(
    label: str, expected: str | None
) -> None:
    """This function checks the date of each kind of label that SDMX defines, and none for another text."""
    frame, _ = sdmx.typed_frame(_one_series((label, "1")))
    assert frame["time_period"].tolist() == [label]
    (date,) = frame[sdmx.DATE]
    assert date is pd.NaT if expected is None else date == pd.Timestamp(expected)


def test_with_dates_outside_the_nanosecond_range() -> None:
    """This function checks that a year that nanoseconds cannot hold does not fail the whole answer."""
    frame, _ = sdmx.typed_frame(_one_series(("9999", "3"), ("2024", "2"), ("1600", "1")))  # fmt: skip
    assert frame[sdmx.DATE].dtype == "datetime64[us]"
    assert [d.year for d in frame[sdmx.DATE]] == [1600, 2024, 9999]
    near, _ = sdmx.typed_frame(_one_series(("2024", "1")))
    assert near[sdmx.DATE].dtype == "datetime64[ns]"


def test_with_dates_reads_decimals_exactly() -> None:
    """This function checks that decimals of 16 and 17 digits keep their last digit on pandas 2 too."""
    values = [math.sqrt(i) for i in range(500)]
    csv = _one_series(*((str(1000 + i), repr(v)) for i, v in enumerate(values)))
    assert sdmx.typed_frame(csv)[0][sdmx.VALUE].tolist() == values


def test_with_dates_warns_about_text_observations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that observations that are text, not the marks of a missing value, are reported once."""
    marks = [("2020", ""), ("2021", "NaN"), ("2022", "-"), ("2023", "."), ("2024", "4.5")]  # fmt: skip
    with caplog.at_level(logging.WARNING, logger="wrapkit.sdmx"):
        sdmx.typed_frame(_one_series(*marks))
        assert not caplog.records
        frame, _ = sdmx.typed_frame(
            _one_series(*marks, ("2025", "NO0010000001"), ("2026", "Certificate 12"))
        )
    assert frame[sdmx.VALUE].isna().sum() == 6
    (record,) = caplog.records
    assert record.getMessage() == (
        "2 of 7 observations are text, such as 'NO0010000001'; obs_value holds "
        "numbers only, so it has no value for them."
    )


def _with_component(name: str, *, dimension: bool) -> str:
    """
    This function returns an SDMX-CSV 1.0 answer with a component of this name.

    Args:
        name (str): The component id.
        dimension (bool): Whether it is a dimension, and not an attribute.

    Returns:
        str: The answer, with the codes D and B of the component.
    """
    if dimension:
        return (
            f"DATAFLOW,GEO,{name},TIME_PERIOD,OBS_VALUE\n"
            "AG:DF_X(1.0),PT,D,2024,1\nAG:DF_X(1.0),PT,B,2024,2\n"
        )
    return (
        f"DATAFLOW,GEO,TIME_PERIOD,OBS_VALUE,{name}\n"
        "AG:DF_X(1.0),PT,2023,1,D\nAG:DF_X(1.0),PT,2024,2,B\n"
    )


@pytest.mark.parametrize(
    ("name", "long", "tidy"),
    [
        ("DATE", "date_", "date_"),
        ("KEY", "key_", "key_"),
        ("UNIT", "unit", "unit_"),
        ("VALUE", "value", "value_"),
        ("ITEM", "item", "item"),
    ],
)
def test_dimension_named_like_a_column_of_the_frames(
    name: str, long: str, tidy: str
) -> None:
    """This function checks that a dimension called DATE, KEY, UNIT or VALUE keeps its codes and rows."""
    frame, dims = sdmx.typed_frame(_with_component(name, dimension=True))
    assert dims == ["geo", long] == sdmx.dimension_columns(frame)
    assert frame["key"].tolist() == ["PT.B", "PT.D"]
    assert len(sdmx.live(frame)) == 2
    assert sdmx.deleted(frame).empty
    shaped = sdmx.to_tidy(frame)
    assert shaped.columns.tolist() == ["date", "geo", tidy, "value", "unit"]
    assert shaped[tidy].tolist() == ["B", "D"]
    assert shaped["value"].tolist() == [2.0, 1.0]
    assert sdmx.to_wide(frame).columns.tolist() == ["date", "PT.B", "PT.D"]
    assert sdmx.to_tidy(pd.DataFrame(), dims=dims).columns.tolist() == (
        shaped.columns.tolist()
    )


@pytest.mark.parametrize(
    ("name", "column"),
    [
        ("DATE", "date_"),
        ("KEY", "key_"),
        ("UNIT", "unit"),
        ("VALUE", "value"),
    ],
)
def test_attribute_named_like_a_column_of_the_frames(name: str, column: str) -> None:
    """This function checks that an attribute of such a name keeps its values."""
    frame, dims = sdmx.typed_frame(_with_component(name, dimension=False))
    assert dims == ["geo"]
    assert frame[column].tolist() == ["D", "B"]
    assert len(sdmx.to_tidy(frame)) == 2


_TWO_ACTIONS = "STRUCTURE,STRUCTURE_ID,ACTION,ACTION,GEO,TIME_PERIOD,OBS_VALUE\n"


@pytest.mark.parametrize(
    "text",
    [
        _with_component("ACTION", dimension=True),
        f"{_TWO_ACTIONS}dataflow,AG:DF_X(1.0),I,D,PT,2024,1\n",
        f"{_TWO_ACTIONS}dataflow,AG:DF_X(1.0),D,B,PT,2024,1\n",
        # An attribute of that name next to the leading column.
        (
            "STRUCTURE,STRUCTURE_ID,ACTION,GEO,TIME_PERIOD,OBS_VALUE,ACTION\n"
            "dataflow,AG:DF_X(1.0),I,PT,2024,1,D\n"
        ),
        # In other letters, which only a component has.
        "DATAFLOW,freq,geo,TIME_PERIOD,OBS_VALUE,action\nAG:DF_X(1.0),A,PT,2024,1,D\n",
        "DATAFLOW,FREQ,GEO,TIME_PERIOD,OBS_VALUE,Action\nAG:DF_X(1.0),A,PT,2024,1,D\n",
    ],
)
def test_component_action_is_refused_when_it_looks_like_a_deletion(text: str) -> None:
    """This function checks that a component called ACTION does not delete rows, nor lose its codes, in silence."""
    with pytest.raises(_ServiceError, match="The OECD sent a component called ACTION"):
        sdmx.typed_frame(text, source="the OECD", error=_ServiceError)


def test_component_action_with_other_codes() -> None:
    """This function checks that a dimension called ACTION is read when no code of it looks like a deletion."""
    frame, dims = sdmx.typed_frame(
        f"{_TWO_ACTIONS}dataflow,AG:DF_X(1.0),I,BUY,PT,2024,1\n"
    )
    assert dims == ["action", "geo"]
    assert sdmx.to_tidy(frame)["action"].tolist() == ["BUY"]


def test_action_column_after_the_components() -> None:
    """This function checks that a mark in the last column, as the ECB writes it, still counts."""
    frame, _ = sdmx.typed_frame(
        "DATAFLOW,REF_AREA,TIME_PERIOD,OBS_VALUE,ACTION\n"
        "AG:DF_X(1.0),US,2023,1,Replace\nAG:DF_X(1.0),US,2024,,Delete\n"
    )
    assert sdmx.live(frame)["time_period"].tolist() == ["2023"]
    assert sdmx.deleted(frame)["time_period"].tolist() == ["2024"]


# --------------------------------------------------------------------------- #
# Reshapes
# --------------------------------------------------------------------------- #
_UNREAD = _one_series(("2024-B1", "10"), ("2024-B2", "20"), ("2024-01", "5"))


@pytest.mark.parametrize("shape", [sdmx.to_tidy, sdmx.to_wide])
def test_reshapes_refuse_to_merge_undated_rows(
    shape: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    """This function checks that observations told apart only by labels without a date raise, naming the labels."""
    frame, _ = sdmx.typed_frame(_UNREAD)
    with pytest.raises(
        ValueError, match=r"2024-B1, 2024-B2 of one .* time_period, but"
    ):
        shape(frame)
    # The same labels in different series lose nothing.
    apart = frame.assign(key=["US", "US", "PT"], ref_area=["US", "US", "PT"])
    assert shape(apart)["date"].isna().any()


@pytest.mark.parametrize("shape", [sdmx.to_tidy, sdmx.to_wide])
@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_reshapes_keep_a_row_without_a_period(
    shape: Callable[[pd.DataFrame], pd.DataFrame], missing: object
) -> None:
    """This function checks that a row whose period is missing is kept without a date, as in a file read back."""
    raw = pd.DataFrame(
        {"key": ["US", "US"], "time_period": ["2024", missing], "obs_value": [1.0, 2.0]}
    )
    out = shape(sdmx.with_dates(raw))
    assert out["date"].isna().tolist() == [False, True]
    both = pd.DataFrame({"key": "US", "time_period": ["2024-B1", missing]})
    with pytest.raises(ValueError, match="Periods 2024-B1, blank of one series"):
        shape(sdmx.with_dates(both.assign(obs_value=1.0)))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("2024-Q1", "2024-T1"),
        ("2024", "2024-D001"),
        ("2024-01-01", "2024-01-01/P1Y"),
        ("2024-01-01", "2024-01-01T00:00:00"),
        ("2024-07-01/P7D", "2024-07-01/P1M"),
    ],
)
def test_with_dates_refuses_two_periods_with_one_date(first: str, second: str) -> None:
    """This function checks that a label that only answers hold cannot overwrite another period of its series."""
    with pytest.raises(ValueError, match=f"Periods {first}, {second} of one series"):
        sdmx.typed_frame(_one_series((first, "1"), (second, "2")))
    # Not in another series, nor twice the same label, nor a deleted one.
    csv = _one_series((first, "1"), (first, "2")) + f"AG:DF_X(1.0),PT,{second},3\n"
    assert len(sdmx.to_tidy(sdmx.typed_frame(csv)[0])) == 3
    frame, _ = sdmx.typed_frame(
        f"{_DELETE_HEAD}dataflow,AG:DF_X(1.0),I,US,{first},1,\n"
        f"dataflow,AG:DF_X(1.0),D,US,{second},,\n"
    )
    assert len(sdmx.live(frame)) == 1


def test_periods_of_mixed_frequencies_are_kept_as_before() -> None:
    """This function checks that a year and its first month in one series, both read before, do not raise."""
    frame, _ = sdmx.typed_frame(_one_series(("2024", "1"), ("2024-01", "2")))
    assert len(sdmx.to_tidy(frame)) == 2


def test_reshapes_refuse_two_periods_joined_from_two_answers() -> None:
    """This function checks that frames with one date each still raise once they are joined."""
    parts = [
        sdmx.typed_frame(_one_series((label, "1")))[0]
        for label in ("2024-Q1", "2024-T1")
    ]
    with pytest.raises(ValueError, match="Periods 2024-Q1, 2024-T1"):
        sdmx.to_wide(pd.concat(parts))


def test_to_tidy_refuses_to_merge_undated_rows_without_dimensions() -> None:
    """This function checks the same for a table without dimension columns, and shortens a long list."""
    rows = [(f"2024-X{i}", str(i)) for i in range(1, 9)]
    frame, _ = sdmx.typed_frame(_one_series(*rows))
    with pytest.raises(ValueError, match=r"2024-X5 and 3 more"):
        sdmx.to_tidy(frame, dims=[])


def test_with_dates_names_the_labels_it_does_not_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that a label without a date is reported once, whatever shape is asked for, and kept."""
    with caplog.at_level(logging.WARNING, logger="wrapkit.sdmx"):
        frame, _ = sdmx.typed_frame(_one_series(("2024-B1", "10"), ("2024-01", "5")))
        for shape in (sdmx.to_tidy, sdmx.to_wide):
            assert shape(frame)["date"].isna().tolist() == [False, True]
    (record,) = caplog.records
    assert record.getMessage() == (
        "1 observation(s) have a period label that is not read as a date (2024-B1), "
        "so their date is missing; a file updated by key and date keeps only one of "
        "them per series."
    )


def test_with_dates_says_nothing_about_deleted_rows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This function checks that the deletion of a whole series, which has no period, is no unread label."""
    with caplog.at_level(logging.WARNING, logger="wrapkit.sdmx"):
        sdmx.typed_frame(f"{_DELETE_HEAD}dataflow,AG:DF_X(1.0),D,US,,,\n")
    assert not caplog.records


def test_an_update_of_the_long_frame_reports_the_rows_it_loses(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that a long file updated by key and date keeps every dated row, and that the log names the others."""

    def stored(*rows: tuple[str, str]) -> list[str]:
        """
        This function updates a new file with an answer.

        Args:
            *rows (tuple[str, str]): The period and the value of each observation.

        Returns:
            list[str]: The periods stored.
        """
        path = tmp_path / f"{rows[0][0]}.csv"
        frame, _ = sdmx.typed_frame(_one_series(*rows))
        update_frame(path, frame, ["key", "date"])
        return pd.read_csv(path, dtype=str)["time_period"].tolist()

    trimesters = ["2024-T1", "2024-T2", "2024-T3"]
    with caplog.at_level(logging.WARNING, logger="wrapkit.sdmx"):
        assert stored(*((label, "1") for label in trimesters)) == trimesters
        assert not caplog.records
        # What a file keyed by date can hold: 2024 and one row without a date.
        assert len(stored(("2024-B1", "1"), ("2024-B2", "2"), ("2024", "3"))) == 2
    assert "(2024-B1, 2024-B2)" in caplog.text


def test_reshapes_of_undated_rows_without_their_labels() -> None:
    """This function checks that a frame without time_period, whose labels nobody can name, is reshaped as before."""
    frame, _ = sdmx.typed_frame(_UNREAD)
    bare = frame.drop(columns="time_period")
    assert len(sdmx.to_tidy(bare, dims=["ref_area"])) == 3


def test_trimesters_stay_apart_in_every_shape() -> None:
    """This function checks that the trimesters of SDMX are dated, so an update keeps each of them."""
    frame, _ = sdmx.typed_frame(
        _one_series(("2024-T1", "10"), ("2024-T2", "20"), ("2024-T3", "30"))
    )
    starts = ["2024-01-01", "2024-05-01", "2024-09-01"]
    assert sdmx.to_tidy(frame)["date"].tolist() == [pd.Timestamp(d) for d in starts]
    assert sdmx.to_wide(frame)["US"].tolist() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize(
    ("unit", "mult", "expected"),
    [
        ("USD", "6", "USD millions"),
        ("USD", "0", "USD"),
        ("USD", float("nan"), "USD"),
        (" EUR ", "5", "EUR x 10^5"),
        ("EUR", "-3", "EUR thousandths"),
        # Read back from a CSV with a blank cell in the column.
        ("USD", 6.0, "USD millions"),
        ("USD", "0.0", "USD"),
        ("USD", -3.0, "USD thousandths"),
    ],
)
def test_unit_label(unit: object, mult: object, expected: str) -> None:
    """This function checks units with their multiplier words."""
    assert sdmx.unit_label(unit, mult) == expected


@pytest.mark.parametrize("unit", [None, pd.NA, float("nan"), "  "])
def test_unit_label_missing(unit: object) -> None:
    """This function checks that no unit is NA."""
    assert sdmx.unit_label(unit, "6") is pd.NA


def test_cell_text() -> None:
    """This function checks that missing cells are empty text and others are trimmed."""
    assert [sdmx.cell_text(v) for v in (None, pd.NA, float("nan"), " x ", 3)] == [
        "", "", "", "x", "3"
    ]  # fmt: skip


def test_to_tidy() -> None:
    """This function checks the tidy shape, with the unit and multiplier folded together."""
    frame, _ = sdmx.typed_frame(_CSV_V1)
    tidy = sdmx.to_tidy(frame)
    assert tidy.columns.tolist() == ["date", "ref_area", "freq", "value", "unit"]
    assert tidy["unit"].tolist() == ["USD thousands", "USD thousands"]
    assert tidy["value"].tolist() == [6.0, 7.0]
    plain = sdmx.to_tidy(frame.drop(columns=["unit_mult"]), dims=["ref_area"])
    assert plain.columns.tolist() == ["date", "ref_area", "value", "unit"]
    assert plain["unit"].tolist() == ["USD", "USD"]
    ecb = frame.rename(columns={"unit_measure": "unit"})
    assert sdmx.to_tidy(ecb, unit="unit")["unit"].iloc[0] == "USD thousands"
    no_unit = sdmx.to_tidy(frame.drop(columns=["unit_measure"]))
    assert no_unit["unit"].isna().all()


def test_reshapes_of_an_empty_frame() -> None:
    """This function checks that empty frames keep their shapes."""
    empty = pd.DataFrame()
    assert sdmx.dimension_columns(empty) == []
    assert sdmx.to_tidy(empty).columns.tolist() == ["date", "value", "unit"]
    wide = sdmx.to_wide(empty)
    assert wide.columns.tolist() == ["date"]
    assert wide["date"].dtype == "datetime64[ns]"
    assert sdmx.deleted(empty).empty
    assert sdmx.live(empty) is empty


def test_to_tidy_with_unit_labels() -> None:
    """This function checks that the unit's label replaces its code when asked for and present."""
    frame, _ = sdmx.typed_frame(_CSV_LABELS)
    tidy = sdmx.to_tidy(frame, unit_labels=True)
    assert tidy["unit"].tolist() == [
        "Namibia dollar",
        "US dollar millions",
        "US dollar millions",
    ]
    codes, _ = sdmx.typed_frame(_CSV_V1)
    assert sdmx.to_tidy(codes, unit_labels=True)["unit"].iloc[0] == "USD thousands"


def test_to_wide() -> None:
    """This function checks for one float column per key, by date."""
    frame, _ = sdmx.typed_frame(_CSV_LABELS)
    wide = sdmx.to_wide(frame)
    assert wide.columns.tolist() == ["date", "M.NA", "M.US"]
    assert wide["date"].tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-02-01"),
    ]
    assert wide["M.US"].iloc[1] == 2.5


def test_public_names() -> None:
    """This function checks that everything in __all__ exists."""
    assert all(hasattr(sdmx, name) for name in sdmx.__all__)


@pytest.mark.parametrize("key", [".", "..", "...", " . . "])
def test_a_key_of_dots_only_is_all(key: str) -> None:
    """This function checks that an all-wildcard key of dots becomes all, never a dot segment the HTTP library would drop."""
    assert sdmx.key_text(key) == "all"
    url = statsuite.data_url("https://x.test/rest", "FLOW", key)
    assert url.endswith("/data/FLOW/all")
    assert sdmx.key_text("A..B") == "A..B"
