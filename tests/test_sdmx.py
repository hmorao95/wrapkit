"""This module tests :mod:`wrapkit.sdmx` on small synthetic SDMX messages."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the dates given as period bounds
import json  # For assembling SDMX-JSON structure messages
from typing import Any  # For type hints of the synthetic messages

import pandas as pd  # For timestamps, NA values and the frames
import pytest  # For parametrized tests and expected exceptions

from wrapkit import (
    sdmx,
    statsuite,
)  # For the module under test, and statsuite's URLs built on its keys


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
    '<str:Dimension id="REF_AREA" position="2">'
    '<str:ConceptIdentity><Ref id="REF_AREA" maintainableParentID="CS"/></str:ConceptIdentity>'
    "<str:LocalRepresentation><str:Enumeration>"
    '<Ref id="CL_AREA" agencyID="AG" version="1.0"/>'
    "</str:Enumeration></str:LocalRepresentation>"
    "</str:Dimension>"
    '<str:Dimension id="FREQ" position="1"/>'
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
                            {
                                "id": "REF_AREA",
                                "position": 1,
                                "conceptIdentity": f"{_URN}.conceptscheme.Concept=AG:CS(1.0).REF_AREA",
                                "localRepresentation": {
                                    "enumeration": f"{_URN}.codelist.Codelist=AG:CL_AREA(1.0)"
                                },
                            },
                            {"id": "FREQ", "position": 0},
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


# --------------------------------------------------------------------------- #
# Reshapes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("unit", "mult", "expected"),
    [
        ("USD", "6", "USD millions"),
        ("USD", "0", "USD"),
        ("USD", float("nan"), "USD"),
        (" EUR ", "5", "EUR x 10^5"),
        ("EUR", "-3", "EUR thousandths"),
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
