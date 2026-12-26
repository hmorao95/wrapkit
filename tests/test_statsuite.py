"""This module tests :mod:`wrapkit.statsuite` on synthetic .Stat Suite answers."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the dates and times given as bounds and updatedAfter
import json  # For writing the SDMX-JSON text read back by parse_json
import time  # For timing the error-page title search
from typing import Any  # For type hints

import pandas as pd  # For the fixed "now" of the constraint tests
import pytest  # For parametrize and raises

from wrapkit import sdmx, statsuite  # For the module under test and its SDMX helpers

_BASE = "https://stats.example.org/rest"


class _ServiceError(RuntimeError):
    """This class stands in for a wrapper's own error class."""


# --------------------------------------------------------------------------- #
# Media types
# --------------------------------------------------------------------------- #
def test_media_types() -> None:
    """This function checks that the Accept headers name the SDMX media types and their versions."""
    assert statsuite.CSV_V1 == "application/vnd.sdmx.data+csv;version=1.0.0"
    assert statsuite.CSV_V2 == "application/vnd.sdmx.data+csv;version=2.0.0"
    assert statsuite.JSON_DATA == "application/vnd.sdmx.data+json"
    assert statsuite.JSON_STRUCTURE == (
        "application/vnd.sdmx.structure+json;version=1.0"
    )
    assert statsuite.XML_STRUCTURE == "application/vnd.sdmx.structure+xml;version=2.1"


# --------------------------------------------------------------------------- #
# URLs
# --------------------------------------------------------------------------- #
def test_data_url() -> None:
    """This function checks that a data URL carries AGENCY,ID,VERSION (empty for the latest) and the key."""
    url = statsuite.data_url(_BASE + "/", "AG.SUB,DSD_X@DF_X", "USA+DEU.M..")
    assert url == f"{_BASE}/data/AG.SUB,DSD_X@DF_X,/USA+DEU.M.."
    pinned = sdmx.FlowRef("AG", "DF_X", "1.2")
    assert statsuite.data_url(_BASE, pinned) == f"{_BASE}/data/AG,DF_X,1.2/all"
    assert statsuite.data_url(_BASE, "AG,DF_X,latest", "") == (
        f"{_BASE}/data/AG,DF_X,/all"
    )


def test_data_url_bare_id() -> None:
    """This function checks that a bare dataflow id is sent alone, leaving the agency to the service."""
    assert statsuite.data_url(_BASE, "DF_X", " a . b ") == f"{_BASE}/data/DF_X/a.b"


@pytest.mark.parametrize(
    ("flow", "key"),
    [
        ("AG,DF_X/../x", "all"),
        ("AG,DF_X", "A.B?x=1"),
        ("AG,DF_X", "A/B"),
        ("AG,DF_X", "A#B"),
    ],
)
def test_data_url_refuses_unsafe_parts(flow: str, key: str) -> None:
    """This function checks that a flow or key that would add a path segment or parameter is refused."""
    with pytest.raises(ValueError, match=r"dataflow reference|series key"):
        statsuite.data_url(_BASE, flow, key)


def test_flowref_is_checked() -> None:
    """This function checks that a FlowRef built by hand is checked like a reference given as text."""
    with pytest.raises(ValueError, match="dataflow reference"):
        statsuite.data_url(_BASE, sdmx.FlowRef("AG", "DF/X", None))


@pytest.mark.parametrize(
    "base",
    ["stats.example.org/rest", "ftp://stats.example.org", "https://x.org/rest?a=1",
     "https://x.org/r#f", "https:///rest", "https://x.org/a b", "https://x.org/a\tb"],
)  # fmt: skip
def test_base_url_checked(base: str) -> None:
    """This function checks that the base is refused unless it is an http(s) URL without a query or fragment."""
    with pytest.raises(ValueError, match="base REST URL"):
        statsuite.data_url(base, "AG,DF_X")


def test_structure_url() -> None:
    """This function checks that a structure URL uses AGENCY/ID/VERSION, with all and latest by default."""
    assert statsuite.structure_url(_BASE, "AG,DF_X") == (
        f"{_BASE}/dataflow/AG/DF_X/latest"
    )
    assert statsuite.structure_url(_BASE, "DF_X") == (
        f"{_BASE}/dataflow/all/DF_X/latest"
    )
    assert statsuite.structure_url(
        _BASE, sdmx.FlowRef("AG", "DSD_X", "2.0"), resource="datastructure"
    ) == (f"{_BASE}/datastructure/AG/DSD_X/2.0")


def test_structure_url_refuses_unknown_resource() -> None:
    """This function checks that only SDMX structural resources make a structure URL."""
    with pytest.raises(ValueError, match="structural resource"):
        statsuite.structure_url(_BASE, "AG,DF_X", resource="data")


def test_dataflows_url() -> None:
    """This function checks that the dataflow list is every agency's, or one agency's."""
    assert statsuite.dataflows_url(_BASE) == f"{_BASE}/dataflow/all/all/latest"
    assert statsuite.dataflows_url(_BASE, "AG.SUB") == (
        f"{_BASE}/dataflow/AG.SUB/all/latest"
    )
    for agency in ("AG/x", "AG\n"):
        with pytest.raises(ValueError, match="agency id"):
            statsuite.dataflows_url(_BASE, agency)


def test_availability_url() -> None:
    """This function checks that an availableconstraint URL names every provider and the component(s)."""
    assert statsuite.availability_url(_BASE, "AG,DF_X") == (
        f"{_BASE}/availableconstraint/AG,DF_X,/all/all/all"
    )
    assert statsuite.availability_url(
        _BASE, "AG,DF_X,1.0", "USA..", " REF_AREA+FREQ "
    ) == (f"{_BASE}/availableconstraint/AG,DF_X,1.0/USA../all/REF_AREA+FREQ")


@pytest.mark.parametrize("component", ["", "REF_AREA/x", "1A", "A+", "A&b=1"])
def test_availability_url_refuses_bad_component(component: str) -> None:
    """This function checks that a component is refused unless it is ids joined by + (or all)."""
    with pytest.raises(ValueError, match="component id"):
        statsuite.availability_url(_BASE, "AG,DF_X", "all", component)


# --------------------------------------------------------------------------- #
# Query parameters
# --------------------------------------------------------------------------- #
def test_data_params_empty() -> None:
    """This function checks that no arguments give no parameters."""
    assert statsuite.data_params() == []


def test_data_params_all() -> None:
    """This function checks that every argument becomes its parameter, in a fixed order."""
    params = statsuite.data_params(
        labels=True,
        start="2024-q1",
        end=dt.date(2024, 12, 31),
        first_n=2,
        last_n=1,
        updated_after="2024-06-01T12:30:00+02:00",
        dimension_at_observation="AllDimensions",
        detail="dataonly",
        include_history=False,
    )
    assert params == [
        ("format", "csvfilewithlabels"),
        ("startPeriod", "2024-Q1"),
        ("endPeriod", "2024-12-31"),
        ("firstNObservations", "2"),
        ("lastNObservations", "1"),
        ("updatedAfter", "2024-06-01T10:30:00Z"),
        ("dimensionAtObservation", "AllDimensions"),
        ("detail", "dataonly"),
        ("includeHistory", "false"),
    ]


def test_data_params_codes_only_and_history() -> None:
    """This function checks that labels=False asks for codes only and that include_history=True is sent."""
    params = statsuite.data_params(labels=False, include_history=True)
    assert params == [("format", "csvfile"), ("includeHistory", "true")]


def test_data_params_end_covers_its_period() -> None:
    """This function checks that a start inside the end's period is allowed and one after it is not."""
    assert statsuite.data_params(start="2024-07", end="2024") == [
        ("startPeriod", "2024-07"),
        ("endPeriod", "2024"),
    ]
    with pytest.raises(ValueError, match="is after end"):
        statsuite.data_params(start="2025-01", end="2024")


def test_data_params_bad_period() -> None:
    """This function checks that a bound that is not a period is refused."""
    with pytest.raises(ValueError, match="start='soon' is not a period"):
        statsuite.data_params(start="soon")


@pytest.mark.parametrize("count", [0, -1, 1.5, True, "3"])
def test_data_params_bad_count(count: Any) -> None:
    """This function checks that a count that is not a positive whole number is refused."""
    with pytest.raises(ValueError, match="last_n must be a positive whole number"):
        statsuite.data_params(last_n=count)


def test_updated_after_datetime() -> None:
    """This function checks that an aware datetime is sent in UTC, with seconds kept and fractions dropped."""
    stamp = dt.datetime(2024, 1, 2, 3, 4, 5, 999, tzinfo=dt.UTC)
    assert statsuite.data_params(updated_after=stamp) == [
        ("updatedAfter", "2024-01-02T03:04:05Z")
    ]
    assert statsuite.data_params(updated_after="2024-01-02T03:04:05Z") == [
        ("updatedAfter", "2024-01-02T03:04:05Z")
    ]


_NAIVE = dt.datetime(2024, 1, 1)  # ruff: ignore[call-datetime-without-tzinfo] - the test needs a time without a zone


@pytest.mark.parametrize(
    "value", ["2024-06-01", "2024-06-01T00:00:00", "yesterday", _NAIVE]
)
def test_updated_after_needs_a_zone(value: Any) -> None:
    """This function checks that a time without a zone (read in the service's local time) is refused."""
    with pytest.raises(ValueError, match="with a zone"):
        statsuite.data_params(updated_after=value)


def test_data_params_bad_dimension_and_detail() -> None:
    """This function checks that the dimension at observation must be an id and detail an SDMX value."""
    assert statsuite.data_params(dimension_at_observation=" REF_AREA ") == [
        ("dimensionAtObservation", "REF_AREA")
    ]
    with pytest.raises(ValueError, match="not a dimension id"):
        statsuite.data_params(dimension_at_observation="A&x=1")
    with pytest.raises(ValueError, match="detail='everything' is not allowed"):
        statsuite.data_params(detail="everything")


def test_structure_params() -> None:
    """This function checks that references is all by default and that detail and a resource name are accepted."""
    assert statsuite.structure_params() == [("references", "all")]
    assert statsuite.structure_params(references="codelist", detail="allstubs") == [
        ("references", "codelist"),
        ("detail", "allstubs"),
    ]
    assert statsuite.structure_params(references=None) == []
    with pytest.raises(ValueError, match="references='every' is not allowed"):
        statsuite.structure_params(references="every")
    with pytest.raises(ValueError, match="detail='some' is not allowed"):
        statsuite.structure_params(detail="some")


def test_availability_params() -> None:
    """This function checks that mode, references and the period range are checked and sent."""
    assert statsuite.availability_params() == []
    assert statsuite.availability_params(
        mode="available", references="all", start="2020", end="2024-06"
    ) == [
        ("mode", "available"),
        ("references", "all"),
        ("startPeriod", "2020"),
        ("endPeriod", "2024-06"),
    ]
    with pytest.raises(ValueError, match="mode='loose' is not allowed"):
        statsuite.availability_params(mode="loose")
    with pytest.raises(ValueError, match="references='parents' is not allowed"):
        statsuite.availability_params(references="parents")


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
def test_no_data() -> None:
    """This function checks that only the 404 NoRecordsFound means "nothing matched"."""
    assert statsuite.no_data(404, "NoRecordsFound")
    assert statsuite.no_data(404, b"\xef\xbb\xbfNoRecordsFound\r\n")
    assert not statsuite.no_data(
        404, "Could not find Dataflow and/or DSD related with this data request"
    )
    assert not statsuite.no_data(500, "NoRecordsFound")


def test_too_large() -> None:
    """This function checks that a 413 is a query too large."""
    assert statsuite.too_large(413)
    assert not statsuite.too_large(404)


def test_error_text_reads_unclosed_titles_in_linear_time() -> None:
    """This function checks that a page of unclosed <title> tags is read at once, and a real title still is."""
    started = time.perf_counter()
    assert statsuite.error_text("<title>" * 200_000, "Bad Gateway") == (
        "Bad Gateway (an HTML error page)"
    )
    assert time.perf_counter() - started < 2
    page = '<html><head><TITLE lang="en">\n 503 Service\n Unavailable </TITLE>'
    assert statsuite.error_text(page) == "503 Service Unavailable"


def test_error_text_plain() -> None:
    """This function checks that plain text is kept on one line, cut to 300 characters."""
    assert statsuite.error_text("Not enough key values\n in query ") == (
        "Not enough key values in query"
    )
    assert len(statsuite.error_text("x" * 500)) == 300
    assert statsuite.error_text("", "Bad Request") == "Bad Request"
    assert statsuite.error_text(b"  ") == "no details"


def test_error_text_json() -> None:
    """This function checks that a gateway's JSON message is read and other JSON is kept as text."""
    assert statsuite.error_text('{"message": "Endpoint request timed out"}') == (
        "Endpoint request timed out"
    )
    assert statsuite.error_text('{"error": 1}') == '{"error": 1}'
    assert statsuite.error_text("{not json") == "{not json"


def test_error_text_of_an_sdmx_error_message() -> None:
    """This function checks that a standard SDMX error message gives its text, in XML and in JSON."""
    xml = (
        '<mes:Error xmlns:mes="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"'
        ' xmlns:com="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common">'
        '<mes:ErrorMessage code="100"><com:Text>No results found</com:Text></mes:ErrorMessage></mes:Error>'
    )
    assert statsuite.error_text(xml) == "No results found (code 100)"
    french = '<com:Text xml:lang="fr">Rien</com:Text><com:Text xml:lang="en">'
    both = xml.replace("<com:Text>", french)
    assert statsuite.error_text(both) == "No results found (code 100)"
    body = '{"errors": [{"code": 500, "title": "Internal server error"}]}'
    assert statsuite.error_text(body) == "Internal server error (code 500)"
    with pytest.raises(
        sdmx.SDMXError, match=r"with HTTP 404: No results found \(code 100\)\.$"
    ):
        statsuite.answer_text(404, xml, what="data/x")


def test_error_text_html() -> None:
    """This function checks that an HTML page gives its title, or says it was one."""
    page = "<html><head><title>404 - File &amp; dir</title></head><body>x</body>"
    assert statsuite.error_text(page) == "404 - File & dir"
    assert statsuite.error_text("<html><body>x</body></html>", "Forbidden") == (
        "Forbidden (an HTML error page)"
    )
    assert statsuite.error_text("<p>x</p>") == "error (an HTML error page)"


def test_answer_text_ok() -> None:
    """This function checks that a success returns the body without a byte-order mark."""
    assert statsuite.answer_text(200, b"\xef\xbb\xbfa,b\n", what="data/x") == "a,b\n"
    assert statsuite.answer_text(200, "﻿a,b", what="data/x") == "a,b"


def test_answer_text_no_data() -> None:
    """This function checks that no data is "" with missing_ok and an error without it."""
    assert not statsuite.answer_text(404, "NoRecordsFound", what="d", missing_ok=True)
    with pytest.raises(sdmx.SDMXError, match=r"^The service answered d with HTTP 404"):
        statsuite.answer_text(404, "NoRecordsFound", what="d")


def test_answer_text_error_class_and_source() -> None:
    """This function checks that the caller's class and service name are used."""
    with pytest.raises(
        _ServiceError,
        match=r"^The ABC answered data/AG,DF_X,/all with HTTP 404: Could not find\.$",
    ):
        statsuite.answer_text(
            404,
            "Could not find",
            what="data/AG,DF_X,/all",
            missing_ok=True,
            source="the ABC",
            error=_ServiceError,
        )


def test_answer_text_too_large() -> None:
    """This function checks that a 413 adds advice on narrowing the query, without a doubled stop."""
    body = "The page was not displayed because the request entity is too large."
    with pytest.raises(sdmx.SDMXError) as info:
        statsuite.answer_text(413, body, what="data/x")
    assert str(info.value) == (
        "The service answered data/x with HTTP 413: The page was not displayed "
        "because the request entity is too large. The query is too large for "
        "the service: narrow the key or the period, or fetch it in parts. Some "
        "services also refuse firstNObservations and lastNObservations on "
        "their largest dataflows."
    )


# --------------------------------------------------------------------------- #
# Actual constraints
# --------------------------------------------------------------------------- #
def _constraint(cid: str, start: str | None, end: str | None = None) -> dict[str, Any]:
    """
    This function builds an actual content constraint as SDMX-JSON writes it.

    Args:
        cid (str): Its id.
        start (str | None): Its ``validFrom``.
        end (str | None): Its ``validTo``.

    Returns:
        dict[str, Any]: The constraint.
    """
    item: dict[str, Any] = {"id": cid, "type": "Actual"}
    if start is not None:
        item["validFrom"] = start
    if end is not None:
        item["validTo"] = end
    return item


_NOW = pd.Timestamp("2026-06-01T00:00:00Z")


def test_current_constraint_in_force() -> None:
    """This function checks that the constraint that has started and not ended wins over a replaced one."""
    data = {
        "contentConstraints": [
            {"id": "CR_ALLOWED", "type": "Allowed"},
            _constraint("CR_A_DF", "2026-01-01T00:00:00Z", "2026-05-01T00:00:00Z"),
            _constraint("CR_B_DF", "2026-05-01T00:00:00"),
        ]
    }
    found = statsuite.current_constraint_json(data, now=_NOW)
    assert found is not None
    assert found["id"] == "CR_B_DF"


def test_current_constraint_none_in_force() -> None:
    """This function checks that the one that started last is picked when none is in force, and none when there is no actual one."""
    data = {
        "dataConstraints": [
            _constraint("CR_A_DF", "2027-01-01T00:00:00Z"),
            {"id": "CR_B_DF", "role": "Actual", "validFrom": "2026-01-01",
             "validTo": "2026-02-01"},
            _constraint("CR_OLD", "2025-01-01", "2025-06-01"),
        ]
    }  # fmt: skip
    found = statsuite.current_constraint_json(data, now=_NOW)
    assert found is not None
    assert found["id"] == "CR_A_DF"
    data["dataConstraints"].pop(0)
    found = statsuite.current_constraint_json(data, now=_NOW)
    assert found is not None
    assert found["id"] == "CR_B_DF"
    assert statsuite.current_constraint_json({"contentConstraints": []}) is None


def test_current_constraint_undated_and_now() -> None:
    """This function checks that an undated or unreadable validFrom counts as earliest and that now defaults to now."""
    data = {
        "contentConstraints": [
            _constraint("CR_A_DF", None),
            _constraint("CR_B_DF", "not a time"),
        ]
    }
    found = statsuite.current_constraint_json(data)
    assert found is not None
    assert found["id"] == "CR_A_DF"
    late = {"contentConstraints": [_constraint("X", "2000-01-01", "NaT")]}
    assert (
        statsuite.current_constraint_json(late, now=_NOW)
        == late["contentConstraints"][0]
    )


def test_current_constraint_reads_with_sdmx() -> None:
    """This function checks that the picked constraint is what wrapkit.sdmx.availability_json reads."""
    text = json.dumps(
        {
            "data": {
                "contentConstraints": [
                    {
                        **_constraint("CR_A_DF", "2026-03-01T00:00:00Z"),
                        "annotations": [{"id": "obs_count", "title": "7"}],
                    }
                ]
            }
        }
    )
    found = statsuite.current_constraint_json(sdmx.parse_json(text), now=_NOW)
    assert found is not None
    assert sdmx.availability_json(found).observations == 7


def test_error_text_of_too_deep_json_is_the_text() -> None:
    """This function checks that JSON nested past the recursion limit is shown as text, not raised."""
    body = '{"a":' * 200_000
    assert statsuite.error_text(body) == body[:300]
