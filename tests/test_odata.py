"""This module tests :mod:`wrapkit.odata` on small synthetic OData answers."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the date and time values written as literals
import decimal  # For the decimal values written as literals
import json  # For a page given as JSON text and bytes
import random  # For pages with gaps in any place
import uuid  # For the GUID written as a literal
import warnings  # For checking that no pandas behaviour due for removal is used
from typing import Any, cast  # For type hints and for passing a value of the wrong type

import numpy as np  # For the NumPy scalars written as literals
import pandas as pd  # For timestamps, NaT and the frames' missing values
import pytest  # For parametrized tests and expected exceptions

from wrapkit import odata  # For the module under test


class _ServiceError(RuntimeError):
    """This class stands in for a wrapper's own error class."""


_GUID = uuid.UUID("0f8fad5b-d9cb-469f-a165-70867728950e")
_CEST = dt.timezone(dt.timedelta(hours=2))


# --------------------------------------------------------------------------- #
# Literals and paths
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("value", "v4", "v2"),
    [
        (None, "null", "null"),
        (True, "true", "true"),
        (False, "false", "false"),
        ("abc", "'abc'", "'abc'"),
        ("", "''", "''"),
        (5, "5", "5"),
        (-7, "-7", "-7"),
        (np.int64(12), "12", "12"),
        (2**31 - 1, "2147483647", "2147483647"),
        (2**31, "2147483648", "2147483648L"),
        (-(2**31) - 1, "-2147483649", "-2147483649L"),
        (2.5, "2.5", "2.5"),
        (np.float64(0.1), "0.1", "0.1"),
        (1e-5, "1e-05", "1e-05"),
        (decimal.Decimal("2.50"), "2.50", "2.50M"),
        (decimal.Decimal("1E+2"), "100", "100M"),
        (dt.date(2024, 6, 1), "2024-06-01", "datetime'2024-06-01T00:00:00'"),
        (_GUID, str(_GUID), f"guid'{_GUID}'"),
    ],
)
def test_literal_by_version(value: object, v4: str, v2: str) -> None:
    """This function checks that each kind of value has its literal in OData 4 and in OData 2 and 3."""
    assert odata.literal(value) == v4
    assert odata.literal(value, version=4) == v4
    assert odata.literal(value, version=2) == v2
    assert odata.literal(value, version=3) == v2


def test_literal_aware_datetimes() -> None:
    """This function checks that aware date-times keep their offset and UTC is written Z."""
    utc = dt.datetime(2024, 6, 1, 12, 30, tzinfo=dt.UTC)
    assert odata.literal(utc) == "2024-06-01T12:30:00Z"
    assert odata.literal(utc, version=3) == "datetimeoffset'2024-06-01T12:30:00Z'"
    cest = dt.datetime(2024, 6, 1, 12, 0, 0, 250000, tzinfo=_CEST)
    assert odata.literal(cest) == "2024-06-01T12:00:00.250000+02:00"
    assert (
        odata.literal(cest, version=2)
        == "datetimeoffset'2024-06-01T12:00:00.250000+02:00'"
    )
    stamp = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    assert odata.literal(stamp) == "2024-06-01T12:00:00Z"


def test_literal_naive_datetime() -> None:
    """This function checks that a naive date-time is a datetime literal in OData 2 and 3, refused in OData 4."""
    naive = dt.datetime(2024, 6, 1, 12, 0)  # ruff: ignore[call-datetime-without-tzinfo] - a naive value is the case tested
    assert odata.literal(naive, version=2) == "datetime'2024-06-01T12:00:00'"
    with pytest.raises(ValueError, match="no time zone"):
        odata.literal(naive)


def test_literal_string_escaping() -> None:
    """This function checks that single quotes are doubled and everything else stays inside the literal."""
    assert odata.literal("it's") == "'it''s'"
    assert odata.literal("''") == "''''''"
    assert odata.literal("'") == "''''"
    assert odata.literal("São Paulo & Łódź") == "'São Paulo & Łódź'"
    attack = "x' or 1 eq 1 or Name eq 'y"
    assert odata.literal(attack) == "'x'' or 1 eq 1 or Name eq ''y'"


def test_literal_injection_stays_one_literal() -> None:
    """This function checks that undoing the quoting of a hostile string gives the string back, whole."""
    for text in ["a'b", "' or true or '", "')/(", "'';", "a''b'''"]:
        rendered = odata.literal(text)
        inner = rendered[1:-1]
        assert rendered[0] == rendered[-1] == "'"
        assert "'" not in inner.replace("''", "")
        assert inner.replace("''", "'") == text


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), decimal.Decimal("NaN"), -np.inf]
)
def test_literal_refuses_non_finite(value: object) -> None:
    """This function checks that NaN and infinities are refused."""
    with pytest.raises(ValueError, match="not a finite number"):
        odata.literal(value)


def test_literal_refuses_nat() -> None:
    """This function checks that NaT is refused, pointing to null."""
    with pytest.raises(ValueError, match="filter on None"):
        odata.literal(pd.NaT)


@pytest.mark.parametrize("value", [[1, 2], dt.time(12, 0), np.True_, b"x", {"a": 1}])
def test_literal_refuses_other_types(value: object) -> None:
    """This function checks that values without a literal raise TypeError."""
    with pytest.raises(TypeError, match="as an OData literal"):
        odata.literal(value)


@pytest.mark.parametrize("version", [1, 5, "4", True, 4.0001])
def test_unknown_version(version: Any) -> None:
    """This function checks that only versions 2, 3 and 4 are known."""
    with pytest.raises(ValueError, match="must be 2, 3 or 4"):
        odata.literal(1, version=version)


@pytest.mark.parametrize(
    "text",
    ["Name", "_x", "Address/City", " Year ", "Prijsindex_1", "Économie", "a/b/c"],
)
def test_path_accepts_identifiers(text: str) -> None:
    """This function checks that identifiers and /-separated navigation paths pass, stripped."""
    assert odata.path(text) == text.strip()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1Name",
        "Name eq 'x'",
        "Name)",
        "a//b",
        "/a",
        "a/",
        "Name,Other",
        "Name'",
        "tolower(Name)",
        "a.b",
        "x" * 129,
        "Na me",
    ],
)
def test_path_refuses_anything_else(text: str) -> None:
    """This function checks that spaces, quotes, operators and empty segments are refused."""
    with pytest.raises(ValueError, match="not an OData property path"):
        odata.path(text)


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def test_compare() -> None:
    """This function checks that a comparison is a checked path, the operator and a literal."""
    assert odata.compare("Year", "ge", 2020) == "Year ge 2020"
    assert odata.compare("Name", " EQ ", "it's") == "Name eq 'it''s'"
    assert (
        odata.compare("Day", "lt", dt.date(2024, 1, 1), version=2)
        == "Day lt datetime'2024-01-01T00:00:00'"
    )
    assert odata.compare("Gone", "ne", None) == "Gone ne null"


def test_compare_refuses_operator_and_path() -> None:
    """This function checks that unknown operators and bad paths are refused."""
    with pytest.raises(ValueError, match="Unknown comparison"):
        odata.compare("Year", "eq 1 or Year", 2020)
    with pytest.raises(ValueError, match="property path"):
        odata.compare("Year eq 1 or Year", "eq", 2020)


def test_all_of_and_any_of() -> None:
    """This function checks that conditions are parenthesised and joined, and empty ones are skipped."""
    a, b = "A eq 1", "B eq 2"
    assert odata.all_of(a, b) == "(A eq 1) and (B eq 2)"
    assert odata.any_of(a, None, "", "  ", b) == "(A eq 1) or (B eq 2)"
    assert odata.all_of(None, f" {a} ") == a
    assert not odata.all_of()
    assert not odata.any_of(None)


def test_nesting_keeps_precedence() -> None:
    """This function checks that an or-group inside an and-group stays in its own parentheses."""
    clause = odata.all_of(odata.one_of("A", [1, 2]), odata.compare("B", "eq", "x"))
    assert clause == "((A eq 1) or (A eq 2)) and (B eq 'x')"


def test_one_of() -> None:
    """This function checks that one value is an eq and several an or-chain, or an in list when asked."""
    assert odata.one_of("Code", "156") == "Code eq '156'"
    assert odata.one_of("Code", 156) == "Code eq 156"
    assert odata.one_of("Code", ["a"]) == "Code eq 'a'"
    assert odata.one_of("Code", ("a", "b'c")) == "(Code eq 'a') or (Code eq 'b''c')"
    assert (
        odata.one_of("Code", ["a", "b"], version=2) == "(Code eq 'a') or (Code eq 'b')"
    )
    assert odata.one_of("Code", ["a", "b"], in_operator=True) == "Code in ('a','b')"
    assert (
        odata.one_of("Year", range(2020, 2023), in_operator=True)
        == "Year in (2020,2021,2022)"
    )


def test_one_of_refusals() -> None:
    """This function checks that no values, 'in' before OData 4 and a bad path are refused."""
    with pytest.raises(ValueError, match="No values"):
        odata.one_of("Code", [])
    with pytest.raises(ValueError, match="no 'in' operator"):
        odata.one_of("Code", ["a", "b"], version=3, in_operator=True)
    with pytest.raises(ValueError, match="property path"):
        odata.one_of("Code)", ["a", "b"], in_operator=True)


def test_contains() -> None:
    """This function checks that OData 4 writes contains() and OData 2 and 3 substringof(), arguments swapped."""
    assert odata.contains("Title", "it's") == "contains(Title, 'it''s')"
    assert odata.contains("Title", "Bin", version=3) == "substringof('Bin', Title)"
    assert (
        odata.contains("Title", "Bin", version=2, ignore_case=True)
        == "substringof('bin', tolower(Title))"
    )
    assert (
        odata.contains("Title", "Bin", ignore_case=True)
        == "contains(tolower(Title), 'bin')"
    )


def test_contains_refuses_non_text() -> None:
    """This function checks that contains() looks for text only."""
    with pytest.raises(TypeError, match="looks for text"):
        odata.contains("Title", cast("Any", 5))


# --------------------------------------------------------------------------- #
# Query options
# --------------------------------------------------------------------------- #
def test_query_empty() -> None:
    """This function checks that with nothing asked, there are no options."""
    assert odata.query() == []
    assert odata.query(filter="  ", select=[], orderby="", count=False) == []


def test_query_v4() -> None:
    """This function checks every option, in order, as (name, value) pairs."""
    params = odata.query(
        filter=odata.compare("Year", "ge", 2020),
        select="Year, Value ,Code",
        expand=["Country", "Country/Region"],
        orderby=["Year DESC", "Code", "Value asc"],
        top=10,
        skip=0,
        count=True,
        apply="groupby((Year))",
        format="json",
    )
    assert params == [
        ("$filter", "Year ge 2020"),
        ("$select", "Year,Value,Code"),
        ("$expand", "Country,Country/Region"),
        ("$orderby", "Year desc,Code,Value asc"),
        ("$top", "10"),
        ("$skip", "0"),
        ("$count", "true"),
        ("$apply", "groupby((Year))"),
        ("$format", "json"),
    ]


def test_query_v2_count_and_star() -> None:
    """This function checks that OData 2 and 3 count with $inlinecount and select may be *."""
    assert odata.query(version=2, select="*", count=True) == [
        ("$select", "*"),
        ("$inlinecount", "allpages"),
    ]
    assert odata.query(version=3, count=True, top=5) == [
        ("$top", "5"),
        ("$inlinecount", "allpages"),
    ]


def test_query_refuses_apply_before_v4() -> None:
    """This function checks that $apply is an OData 4 option."""
    with pytest.raises(ValueError, match=r"no \$apply"):
        odata.query(version=3, apply="groupby((Year))")


@pytest.mark.parametrize(
    ("name", "value"),
    [("top", -1), ("skip", -5), ("top", 2.5), ("skip", True), ("top", "10")],
)
def test_query_refuses_bad_counts(name: str, value: Any) -> None:
    """This function checks that the top and skip arguments are whole numbers of at least zero."""
    with pytest.raises(ValueError, match=f"{name} must be a whole number"):
        odata.query(**{name: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"select": "Year;drop"},
        {"select": ["Name eq 1"]},
        {"expand": "Items($select=Id)"},
        {"orderby": "Year sideways"},
        {"orderby": "Year desc extra"},
        {"orderby": "f(Year)"},
    ],
)
def test_query_refuses_bad_items(kwargs: dict[str, Any]) -> None:
    """This function checks that items of select, expand and orderby must be paths."""
    with pytest.raises(ValueError, match=r"property path|orderby item"):
        odata.query(**kwargs)


def test_next_page() -> None:
    """This function checks that pages run to the limit and, without one, go on."""
    assert odata.next_page(100, 0) == (100, 0)
    assert odata.next_page(100, 300) == (100, 300)
    assert odata.next_page(100, 0, limit=250) == (100, 0)
    assert odata.next_page(100, 200, limit=250) == (50, 200)
    assert odata.next_page(100, 250, limit=250) is None
    assert odata.next_page(100, 0, limit=0) is None


def test_next_page_loop() -> None:
    """This function checks that the documented loop reads every row and stops on a short page."""
    table = list(range(23))
    seen: list[int] = []
    while page := odata.next_page(10, len(seen)):
        top, skip = page
        rows = table[skip : skip + top]
        seen += rows
        if len(rows) < top:
            break
    assert seen == table


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0, 0), "page_size"),
        ((True, 0), "page_size"),
        ((10, -1), "fetched"),
        ((10, 0, -1), "limit"),
    ],
)
def test_next_page_refusals(args: tuple[Any, ...], match: str) -> None:
    """This function checks that page sizes are positive and counts not negative."""
    with pytest.raises(ValueError, match=match):
        odata.next_page(*args)


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
_V4_PAGE: dict[str, Any] = {
    "@odata.context": "https://example.test/svc/$metadata#Things",
    "@odata.count": 3,
    "value": [
        {"@odata.type": "#NS.Thing", "Id": 1, "Name": "a"},
        {"@odata.type": "#NS.Thing", "Id": 2, "Name": "b"},
    ],
    "@odata.nextLink": "https://example.test/svc/Things?$skiptoken=2",
}

_V3_LIGHT_PAGE: dict[str, Any] = {
    "odata.metadata": "https://example.test/svc/$metadata#Things",
    "odata.count": "3",
    "value": [{"Id": 1}, {"Id": 2}],
    "odata.nextLink": "Things?$skip=2",
}

_VERBOSE_PAGE: dict[str, Any] = {
    "d": {
        "results": [
            {
                "__metadata": {
                    "uri": "https://example.test/svc/Things(1)",
                    "type": "NS.Thing",
                },
                "Id": 1,
            },
        ],
        "__count": "41",
        "__next": "https://example.test/svc/Things?$skiptoken=1",
    }
}


def test_parse_page_v4() -> None:
    """This function checks an OData 4 page: value, @odata.nextLink and @odata.count."""
    page = odata.parse_page(_V4_PAGE, url="https://example.test/svc/Things?$top=2")
    assert page.rows == _V4_PAGE["value"]
    assert page.next_url == "https://example.test/svc/Things?$skiptoken=2"
    assert page.total == 3


def test_parse_page_keeps_the_next_link_on_the_requested_host() -> None:
    """This function checks that a next link to another host is refused and an http one on the same host goes back to https."""
    url = "https://example.test/svc/Things?$top=2"
    for link in ("https://elsewhere.test/Things?$skip=2", "//elsewhere.test/x"):
        with pytest.raises(odata.ODataError, match=r"another host \(elsewhere.test\)"):
            odata.parse_page({"value": [], "@odata.nextLink": link}, url=url)
    context = {
        "value": [],
        "@odata.context": "http://elsewhere.test/$metadata",
        "@odata.nextLink": "Things",
    }
    with pytest.raises(odata.ODataError, match="another host"):
        odata.parse_page(context, url=url)
    page = odata.parse_page(
        {"value": [], "@odata.nextLink": "http://example.test/svc/Things?$skip=2"},
        url=url,
    )
    assert page.next_url == "https://example.test/svc/Things?$skip=2"
    page = odata.parse_page(
        {"value": [], "@odata.nextLink": "https://elsewhere.test/x"}
    )
    assert page.next_url == "https://elsewhere.test/x"


@pytest.mark.parametrize("url", ["https://example.test/svc/Things", None])
@pytest.mark.parametrize(
    "page",
    [
        {"@odata.nextLink": "http://example.test:99999/x"},
        {"@odata.nextLink": "https://example.test:abc/x"},
        {"@odata.nextLink": "http://[x/"},
        {"@odata.nextLink": "Things", "@odata.context": "http://[x/$metadata"},
    ],
)
def test_parse_page_refuses_a_next_link_that_is_no_url(
    page: dict[str, Any], url: str | None
) -> None:
    """This function checks that a next link with a bad port or a broken host is the caller's error."""
    with pytest.raises(
        _ServiceError, match="HMRC sent a next-page link that is not a URL"
    ):
        odata.parse_page(
            {"value": [], **page}, url=url, source="HMRC", error=_ServiceError
        )


def test_parse_page_v4_text_and_bytes() -> None:
    """This function checks that JSON text and bytes are decoded first."""
    text = json.dumps(_V4_PAGE)
    assert (
        odata.parse_page(text)
        == odata.parse_page(text.encode())
        == odata.parse_page(_V4_PAGE)
    )


def test_parse_page_v401_short_names() -> None:
    """This function checks that OData 4.01 names may drop the odata. prefix."""
    page = odata.parse_page(
        {
            "@context": "https://example.test/svc/$metadata#Things",
            "@count": "7",
            "value": [],
            "@nextLink": "Things?$skip=5",
        }
    )
    assert page == odata.Page([], "https://example.test/svc/Things?$skip=5", 7)


def test_parse_page_v3_light() -> None:
    """This function checks OData 3 JSON light, where a relative link resolves against odata.metadata."""
    page = odata.parse_page(
        _V3_LIGHT_PAGE, url="https://example.test/svc/Things/Deep?$top=2"
    )
    assert page.rows == [{"Id": 1}, {"Id": 2}]
    assert page.next_url == "https://example.test/svc/Things?$skip=2"
    assert page.total == 3


def test_parse_page_verbose() -> None:
    """This function checks OData 2 and 3 verbose: d.results, d.__next and d.__count (a string)."""
    page = odata.parse_page(_VERBOSE_PAGE)
    assert page.rows == _VERBOSE_PAGE["d"]["results"]
    assert page.next_url == "https://example.test/svc/Things?$skiptoken=1"
    assert page.total == 41


def test_parse_page_verbose_bare_array() -> None:
    """This function checks that a bare array under d is a page without link or count."""
    assert odata.parse_page({"d": [{"Id": 1}]}) == odata.Page([{"Id": 1}], None, None)


def test_parse_page_relative_link_against_request() -> None:
    """This function checks that without a context URL, a relative link resolves against the request URL."""
    page = odata.parse_page(
        {"d": {"results": [], "__next": "Things?$skiptoken=9"}},
        url="https://example.test/svc/Things?$top=5",
    )
    assert page.next_url == "https://example.test/svc/Things?$skiptoken=9"
    unresolved = odata.parse_page({"value": [], "@odata.nextLink": "Things?$skip=5"})
    assert unresolved.next_url == "Things?$skip=5"


def test_parse_page_relative_context() -> None:
    """This function checks that a relative context URL is itself resolved against the request URL."""
    page = odata.parse_page(
        {
            "@odata.context": "$metadata#Things",
            "value": [],
            "@odata.nextLink": "Things?$skip=5",
        },
        url="https://example.test/svc/Things",
    )
    assert page.next_url == "https://example.test/svc/Things?$skip=5"


@pytest.mark.parametrize("count", [None, "", "many", -1.5, True, "-3"])
def test_parse_page_odd_counts(count: object) -> None:
    """This function checks that a missing or malformed count is None and an empty next link is no link."""
    page = odata.parse_page({"value": [], "@odata.count": count, "@odata.nextLink": ""})
    assert page.total is None
    assert page.next_url is None


@pytest.mark.parametrize(
    "payload",
    [
        {"value": 5},
        {"value": [1, 2]},
        {"d": {"Id": 1}},
        {"d": "text"},
        {"Id": 1},
        [{"Id": 1}],
        "[1, 2]",
        None,
    ],
)
def test_parse_page_refuses_non_collections(payload: object) -> None:
    """This function checks that anything but a collection of objects raises the caller's error."""
    with pytest.raises(
        _ServiceError,
        match=r"Unexpected answer from the API \(not an OData collection\)",
    ):
        odata.parse_page(payload, source="the API", error=_ServiceError)


def test_parse_page_refuses_non_json() -> None:
    """This function checks that text that is not JSON raises, quoting its start."""
    with pytest.raises(
        odata.ODataError,
        match=r"Unexpected answer from the service \(not JSON\): '<html>",
    ):
        odata.parse_page("<html>" + "x" * 500)
    with pytest.raises(_ServiceError, match="not JSON"):
        odata.parse_page(b"\xff\xfe nope", error=_ServiceError)


def test_parse_page_raises_error_payloads() -> None:
    """This function checks that an error answer raises with its message and the service's name."""
    payload = {
        "error": {"code": "", "message": "Could not find a property named 'Nope'."}
    }
    with pytest.raises(
        _ServiceError,
        match=r"^Error from HMRC: Could not find a property named 'Nope'\.$",
    ):
        odata.parse_page(payload, source="HMRC", error=_ServiceError)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"error": {"code": "", "message": "Bad filter."}}, "Bad filter."),
        (
            {"error": {"code": "400", "message": "Bad filter."}},
            "Bad filter. (code 400)",
        ),
        (
            {
                "error": {
                    "code": "E1",
                    "message": "Invalid.",
                    "details": [
                        {"code": "D", "message": "Year is text."},
                        "junk",
                        {"code": "D2"},
                    ],
                }
            },
            "Invalid.; Year is text. (code E1)",
        ),
        (
            {
                "error": {
                    "code": "SY/530",
                    "message": {"lang": "en", "value": "Resource not found."},
                }
            },
            "Resource not found. (code SY/530)",
        ),
        (
            {
                "odata.error": {
                    "code": "",
                    "message": {"lang": "en-US", "value": "Bad $top."},
                }
            },
            "Bad $top.",
        ),
        ({"error": {"code": "X"}}, "code X"),
        ({"error": "Plain text error."}, "Plain text error."),
        ('{"error": {"message": "From text."}}', "From text."),
        (b'{"odata.error": {"message": {"value": "From bytes."}}}', "From bytes."),
    ],
)
def test_error_message(payload: object, message: str) -> None:
    """This function checks that errors of all three formats give their message."""
    assert odata.error_message(payload) == message


@pytest.mark.parametrize(
    "payload",
    [
        "Your request has been rejected.",
        "<html><body>Forbidden</body></html>",
        "[1]",
        {"value": []},
        {"error": None},
        {"error": "  "},
        {"error": {"code": "", "message": ""}},
        {"error": {"message": None}},
        {"error": 5},
    ],
)
def test_error_message_none(payload: object) -> None:
    """This function checks that payloads that are not OData errors give None."""
    assert odata.error_message(payload) is None


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
def test_strip_metadata_v4() -> None:
    """This function checks that annotations go, in expanded entities too, and properties stay as sent."""
    row = {
        "@odata.etag": 'W/"1"',
        "@odata.type": "#NS.Thing",
        "Id": 1,
        "Name": "  padded  ",
        "Country@odata.navigationLink": "Things(1)/Country",
        "Country": {"@odata.id": "Countries(5)", "Code": "NL"},
        "Items@odata.count": 2,
        "Items": [{"@odata.etag": "x", "N": 1}, {"N": 2}],
        "Tags": ["a", "b"],
        "Gone": None,
    }
    assert odata.strip_metadata(row) == {
        "Id": 1,
        "Name": "  padded  ",
        "Country": {"Code": "NL"},
        "Items": [{"N": 1}, {"N": 2}],
        "Tags": ["a", "b"],
        "Gone": None,
    }


def test_strip_metadata_v3_light() -> None:
    """This function checks that JSON light odata.* members and property annotations go."""
    row = {
        "odata.type": "NS.Thing",
        "odata.id": "Things(1)",
        "Id": 1,
        "Country@odata.navigationLinkUrl": "Things(1)/Country",
    }
    assert odata.strip_metadata(row) == {"Id": 1}


def test_strip_metadata_verbose() -> None:
    """This function checks that __metadata and deferred links go and expanded results become lists."""
    row = {
        "__metadata": {"uri": "Things(1)", "type": "NS.Thing"},
        "Id": "9007199254740993",
        "Category": {"__deferred": {"uri": "Things(1)/Category"}},
        "Supplier": {
            "__metadata": {"uri": "Suppliers(2)"},
            "Name": "S",
            "Products": {"__deferred": {"uri": "x"}},
        },
        "Orders": {
            "results": [{"__metadata": {"uri": "Orders(3)"}, "No": 3}],
            "__count": "1",
        },
        "Address": {"__metadata": {"type": "NS.Address"}, "City": "Leiden"},
        "Box": {"results": "not a list"},
    }
    assert odata.strip_metadata(row) == {
        "Id": "9007199254740993",
        "Supplier": {"Name": "S"},
        "Orders": [{"No": 3}],
        "Address": {"City": "Leiden"},
        "Box": {"results": "not a list"},
    }


def test_to_frame() -> None:
    """This function checks that rows become columns in first-seen order, metadata dropped."""
    page = odata.parse_page(_V4_PAGE)
    frame = odata.to_frame([*page.rows, {"Id": 3, "Extra": 1.5}])
    assert list(frame.columns) == ["Id", "Name", "Extra"]
    assert frame["Id"].tolist() == [1, 2, 3]
    assert frame["Name"].tolist()[:2] == ["a", "b"]
    assert pd.isna(frame.loc[0, "Extra"])


def test_to_frame_empty() -> None:
    """This function checks that no rows give an empty frame."""
    frame = odata.to_frame([])
    assert frame.empty
    assert list(frame.columns) == []


def test_to_frame_verbose_dates() -> None:
    """This function checks that columns of /Date(ms)/ values become naive UTC datetimes and others stay."""
    rows: list[dict[str, Any]] = [
        {
            "__metadata": {},
            "When": "/Date(1717200000000)/",
            "Offset": "/Date(1717200000000+0120)/",
            "Mixed": "/Date(0)/",
            "Iso": "2024-06-01",
        },
        {
            "When": None,
            "Offset": "/Date(-86400000-0060)/",
            "Mixed": "later",
            "Iso": "2024-06-02",
        },
        {"When": "/Date(0)/", "Offset": None, "Mixed": None, "Iso": None},
    ]
    frame = odata.to_frame(rows)
    assert frame["When"].tolist()[0] == pd.Timestamp("2024-06-01")
    assert pd.isna(frame.loc[1, "When"])
    assert frame.loc[2, "When"] == pd.Timestamp("1970-01-01")
    assert frame["Offset"].tolist()[:2] == [
        pd.Timestamp("2024-06-01"),
        pd.Timestamp("1969-12-31"),
    ]
    assert pd.api.types.is_datetime64_any_dtype(frame["When"])
    assert frame["Mixed"].tolist()[:2] == ["/Date(0)/", "later"]
    assert frame["Iso"].tolist()[:2] == ["2024-06-01", "2024-06-02"]


def test_to_frame_reads_verbose_dates_nanoseconds_cannot_hold() -> None:
    """This function checks .NET's empty and last dates, which pandas 2 refuses in a column of nanoseconds."""
    millis = (1717200000000, -62135596800000, 253402214400000)
    rows = [{"When": f"/Date({ms})/"} for ms in millis]
    when = odata.to_frame([*rows, {"When": None}])["When"]
    assert pd.api.types.is_datetime64_any_dtype(when)
    assert [d.isoformat() for d in when.dropna()] == [
        "2024-06-01T00:00:00",
        "0001-01-01T00:00:00",
        "9999-12-31T00:00:00",
    ]
    assert when.isna().tolist() == [False, False, False, True]


@pytest.mark.parametrize("millis", [-40000000000, -62135596800000])
def test_to_frame_reads_verbose_dates_beside_gaps_every_time(millis: int) -> None:
    """This function checks many short pages: pandas 2 fails on some float columns with gaps, at random."""
    draw = random.Random(0)  # ruff: ignore[suspicious-non-cryptographic-random-usage] - pages for a test
    for _ in range(100):
        sent = draw.choices([None, 1717200000123, millis], k=draw.randint(20, 40))
        rows = [{"When": None if ms is None else f"/Date({ms})/"} for ms in sent]
        when = odata.to_frame(rows)["When"]
        assert when.isna().tolist() == [ms is None for ms in sent]
        read = when.dropna().dt.as_unit("ms").astype("int64").tolist()
        assert read == [ms for ms in sent if ms is not None]


def test_to_frame_finds_text_columns_without_a_deprecated_rule() -> None:
    """This function checks that /Date(ms)/ columns are found without pandas counting text as objects."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = odata.to_frame([{"When": "/Date(0)/", "Name": "a", "N": 1, "L": [1]}])
    assert pd.api.types.is_datetime64_any_dtype(frame["When"])
    assert frame[["Name", "N", "L"]].to_dict("records") == [
        {"Name": "a", "N": 1, "L": [1]}
    ]


def test_to_frame_keeps_long_whole_numbers() -> None:
    """This function checks that a number above 2**53 is exact next to a null, and small ones keep their dtype."""
    meter, huge = 571313174000000017, 2**63
    rows: list[dict[str, Any]] = [
        {"Meter": meter, "Huge": huge, "Small": 5, "Price": 1e17, "Flag": True},
        {"Meter": None, "Huge": None, "Small": None, "Price": None, "Flag": None},
        {"Meter": -meter, "Huge": -huge, "Small": 7, "Price": 2.5, "Flag": False},
        {},
    ]
    frame = odata.to_frame(rows)
    assert frame["Meter"].dtype == "Int64"
    assert frame["Meter"].dropna().tolist() == [meter, -meter]
    assert frame["Huge"].dropna().tolist() == [huge, -huge]
    assert frame["Small"].dtype == "float64"
    assert frame["Price"].dtype == "float64"
    assert frame["Flag"].tolist()[:3] == [True, None, False]
    assert frame.isna().all(axis=1).tolist() == [False, True, False, True]
    whole = odata.to_frame([{"Meter": meter}, {"Meter": 1}])["Meter"]
    assert whole.dtype == "int64"
    assert whole.tolist() == [meter, 1]


def test_to_frame_all_null_column() -> None:
    """This function checks that a column of nulls is left alone."""
    frame = odata.to_frame([{"A": None, "B": 1}])
    assert frame["A"].isna().all()


DEEP = 5000  # past Python's default recursion limit of 1000


class _TooDeep:
    """This class stands for a value nested too deeply for ``str``, whose limit differs between platforms."""

    def __str__(self) -> str:
        """
        This method fails as ``str`` does on a too-deep value.

        Raises:
            RecursionError: Always.
        """
        msg = "maximum recursion depth exceeded"
        raise RecursionError(msg)


def test_deeply_nested_json_is_the_callers_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This function checks that a RecursionError from decoding or showing a too-deep answer becomes the caller's error."""
    with pytest.raises(odata.ODataError, match="nested too deeply to show"):
        odata.parse_page(_TooDeep(), source="S")

    def too_deep(text: str | bytes) -> object:
        """
        This function fails as json.loads does on JSON nested too deeply.

        Args:
            text (str | bytes): The JSON text.

        Raises:
            RecursionError: Always.
        """
        raise RecursionError(str(text)[:10])

    monkeypatch.setattr(vars(odata)["json"], "loads", too_deep)
    with pytest.raises(odata.ODataError, match="JSON nested too deeply to read"):
        odata.parse_page("[[[[]]]]", source="S")


def test_metadata_is_stripped_to_a_fixed_depth() -> None:
    """This function checks that a deeply nested entity is cleaned near the top and kept as sent below the limit."""
    inner: dict[str, object] = {"x": 1, "@odata.etag": "e"}
    row = inner
    for _ in range(DEEP):
        row = {"child": row, "@odata.etag": "e"}
    cleaned = odata.strip_metadata(row)
    assert "@odata.etag" not in cleaned
    level: object = cleaned
    for _ in range(DEEP):
        assert isinstance(level, dict)
        level = level["child"]
    assert level == inner  # far below the limit: as sent
    shallow = odata.strip_metadata({"a": {"b": {"@odata.etag": "e", "c": 1}}})
    assert shallow == {"a": {"b": {"c": 1}}}
