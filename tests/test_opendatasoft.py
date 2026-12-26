"""This module tests :mod:`wrapkit.opendatasoft` on small synthetic Explore API answers."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the dates written as literals and range bounds
from fractions import Fraction  # For a rational number written as a literal
from typing import Any  # For type hints of the synthetic answers and wrong-typed values

import numpy as np  # For the NumPy scalars and infinity written as literals
import pandas as pd  # For timestamps, NaT and the frames' missing values
import pytest  # For parametrized tests and expected exceptions

from wrapkit import opendatasoft as ods  # For the module under test

_BASE = "https://data.example.org"
_ROOT = "https://data.example.org/api/explore/v2.1"


class _ServiceError(RuntimeError):
    """This class stands in for a wrapper's own error class."""


# --------------------------------------------------------------------------- #
# Answers, in the shapes the Explore API v2.1 reference documents
# --------------------------------------------------------------------------- #
def _records(*rows: dict[str, Any], total: int | None = None) -> dict[str, Any]:
    """This function returns a records page holding ``rows``."""
    return {"total_count": len(rows) if total is None else total, "results": list(rows)}


_ROWS = (
    {
        "day": "2024-01-01",
        "stamp": "2024-01-01T00:00:00+01:00",
        "load": 51234,
        "price": 87.5,
        "open": True,
        "region": "North",
        "point": {"lat": 48.1, "lon": 2.3},
    },
    {
        "day": None,
        "stamp": "2024-01-01T00:15:00+00:00",
        "load": None,
        "price": None,
        "open": None,
        "region": "L'Est",
        "point": None,
    },
)

_TYPES = {
    "day": "date",
    "stamp": "datetime",
    "load": "int",
    "price": "double",
    "open": "boolean",
    "region": "text",
    "point": "geo_point_2d",
    "absent": "int",
}

_DATASET = {
    "dataset_id": "power-demand",
    "dataset_uid": "da_000001",
    "has_records": True,
    "data_visible": True,
    "features": ["timeserie"],
    "fields": [
        {
            "name": "day",
            "label": "Day",
            "type": "date",
            "annotations": {},
            "description": None,
        },
        {
            "name": "load",
            "label": "Load (MW)",
            "type": "int",
            "annotations": {},
            "description": None,
        },
        {
            "name": "region",
            "label": "Region",
            "type": "text",
            "annotations": {"facet": []},
            "description": None,
        },
    ],
    "metas": {
        "default": {
            "title": "Power demand",
            "records_count": 1200,
            "modified": "2024-06-01T10:00:00+02:00",
            "data_processed": "2024-06-01T08:00:00+00:00",
            "metadata_processed": None,
            "publisher": "A grid operator",
            "keyword": ["power", "demand"],
        },
        "dcat": {"created": "2020-01-01"},
    },
}


# --------------------------------------------------------------------------- #
# URLs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "base",
    [_BASE, _BASE + "/", _ROOT, _ROOT + "/"],
)
def test_api_root_appends_the_api_path_once(base: str) -> None:
    """This function checks that a portal address gets /api/explore/v2.1, which is not doubled."""
    assert ods.api_root(base) == _ROOT


@pytest.mark.parametrize(
    "base",
    [
        "data.example.org",
        "ftp://data.example.org",
        "https://",
        f"{_BASE}?apikey=x",
        f"{_BASE}#top",
    ],
)
def test_api_root_rejects_other_addresses(base: str) -> None:
    """This function checks that only an http(s) address without query or fragment is a portal address."""
    with pytest.raises(ValueError, match="is not a portal address"):
        ods.api_root(base)


def test_endpoint_urls() -> None:
    """This function checks that the catalog, dataset, records and exports URLs hang off the API root."""
    assert ods.catalog_url(_BASE) == f"{_ROOT}/catalog/datasets"
    assert (
        ods.dataset_url(_BASE, "power-demand")
        == f"{_ROOT}/catalog/datasets/power-demand"
    )
    assert (
        ods.records_url(_BASE, "power_demand.v2")
        == f"{_ROOT}/catalog/datasets/power_demand.v2/records"
    )
    assert (
        ods.export_url(_BASE, "power-demand")
        == f"{_ROOT}/catalog/datasets/power-demand/exports/json"
    )
    assert ods.export_url(_BASE, "power-demand", "parquet").endswith("/exports/parquet")


def test_dataset_url_accepts_a_federated_id() -> None:
    """This function checks that a dataset federated from another portal, with an @domain suffix, is accepted."""
    assert ods.dataset_url(_BASE, "prices@public").endswith("/datasets/prices@public")


@pytest.mark.parametrize(
    "dataset_id", ["", "a/b", "../x", "a b", "a?b", ".hidden", "a@", "ds\n", 12]
)
def test_dataset_ids_are_checked(dataset_id: Any) -> None:
    """This function checks that anything that could change the URL path is not a dataset id."""
    with pytest.raises(ValueError, match="is not a dataset id"):
        ods.records_url(_BASE, dataset_id)


def test_export_url_rejects_an_unknown_format() -> None:
    """This function checks that a format must be one the exports endpoint documents."""
    assert "parquet" in ods.EXPORT_FORMATS
    with pytest.raises(
        ValueError, match=r"Unknown export format 'jsn'; use one of csv, fgb"
    ):
        ods.export_url(_BASE, "power-demand", "jsn")


# --------------------------------------------------------------------------- #
# ODSQL
# --------------------------------------------------------------------------- #
def test_field_back_quotes_a_name() -> None:
    """This function checks that names, even keywords or digits only, come back in back quotes."""
    assert ods.field("date") == "`date`"
    assert ods.field("12") == "`12`"
    assert ods.field("Prix_SP95") == "`Prix_SP95`"


@pytest.mark.parametrize(
    "name", ["", "a b", "a`b", "a-b", "a.b", "é", "x) OR (1", "date\n", None]
)
def test_field_rejects_what_is_not_a_field_name(name: Any) -> None:
    """This function checks that a back quote or any other character outside [A-Za-z0-9_] is refused."""
    with pytest.raises(ValueError, match="is not a field name"):
        ods.field(name)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Paris", '"Paris"'),
        ("", '""'),
        ("L'Isle", '"L\'Isle"'),
        ('say "hi"', '"say \\"hi\\""'),
        ("C:\\temp", '"C:\\\\temp"'),
        ("ends with \\", '"ends with \\\\"'),
        ('\\" OR 1=1 --', '"\\\\\\" OR 1=1 --"'),
        ("Besançon", '"Besançon"'),
    ],
)
def test_literal_quotes_strings(value: str, expected: str) -> None:
    """This function checks that backslashes and double quotes get a backslash and single quotes need none."""
    assert ods.literal(value) == expected


def _read_string(text: str) -> tuple[str, str]:
    """This function reads one double-quoted ODSQL string (backslash escapes) and returns it and the rest."""
    assert text[0] == '"'
    out, i = [], 1
    while text[i] != '"':
        if text[i] == "\\":
            i += 1
        out.append(text[i])
        i += 1
    return "".join(out), text[i + 1 :]


@pytest.mark.parametrize(
    "value", ['a\\"b', '\\\\"', '" OR "1"="1', "x\\", "\\'", "plain"]
)
def test_a_quoted_string_reads_back_whole(value: str) -> None:
    """This function checks that the literal, read as ODSQL reads it, ends where it should and gives the value back."""
    clause = ods.literal(value) + " AND `x` = 1"
    assert _read_string(clause) == (value, " AND `x` = 1")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "null"),
        (True, "true"),
        (False, "false"),
        (0, "0"),
        (-42, "-42"),
        (np.int64(7), "7"),
        (1.5, "1.5"),
        (1e-05, "0.00001"),
        (1e20, "100000000000000000000"),
        (np.float64(2.25), "2.25"),
        (Fraction(1, 4), "0.25"),
        (dt.date(2024, 1, 31), "date'2024-01-31'"),
        (dt.datetime.fromisoformat("2024-01-31T06:30"), "date'2024-01-31T06:30:00'"),
        (
            dt.datetime(2024, 1, 31, 6, 30, tzinfo=dt.UTC),
            "date'2024-01-31T06:30:00+00:00'",
        ),
        (
            pd.Timestamp("2024-01-31 06:30", tz="Europe/Paris"),
            "date'2024-01-31T06:30:00+01:00'",
        ),
    ],
)
def test_literal_writes_other_values(value: object, expected: str) -> None:
    """This function checks that numbers are written in plain notation, booleans and null as keywords, dates as date'...'."""
    assert ods.literal(value) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -np.inf, pd.NaT])
def test_literal_rejects_missing_or_infinite_values(value: object) -> None:
    """This function checks that NaN, infinities and NaT have no ODSQL literal."""
    with pytest.raises(ValueError, match="is not a"):
        ods.literal(value)


@pytest.mark.parametrize("value", [b"bytes", ["a"], object()])
def test_literal_rejects_other_types(value: object) -> None:
    """This function checks that anything else is refused rather than written with str()."""
    with pytest.raises(TypeError, match="as an ODSQL literal"):
        ods.literal(value)


def test_date_range_with_both_bounds() -> None:
    """This function checks that both bounds give a half-open range in parentheses."""
    assert ods.date_range("date", dt.date(2024, 1, 1), "2024-02-01") == (
        "(`date` >= date'2024-01-01' AND `date` < date'2024-02-01')"
    )


def test_date_range_with_one_bound() -> None:
    """This function checks that one bound gives one comparison and text with a time reads as a datetime."""
    assert (
        ods.date_range("stamp", start="2024-01-01T06:00+01:00")
        == "`stamp` >= date'2024-01-01T06:00:00+01:00'"
    )
    assert ods.date_range("stamp", end=dt.datetime(2024, 1, 1, tzinfo=dt.UTC)) == (
        "`stamp` < date'2024-01-01T00:00:00+00:00'"
    )


def test_date_range_rejects_bad_bounds() -> None:
    """This function checks that no bound, a bound that is not ISO 8601, or a bad field name is refused."""
    with pytest.raises(ValueError, match="Give start, end or both"):
        ods.date_range("date")
    with pytest.raises(ValueError, match='end="2024-01-01\' OR" is not an ISO 8601'):
        ods.date_range("date", end="2024-01-01' OR")
    with pytest.raises(ValueError, match="is not a field name"):
        ods.date_range("date desc", start="2024-01-01")


# --------------------------------------------------------------------------- #
# Query parameters
# --------------------------------------------------------------------------- #
def test_records_params_in_order() -> None:
    """This function checks that the parameters come as clauses, then paging, then facets, language and time zone."""
    query = ods.Query(
        select="`day`, `load`",
        where=["`load` > 0", ods.date_range("day", "2024-01-01")],
        group_by="`day`",
        order_by="`day` desc",
        refine={"region": "North", "year": 2024},
        exclude=[("region", "West"), ("region", "East")],
        lang="en",
        timezone="Europe/Paris",
    )
    assert ods.records_params(query, limit=100, offset=200) == [
        ("select", "`day`, `load`"),
        ("where", "`load` > 0"),
        ("where", "`day` >= date'2024-01-01'"),
        ("group_by", "`day`"),
        ("order_by", "`day` desc"),
        ("limit", "100"),
        ("offset", "200"),
        ("refine", "region:North"),
        ("refine", "year:2024"),
        ("exclude", "region:West"),
        ("exclude", "region:East"),
        ("lang", "en"),
        ("timezone", "Europe/Paris"),
    ]


def test_records_params_default_to_nothing() -> None:
    """This function checks that without a query or paging, no parameter is sent."""
    assert ods.records_params() == []
    assert ods.records_params(ods.Query(where="`a` = 1"), limit=0) == [
        ("where", "`a` = 1"),
        ("limit", "0"),
    ]


def test_records_params_window_edges() -> None:
    """This function checks that a page may end exactly at the window, not past it."""
    assert ods.records_params(limit=100, offset=9900)[-1] == ("offset", "9900")
    assert ods.records_params(offset=9990) == [("offset", "9990")]
    with pytest.raises(
        ValueError,
        match=r"offset \+ limit = 10001 passes .* window of 10000; use the exports",
    ):
        ods.records_params(limit=100, offset=9901)
    with pytest.raises(ValueError, match=r"offset \+ limit = 10001"):
        ods.records_params(offset=9991)


@pytest.mark.parametrize(("limit", "offset"), [(101, None), (-1, None), (10, -1)])
def test_records_params_reject_out_of_range_paging(
    limit: int, offset: int | None
) -> None:
    """This function checks that the records endpoint takes 0 to 100 records from a non-negative offset."""
    with pytest.raises(ValueError, match=r"out of range|negative"):
        ods.records_params(limit=limit, offset=offset)


def test_records_params_with_group_by_use_the_wider_limits() -> None:
    """This function checks that with a group_by, a page and the window both go up to 20000."""
    grouped = ods.Query(select="count(*) as n", group_by="`region`")
    assert ods.records_params(grouped, limit=20000)[-1] == ("limit", "20000")
    with pytest.raises(ValueError, match="takes 0 to 20000"):
        ods.records_params(grouped, limit=20001)
    with pytest.raises(ValueError, match="window of 20000"):
        ods.records_params(grouped, limit=100, offset=19901)


def test_export_params() -> None:
    """This function checks that exports take the same query and a limit, -1 meaning all records."""
    query = ods.Query(where="`load` > 0", refine=[("region", "North")])
    assert ods.export_params(query) == [
        ("where", "`load` > 0"),
        ("refine", "region:North"),
    ]
    assert ods.export_params(limit=-1) == [("limit", "-1")]
    assert ods.export_params(limit=50000) == [("limit", "50000")]
    with pytest.raises(ValueError, match="limit=-2 is out of range"):
        ods.export_params(limit=-2)


@pytest.mark.parametrize(
    ("facets", "error", "match"),
    [
        ({"region name": "North"}, ValueError, "is not a facet name"),
        ({"region": ""}, ValueError, "is empty"),
        ({"region": True}, TypeError, "must be text or an integer"),
        ({"region": 1.5}, TypeError, "must be text or an integer"),
        ([(3, "x")], ValueError, "is not a facet name"),
    ],
)
def test_facets_are_checked(facets: Any, error: type[Exception], match: str) -> None:
    """This function checks that facet names follow the field-name rule and values are non-empty text or integers."""
    with pytest.raises(error, match=match):
        ods.records_params(ods.Query(refine=facets))
    with pytest.raises(error, match=f"exclude: .*{match}"):
        ods.export_params(ods.Query(exclude=facets))


def test_lang_is_checked() -> None:
    """This function checks that only the documented languages are accepted."""
    assert ods.export_params(ods.Query(lang="fr")) == [("lang", "fr")]
    with pytest.raises(
        ValueError, match="lang='xx' is not supported; use one of ar, ca"
    ):
        ods.records_params(ods.Query(lang="xx"))


# --------------------------------------------------------------------------- #
# Paging
# --------------------------------------------------------------------------- #
def test_pages_cover_the_total() -> None:
    """This function checks that pages are of ``limit`` records, the last one only as long as needed."""
    assert ods.pages(0) == []
    assert ods.pages(250) == [ods.Page(0, 100), ods.Page(100, 100), ods.Page(200, 50)]
    assert ods.pages(5, limit=2) == [ods.Page(0, 2), ods.Page(2, 2), ods.Page(4, 1)]


def test_pages_stay_inside_the_window() -> None:
    """This function checks that a total equal to the window fits, every page included."""
    last = ods.pages(10000, limit=30)[-1]
    assert last == ods.Page(9990, 10)
    for page in ods.pages(10000):
        ods.records_params(limit=page.limit, offset=page.offset)


def test_pages_tell_to_switch_to_exports() -> None:
    """This function checks that a total past the window is refused, and needs_export says so up front."""
    assert not ods.needs_export(10000)
    assert ods.needs_export(10001)
    with pytest.raises(
        ValueError,
        match=r"10001 records do not fit .* window of 10000; use the exports endpoint",
    ):
        ods.pages(10001)


@pytest.mark.parametrize("total", [0, 100, 20000])
def test_pages_send_grouped_queries_to_exports(total: int) -> None:
    """This function checks that no total of a grouped query is read as the number of all groups."""
    assert ods.needs_export(total, grouped=True)
    with pytest.raises(ValueError, match=r"group_by .* use the exports endpoint"):
        ods.pages(total, limit=20000, grouped=True)


@pytest.mark.parametrize(("total", "limit"), [(-1, 100), (10, 0), (10, 101)])
def test_pages_reject_bad_arguments(total: int, limit: int) -> None:
    """This function checks that a negative total or a page size outside 1 to 100 is refused."""
    with pytest.raises(ValueError, match=r"negative|out of range"):
        ods.pages(total, limit=limit)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
_BAD_REQUEST = {
    "message": "ODSQL query is malformed: invalid_function() Clause(s) containing the error(s): select.",
    "error_code": "ODSQLError",
}
_QUOTA = {
    "errorcode": 10002,
    "reset_time": "2021-01-26T00:00:00Z",
    "limit_time_unit": "day",
    "call_limit": 10000,
    "error": "Too many requests on the domain. Please contact the domain administrator.",
}


def test_raise_for_error_reads_a_bad_request() -> None:
    """This function checks that the message and error code go in the caller's exception, naming the source."""
    with pytest.raises(
        _ServiceError,
        match=r"^The portal answered HTTP 400: ODSQL query is malformed: .* \(ODSQLError\)$",
    ):
        ods.raise_for_error(
            _BAD_REQUEST, status=400, source="the portal", error=_ServiceError
        )


def test_raise_for_error_reads_a_quota_message() -> None:
    """This function checks that the quota answer gives its limit and when it resets."""
    with pytest.raises(
        ods.OpendatasoftError,
        match=r"^The service answered: Too many .* \(call limit 10000 per day; resets at 2021-01-26T00:00:00Z\)$",
    ):
        ods.raise_for_error(_QUOTA)


def test_raise_for_error_with_a_partial_quota_message() -> None:
    """This function checks that missing quota details are left out of the message."""
    with pytest.raises(
        ods.OpendatasoftError,
        match=r"^The service answered: Slow down \(call limit 5\)$",
    ):
        ods.raise_for_error({"errorcode": 1, "error": "Slow down", "call_limit": 5})
    with pytest.raises(
        ods.OpendatasoftError, match=r"^The service answered: Slow down$"
    ):
        ods.raise_for_error({"errorcode": 1, "error": "Slow down"})


def test_raise_for_error_on_an_error_status_without_a_message() -> None:
    """This function checks that a status of 400 or more raises even when the body is not an error message."""
    with pytest.raises(
        _ServiceError, match=r"^OpenGrid answered HTTP 503: \"\{'a': 1\}\"$"
    ):
        ods.raise_for_error(
            {"a": 1}, status=503, source="OpenGrid", error=_ServiceError
        )


def test_raise_for_error_lets_good_answers_pass() -> None:
    """This function checks that a normal answer, with or without a 2xx status, raises nothing."""
    ods.raise_for_error(_records(), status=200)
    ods.raise_for_error([{"a": 1}])
    ods.raise_for_error("text", status=399)


# --------------------------------------------------------------------------- #
# Parsers
# --------------------------------------------------------------------------- #
def test_parse_records_without_types() -> None:
    """This function checks that rows and field names come as sent and nothing is converted."""
    total, frame = ods.parse_records(_records(*_ROWS, total=7))
    assert total == 7
    assert list(frame.columns) == list(_ROWS[0])
    assert frame.loc[0, "day"] == "2024-01-01"
    assert frame.loc[0, "point"] == {"lat": 48.1, "lon": 2.3}
    assert frame.loc[1, "region"] == "L'Est"


def test_parse_records_with_declared_types() -> None:
    """This function checks that declared date, datetime, int, double and boolean fields are converted."""
    _, frame = ods.parse_records(_records(*_ROWS), types=_TYPES)
    assert frame["day"].tolist()[0] == pd.Timestamp("2024-01-01")
    assert pd.isna(frame.loc[1, "day"])
    assert str(frame["stamp"].dt.tz) == "UTC"
    assert frame["stamp"].tolist() == [
        pd.Timestamp("2023-12-31 23:00", tz="UTC"),
        pd.Timestamp("2024-01-01 00:15", tz="UTC"),
    ]
    assert str(frame["load"].dtype) == "Int64"
    assert frame["load"].tolist()[0] == 51234
    assert pd.isna(frame.loc[1, "load"])
    assert frame["price"].dtype == "float64"
    assert str(frame["open"].dtype) == "boolean"
    assert frame["point"].tolist()[0] == {"lat": 48.1, "lon": 2.3}
    assert "absent" not in frame.columns


def test_parse_records_double_of_integers_is_float() -> None:
    """This function checks that a double field whose values happen to be whole is still float."""
    _, frame = ods.parse_records(
        _records({"price": 1}, {"price": 2}), types={"price": "double"}
    )
    assert frame["price"].dtype == "float64"


@pytest.mark.parametrize("types", [{"meter": "int"}, {"meter": "text"}, None])
def test_parse_records_keeps_long_whole_numbers(types: dict[str, str] | None) -> None:
    """This function checks that a number above 2**53 is exact next to a null, whatever type is declared."""
    meter = 571313174000000017
    rows: list[dict[str, Any]] = [{"meter": meter}, {"meter": None}, {}]
    for frame in (
        ods.parse_records(_records(*rows), types=types)[1],
        ods.parse_export(rows, types=types),
    ):
        assert frame["meter"].dtype == "Int64"
        assert frame["meter"].tolist()[0] == meter
        assert frame["meter"].isna().tolist() == [False, True, True]


def test_parse_records_reads_mixed_numbers() -> None:
    """This function checks numbers, numeric text, whole floats and nulls in columns of declared numbers."""
    meter = 571313174000000017
    rows = [{"n": v, "x": v} for v in (meter, 2.0, None, "5")]
    _, frame = ods.parse_records(_records(*rows), types={"n": "int", "x": "double"})
    assert frame["n"].dtype == "Int64"
    assert frame["n"].dropna().tolist() == [meter, 2, 5]
    assert frame["x"].dtype == "float64"
    assert frame["x"].dropna().tolist() == [float(meter), 2.0, 5.0]
    _, frame = ods.parse_records(_records(*rows[:3]), types={"n": "int"})
    assert frame["n"].dropna().tolist() == [meter, 2]
    _, small = ods.parse_records(_records({"n": 5}, {"n": None}))
    assert small["n"].dtype == "float64"


def test_parse_records_reads_dates_nanoseconds_cannot_hold() -> None:
    """This function checks open-ended validity dates, which pandas 2 refuses in a column of nanoseconds."""
    rows: list[dict[str, Any]] = [
        {"day": "2024-06-01", "at": "2024-06-01T02:00:00+02:00"},
        {"day": "9999-12-31", "at": "0001-01-01T00:00:00+00:00"},
        {"day": None, "at": None},
    ]
    _, frame = ods.parse_records(
        _records(*rows), types={"day": "date", "at": "datetime"}
    )
    assert [d.isoformat() for d in frame["day"].dropna()] == [
        "2024-06-01T00:00:00",
        "9999-12-31T00:00:00",
    ]
    assert [d.isoformat() for d in frame["at"].dropna()] == [
        "2024-06-01T00:00:00+00:00",
        "0001-01-01T00:00:00+00:00",
    ]


def test_parse_records_empty_page() -> None:
    """This function checks that a page with no results gives an empty frame and the total."""
    total, frame = ods.parse_records(_records(total=0), types=_TYPES)
    assert total == 0
    assert frame.empty


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        {"results": []},
        {"total_count": "3", "results": []},
        {"total_count": 3, "results": {}},
        {"total_count": 1, "results": ["row"]},
    ],
)
def test_parse_records_rejects_other_shapes(data: object) -> None:
    """This function checks that anything but a page of JSON objects raises the caller's error."""
    with pytest.raises(_ServiceError, match="Unexpected answer from OpenGrid"):
        ods.parse_records(data, source="OpenGrid", error=_ServiceError)


def test_parse_records_raises_a_reported_error() -> None:
    """This function checks that an error message is raised as such, not as an unexpected shape."""
    with pytest.raises(ods.OpendatasoftError, match=r"\(ODSQLError\)"):
        ods.parse_records(_BAD_REQUEST)


def test_parse_records_rejects_values_that_do_not_fit_the_type() -> None:
    """This function checks that a value that is not of its declared type raises the caller's error."""
    with pytest.raises(
        _ServiceError,
        match="OpenGrid sent int field 'load' with values that are not int",
    ):
        ods.parse_records(
            _records({"load": "many"}),
            types={"load": "int"},
            source="OpenGrid",
            error=_ServiceError,
        )
    with pytest.raises(_ServiceError, match="int field 'load'"):
        ods.parse_records(
            _records({"load": 2**63}), types={"load": "int"}, error=_ServiceError
        )
    with pytest.raises(_ServiceError, match="date field 'day'"):
        ods.parse_records(
            _records({"day": "soon"}), types={"day": "date"}, error=_ServiceError
        )


def test_parse_export() -> None:
    """This function checks that a JSON export is a list of records, typed like a records page."""
    frame = ods.parse_export(list(_ROWS), types={"load": "int"})
    assert len(frame) == 2
    assert str(frame["load"].dtype) == "Int64"
    assert ods.parse_export([]).empty


def test_parse_export_rejects_other_shapes() -> None:
    """This function checks that a records page, an error message or a list of non-objects is refused."""
    with pytest.raises(
        _ServiceError,
        match=r"^Unexpected answer from the service \(not a list of records\)",
    ):
        ods.parse_export(_records(), error=_ServiceError)
    with pytest.raises(ods.OpendatasoftError, match="Too many requests"):
        ods.parse_export(_QUOTA)
    with pytest.raises(ods.OpendatasoftError, match="a record is not a JSON object"):
        ods.parse_export([1, 2])


def test_parse_catalog() -> None:
    """This function checks that the catalog gives one row per dataset with its default metadata, counts and dates typed."""
    other = {
        "dataset_id": "prices",
        "has_records": False,
        "metas": {"default": {"title": "Prices"}},
    }
    bare = {"dataset_id": "bare"}
    total, frame = ods.parse_catalog(_records(_DATASET, other, bare, total=40))
    assert total == 40
    assert list(frame.columns) == [
        "dataset_id",
        "has_records",
        "title",
        "records_count",
        "modified",
        "data_processed",
        "metadata_processed",
        "publisher",
        "keyword",
    ]
    assert frame["dataset_id"].tolist() == ["power-demand", "prices", "bare"]
    assert frame["title"].tolist()[:2] == ["Power demand", "Prices"]
    assert str(frame["records_count"].dtype) == "Int64"
    assert frame["records_count"].tolist()[0] == 1200
    assert frame.loc[0, "modified"] == pd.Timestamp("2024-06-01 08:00", tz="UTC")
    assert frame.loc[0, "keyword"] == ["power", "demand"]
    assert "fields" not in frame.columns


def test_parse_catalog_rejects_datasets_without_an_id() -> None:
    """This function checks that every dataset must carry its dataset_id."""
    with pytest.raises(_ServiceError, match="a dataset without a dataset_id"):
        ods.parse_catalog(_records({"metas": {}}), error=_ServiceError)
    with pytest.raises(ods.OpendatasoftError, match="not a page of results"):
        ods.parse_catalog([_DATASET])


def test_field_types() -> None:
    """This function checks the map of field name to declared type, in the dataset's order."""
    assert ods.field_types(_DATASET) == {"day": "date", "load": "int", "region": "text"}
    assert ods.field_types({"fields": [{"name": "x"}]}) == {"x": ""}


@pytest.mark.parametrize(
    "dataset",
    [None, [], {"dataset_id": "x"}, {"fields": [{"type": "int"}]}, {"fields": ["x"]}],
)
def test_field_types_rejects_other_shapes(dataset: object) -> None:
    """This function checks that a dataset needs a list of fields, each with a name."""
    with pytest.raises(_ServiceError, match=r"not a dataset with fields"):
        ods.field_types(dataset, error=_ServiceError)


def test_field_types_feed_the_record_parser() -> None:
    """This function checks that the declared types of a dataset convert its records."""
    _, frame = ods.parse_records(_records(*_ROWS), types=ods.field_types(_DATASET))
    assert frame["day"].dtype.kind == "M"
    assert str(frame["load"].dtype) == "Int64"
