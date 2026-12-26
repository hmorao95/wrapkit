"""This module tests :mod:`wrapkit.ckan` on small synthetic CKAN answers."""

from __future__ import annotations  # For postponed evaluation of annotations

import datetime as dt  # For the date and time values given to sql_literal
import decimal  # For the decimal values given to sql_literal
import json  # For decoding the filters sent to the datastore
from typing import Any  # For type hints of the synthetic answers and wrong-typed values

import numpy as np  # For the NumPy scalars given to sql_literal
import pandas as pd  # For the timestamps and missing values in the frames
import pytest  # For parametrized tests and expected exceptions

from wrapkit import ckan  # For the module under test


class _PortalError(RuntimeError):
    """This class stands in for a wrapper's own error class."""


# Arguments of the wrong type, as a command line or a broken portal passes them
# (typed Any so the type checkers let the tests pass them).
_CLI_TEXT: Any = "10"
_FLOAT: Any = 1.0
_NO_TOTAL: Any = None
_NOT_PACKAGES: Any = ["alpha"]


# A meter number of 18 digits, which a 64-bit float rounds.
_METER = 571313174000000017


# --------------------------------------------------------------------------- #
# Actions and the response envelope
# --------------------------------------------------------------------------- #
def test_action_url_joins_base_version_and_action() -> None:
    """This function checks that the URL is ``{base}/api/3/action/{action}``, with any trailing slash dropped."""
    assert (
        ckan.action_url("https://ckan.example.org/", "package_show")
        == "https://ckan.example.org/api/3/action/package_show"
    )
    assert (
        ckan.action_url("https://example.org/data", "datastore_search_sql")
        == "https://example.org/data/api/3/action/datastore_search_sql"
    )


def test_action_url_without_version() -> None:
    """This function checks that ``version=None`` gives the unversioned path some portals answer on."""
    assert (
        ckan.action_url("https://example.org", "datastore_search", version=None)
        == "https://example.org/api/action/datastore_search"
    )


@pytest.mark.parametrize(
    "action", ["", "Package_show", "package_show?id=x", "../x", "a b", "package_show\n"]
)
def test_action_url_rejects_non_actions(action: str) -> None:
    """This function checks that anything but a lower-case action name is refused."""
    with pytest.raises(ValueError, match="not a CKAN action name"):
        ckan.action_url("https://example.org", action)


def test_unwrap_returns_the_result() -> None:
    """This function checks that a successful answer gives its ``result``, whatever its type."""
    assert ckan.unwrap({"help": "...", "success": True, "result": {"a": 1}}) == {"a": 1}
    assert ckan.unwrap({"success": True, "result": ["x", "y"]}) == ["x", "y"]


def test_unwrap_raises_a_not_found_error() -> None:
    """This function checks that the error's type and message reach the exception, naming the portal."""
    payload = {
        "success": False,
        "error": {"__type": "Not Found Error", "message": "Not found: Resource"},
    }
    with pytest.raises(
        _PortalError,
        match=r"^Error from the Example portal: Not Found Error: Not found: Resource$",
    ):
        ckan.unwrap(payload, source="the Example portal", error=_PortalError)


def test_unwrap_lists_field_errors() -> None:
    """This function checks that a validation error lists each field's messages."""
    payload = {
        "success": False,
        "error": {
            "__type": "Validation Error",
            "filters": ['invalid value "nosuchcol"'],
            "limit": ["Invalid integer", "Must be positive"],
        },
    }
    with pytest.raises(ckan.CKANError) as info:
        ckan.unwrap(payload)
    assert str(info.value) == (
        "Error from the service: Validation Error: "
        'filters: invalid value "nosuchcol"; limit: Invalid integer; Must be positive'
    )


def test_unwrap_renders_nested_sql_errors() -> None:
    """This function checks the rendering of ``datastore_search_sql`` errors, which nest the database's message in ``info``."""
    payload = {
        "success": False,
        "error": {
            "__type": "Validation Error",
            "info": {"orig": ['syntax error at or near "FORM"'], "pgcode": "42601"},
        },
    }
    with pytest.raises(
        ckan.CKANError,
        match='info: orig: syntax error at or near "FORM", pgcode: 42601',
    ):
        ckan.unwrap(payload)


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (None, "no details"),
        ("", "no details"),
        ("Bad request", "Bad request"),
        (["a", "b"], "a; b"),
        ({}, "Error"),
        ({"__type": "Authorization Error"}, "Authorization Error"),
    ],
)
def test_unwrap_other_error_shapes(error: object, text: str) -> None:
    """This function checks that an error that is missing, text, a list or bare still makes a message."""
    with pytest.raises(ckan.CKANError) as info:
        ckan.unwrap({"success": False, "error": error})
    assert str(info.value) == f"Error from the service: {text}"


def test_unwrap_cuts_long_messages() -> None:
    """This function checks that a huge error message is cut to 500 characters."""
    payload = {"success": False, "error": {"__type": "X", "message": "m" * 2000}}
    with pytest.raises(ckan.CKANError) as info:
        ckan.unwrap(payload)
    assert len(str(info.value)) == len("Error from the service: ") + 500


@pytest.mark.parametrize(
    "payload",
    [None, [], "Resource not found", {"result": {}}, {"success": "yes", "result": 1}],
)
def test_unwrap_rejects_other_answers(payload: object) -> None:
    """This function checks that anything without ``success: true`` is an error."""
    with pytest.raises(_PortalError):
        ckan.unwrap(payload, error=_PortalError)


def test_unwrap_needs_a_result() -> None:
    """This function checks that a success without a result is not an Action API answer."""
    with pytest.raises(ckan.CKANError, match="success without a result"):
        ckan.unwrap({"success": True})


# --------------------------------------------------------------------------- #
# Packages and resources
# --------------------------------------------------------------------------- #
def _package(name: str, *resources: dict[str, Any]) -> dict[str, Any]:
    """
    This function returns a synthetic package, as ``package_show`` sends it.

    Args:
        name (str): The package name.
        *resources (dict[str, Any]): Its resources.

    Returns:
        dict[str, Any]: The package.
    """
    return {
        "id": f"id-{name}",
        "name": name,
        "title": name.title(),
        "notes": "Synthetic.",
        "organization": {"id": "org-1", "name": "example-org", "title": "Org"},
        "license_id": "cc-by",
        "num_resources": len(resources),
        "metadata_created": "2024-01-02T03:04:05.123456",
        "metadata_modified": "2024-02-01T00:00:00",
        "tags": [{"name": "energy"}],
        "resources": list(resources),
    }


_RES_A = {
    "id": "res-a",
    "package_id": "id-alpha",
    "name": "Table A",
    "description": "",
    "format": "CSV",
    "url": "https://files.example.org/a.csv",
    "mimetype": "text/csv",
    "size": 1234,
    "datastore_active": True,
    "created": "2024-01-02T03:04:05",
    "last_modified": "2024-03-01T12:00:00.5",
    "metadata_modified": "2024-03-01T12:00:01",
    "position": 0,
}
_RES_B = {
    "id": "res-b",
    "package_id": "id-alpha",
    "name": "Notes",
    "format": "PDF",
    "url": "https://files.example.org/b.pdf",
    "size": None,
    "datastore_active": False,
    "created": "2024-01-02T03:04:05",
    "last_modified": None,
}


def test_package_search_params_in_order() -> None:
    """This function checks that only the parameters given are returned, as text."""
    assert ckan.package_search_params(
        "wind", fq="organization:grid", rows=50, start=100, sort="name asc"
    ) == [
        ("q", "wind"),
        ("fq", "organization:grid"),
        ("rows", "50"),
        ("start", "100"),
        ("sort", "name asc"),
    ]
    assert ckan.package_search_params() == []


def test_package_search_params_check_rows() -> None:
    """This function checks that ``rows`` is held to the portal's maximum and counts must be ints."""
    assert ckan.package_search_params(rows=ckan.MAX_ROWS) == [("rows", "1000")]
    with pytest.raises(ValueError, match=r"rows=1001 is out of range; use 0 to 1000"):
        ckan.package_search_params(rows=1001)
    assert ckan.package_search_params(rows=5000, max_rows=5000) == [("rows", "5000")]
    with pytest.raises(ValueError, match=r"start=-1 is out of range; use 0 or more"):
        ckan.package_search_params(start=-1)
    with pytest.raises(TypeError, match="rows must be a whole number"):
        ckan.package_search_params(rows=_CLI_TEXT)


def test_packages_frame_keeps_standard_fields() -> None:
    """This function checks that the frame has one row per package, organization as its name, timestamps in UTC."""
    frame = ckan.packages_frame([_package("alpha", _RES_A), _package("beta")])
    assert list(frame.columns) == [
        "id",
        "name",
        "title",
        "notes",
        "organization",
        "license_id",
        "num_resources",
        "metadata_created",
        "metadata_modified",
    ]
    assert frame["name"].tolist() == ["alpha", "beta"]
    assert frame["organization"].tolist() == ["example-org", "example-org"]
    assert frame["num_resources"].dtype == "Int64"
    assert frame["num_resources"].tolist() == [1, 0]
    assert frame["metadata_created"].iloc[0] == pd.Timestamp(
        "2024-01-02 03:04:05.123456", tz="UTC"
    )


def test_packages_frame_keeps_titles_in_several_languages() -> None:
    """This function checks that only ``organization`` becomes its name; a text per language stays as sent."""
    title = {"de": "Stromverbrauch", "fr": "Consommation"}
    resource = {**_RES_A, "name": {"en": "Data"}, "description": title}
    package = {**_package("alpha", resource), "title": title, "notes": {"en": "Text"}}
    frame = ckan.packages_frame([package])
    assert frame["title"].iloc[0] == title
    assert frame["notes"].iloc[0] == {"en": "Text"}
    assert frame["organization"].iloc[0] == "example-org"
    resources = ckan.resources_frame(package)
    assert resources["name"].iloc[0] == {"en": "Data"}
    assert resources["description"].iloc[0] == title


def test_metadata_sent_as_an_object_with_a_name_becomes_the_name() -> None:
    """This function checks that a format or license sent as an object gives its name, an organization without one nothing."""
    resource = {**_RES_A, "format": {"id": 7, "name": "CSV"}}
    package = {
        **_package("alpha", resource),
        "license_id": {"name": "cc-by", "url": "https://example.org"},
        "organization": {"title": "Example"},
    }
    frame = ckan.packages_frame([package])
    assert frame["license_id"].tolist() == ["cc-by"]
    assert frame["organization"].isna().all()
    assert ckan.resources_frame(package)["format"].tolist() == ["CSV"]


def test_packages_frame_reads_dates_nanoseconds_cannot_hold() -> None:
    """This function checks that .NET's empty date does not stop the listing."""
    empty = {"id": "p", "metadata_modified": "0001-01-01T00:00:00"}
    frame = ckan.packages_frame([_package("alpha"), empty])
    assert [d.isoformat() for d in frame["metadata_modified"]] == [
        "2024-02-01T00:00:00+00:00",
        "0001-01-01T00:00:00+00:00",
    ]


def test_packages_frame_missing_fields_and_no_packages() -> None:
    """This function checks that a field a package lacks is missing and no packages give the bare columns."""
    frame = ckan.packages_frame([{"id": "x", "name": "x"}])
    assert frame["organization"].isna().all()
    assert frame["num_resources"].isna().all()
    assert frame["metadata_modified"].isna().all()
    empty = ckan.packages_frame([])
    assert empty.empty
    assert "metadata_modified" in empty.columns


def test_packages_frame_rejects_non_objects() -> None:
    """This function checks that a package that is not a JSON object is the portal's error."""
    with pytest.raises(
        _PortalError, match="Unexpected package from the Example portal"
    ):
        ckan.packages_frame(
            _NOT_PACKAGES,
            source="the Example portal",
            error=_PortalError,
        )


def test_resources_frame_of_one_package() -> None:
    """This function checks that a ``package_show`` result gives one row per resource, typed."""
    frame = ckan.resources_frame(_package("alpha", _RES_A, _RES_B))
    assert list(frame.columns) == [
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
    ]
    assert frame["id"].tolist() == ["res-a", "res-b"]
    assert frame["datastore_active"].dtype == "boolean"
    assert frame["datastore_active"].tolist() == [True, False]
    assert frame["size"].dtype == "Int64"
    assert frame["size"].iloc[0] == 1234
    assert pd.isna(frame["size"].iloc[1])
    assert frame["last_modified"].iloc[0] == pd.Timestamp(
        "2024-03-01 12:00:00.5", tz="UTC"
    )
    assert pd.isna(frame["last_modified"].iloc[1])
    assert pd.isna(frame["mimetype"].iloc[1])


def test_resources_frame_of_search_results() -> None:
    """This function checks that several packages give their resources in package order."""
    other = {**_RES_A, "id": "res-c", "package_id": "id-beta"}
    frame = ckan.resources_frame(
        [_package("alpha", _RES_A, _RES_B), _package("beta", other), {"id": "x"}]
    )
    assert frame["id"].tolist() == ["res-a", "res-b", "res-c"]
    assert frame["package_id"].tolist() == ["id-alpha", "id-alpha", "id-beta"]
    assert ckan.resources_frame([]).empty


@pytest.mark.parametrize(
    "packages",
    [[{"id": "x", "resources": "none"}], ["alpha"], [{"resources": ["res-a"]}]],
)
def test_resources_frame_rejects_broken_packages(packages: Any) -> None:
    """This function checks that a resource list that is not a list of objects is the portal's error."""
    with pytest.raises(
        _PortalError, match=r"Unexpected (package|resource) from the service"
    ):
        ckan.resources_frame(packages, error=_PortalError)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("size", "1.2 MB"),
        ("size", 10**30),
        ("datastore_active", "True"),
        ("created", "31/12/2024"),
        ("last_modified", {"en": "today"}),
    ],
)
def test_resources_frame_names_the_metadata_it_cannot_read(
    field: str, value: object
) -> None:
    """This function checks that a size, flag or time that is none is the portal's error, with the resource and the field."""
    package = _package("alpha", _RES_A, {**_RES_B, field: value})
    with pytest.raises(
        _PortalError,
        match=f"the Example portal sent a resource \\(id 'res-b'\\) whose '{field}' cannot be read",
    ):
        ckan.resources_frame(package, source="the Example portal", error=_PortalError)


def test_resources_frame_refuses_flags_that_fail_only_together() -> None:
    """This function checks flags sent as ``true`` and as ``1``, each of which alone can be read."""
    package = _package("alpha", _RES_A, {**_RES_B, "datastore_active": 1})
    with pytest.raises(
        _PortalError, match="sent a resource whose 'datastore_active' cannot be read"
    ):
        ckan.resources_frame(package, error=_PortalError)


def test_resources_frame_reads_empty_text_as_missing() -> None:
    """This function checks that a size, flag or time left empty is missing, and a size sent as text a number."""
    empty = dict.fromkeys(("size", "datastore_active", "created"), "")
    frame = ckan.resources_frame(
        _package("alpha", _RES_A, {**_RES_B, **empty}, {**_RES_B, "size": "77"})
    )
    assert frame["size"].dtype == "Int64"
    assert frame["size"].tolist()[0] == 1234
    assert frame["size"].tolist()[2] == 77
    assert frame["datastore_active"].dtype == "boolean"
    assert frame.loc[1, ["size", "datastore_active", "created"]].isna().all()


# --------------------------------------------------------------------------- #
# datastore_search
# --------------------------------------------------------------------------- #
def test_datastore_params_full() -> None:
    """This function checks that every parameter is encoded in order, as text."""
    params = ckan.datastore_params(
        " res-1 ",
        filters={"year": 2024, "region": ("North", "Região Sul"), "ok": True},
        q="wind",
        fields=["date", " value "],
        sort="date desc, region",
        limit=500,
        offset=1000,
        include_total=False,
    )
    assert params == [
        ("resource_id", "res-1"),
        ("filters", '{"ok": true, "region": ["North", "Região Sul"], "year": 2024}'),
        ("q", "wind"),
        ("fields", "date,value"),
        ("sort", "date desc,region"),
        ("limit", "500"),
        ("offset", "1000"),
        ("include_total", "false"),
    ]


def test_datastore_params_minimal_and_q_mapping() -> None:
    """This function checks that only ``resource_id`` is required and a mapping ``q`` is sent as JSON."""
    assert ckan.datastore_params("res-1") == [("resource_id", "res-1")]
    params = ckan.datastore_params(
        "res-1", q={"region": "nor", "name": "x"}, include_total=True, limit=0
    )
    assert params == [
        ("resource_id", "res-1"),
        ("q", '{"name": "x", "region": "nor"}'),
        ("limit", "0"),
        ("include_total", "true"),
    ]


def test_datastore_params_filters_are_valid_json() -> None:
    """This function checks that quotes, backslashes and braces in values survive the JSON encoding."""
    value = "a\"b\\c}{' OR 1=1 --"
    params = dict(ckan.datastore_params("res-1", filters={'col"x': value}))
    assert json.loads(params["filters"]) == {'col"x': value}


def test_datastore_params_limit_range() -> None:
    """This function checks that ``limit`` runs from 0 to the documented maximum, or the portal's own."""
    assert ("limit", "32000") in ckan.datastore_params("r", limit=ckan.MAX_LIMIT)
    with pytest.raises(
        ValueError, match=r"limit=32001 is out of range; use 0 to 32000"
    ):
        ckan.datastore_params("r", limit=32001)
    with pytest.raises(ValueError, match=r"limit=101 is out of range; use 0 to 100"):
        ckan.datastore_params("r", limit=101, max_limit=100)
    with pytest.raises(ValueError, match=r"offset=-5 is out of range"):
        ckan.datastore_params("r", offset=-5)
    with pytest.raises(TypeError, match="limit must be a whole number"):
        ckan.datastore_params("r", limit=True)
    with pytest.raises(TypeError, match="offset must be a whole number"):
        ckan.datastore_params("r", offset=_FLOAT)


@pytest.mark.parametrize("resource_id", ["", "   ", None, 5])
def test_datastore_params_needs_a_resource_id(resource_id: Any) -> None:
    """This function checks that an empty or non-text resource id is refused."""
    with pytest.raises(ValueError, match="resource_id must be"):
        ckan.datastore_params(resource_id)


@pytest.mark.parametrize(
    ("filters", "error", "match"),
    [
        ('{"region": "North"}', TypeError, "filters must be a mapping"),
        ({"region": {"eq": "North"}}, TypeError, "must be text, a number"),
        ({"region": None}, TypeError, "must be text, a number"),
        ({"region": ["North", None]}, TypeError, "must be text, a number"),
        ({"region": []}, ValueError, "needs a column name and at least one value"),
        ({"": "North"}, ValueError, "needs a column name"),
        ({1: "North"}, ValueError, "needs a column name"),
        ({"value": float("nan")}, ValueError, "must be a finite number"),
        ({"value": [1.0, float("inf")]}, ValueError, "must be a finite number"),
    ],
)
def test_datastore_params_rejects_bad_filters(
    filters: Any, error: type[Exception], match: str
) -> None:
    """This function checks that filters must map column names to scalars or lists of them."""
    with pytest.raises(error, match=match):
        ckan.datastore_params("r", filters=filters)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"fields": "a,,b"}, "fields="),
        ({"fields": []}, "fields="),
        ({"fields": ["a,b"]}, "fields="),
        ({"sort": ""}, "sort="),
        ({"sort": ["date desc", " "]}, "sort="),
    ],
)
def test_datastore_params_rejects_bad_names(kwargs: dict[str, Any], match: str) -> None:
    """This function checks that empty names, or a name holding a comma, are refused."""
    with pytest.raises(ValueError, match=match):
        ckan.datastore_params("r", **kwargs)


@pytest.mark.parametrize(
    ("total", "limit", "offset", "expected"),
    [
        (0, 100, 0, []),
        (5, 100, 0, [0]),
        (250, 100, 0, [0, 100, 200]),
        (300, 100, 0, [0, 100, 200]),
        (301, 100, 0, [0, 100, 200, 300]),
        (250, 100, 50, [50, 150]),
        (250, 100, 250, []),
        (3, 1, 0, [0, 1, 2]),
    ],
)
def test_page_offsets(total: int, limit: int, offset: int, expected: list[int]) -> None:
    """This function checks that the offsets cover every row from ``offset`` to ``total`` exactly once."""
    assert ckan.page_offsets(total, limit=limit, offset=offset) == expected


def test_page_offsets_rejects_bad_counts() -> None:
    """This function checks that a zero limit, which would never end, and negative counts, which make no sense, are refused."""
    with pytest.raises(ValueError, match="limit=0 is out of range; use 1 or more"):
        ckan.page_offsets(10, limit=0)
    with pytest.raises(ValueError, match="total=-1"):
        ckan.page_offsets(-1, limit=10)
    with pytest.raises(ValueError, match="offset=-1"):
        ckan.page_offsets(10, limit=10, offset=-1)
    with pytest.raises(TypeError, match="total must be a whole number"):
        ckan.page_offsets(_NO_TOTAL, limit=10)


# --------------------------------------------------------------------------- #
# SQL quoting
# --------------------------------------------------------------------------- #
_ESCAPES = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


def _read_string(sql: str, *, conforming: bool = True) -> tuple[str, int]:
    """
    This function reads one PostgreSQL string literal at the start of ``sql``, as the server does.

    Handles ``'...'`` (where a backslash is an escape only when
    ``standard_conforming_strings`` is off) and ``E'...'`` (where it always
    is), with ``''`` as a quote in both.

    Args:
        sql (str): Text that starts with the literal.
        conforming (bool): The server's ``standard_conforming_strings``.

    Returns:
        tuple[str, int]: The value, and the index just after the literal.
    """
    escapes = sql.startswith("E'") or not conforming
    i = 2 if sql.startswith("E'") else 1
    assert sql[i - 1] == "'"
    out = []
    while True:
        c = sql[i]
        if c == "\\" and escapes:
            out.append(_ESCAPES.get(sql[i + 1], sql[i + 1]))
            i += 2
        elif c == "'" and sql[i + 1 : i + 2] == "'":
            out.append("'")
            i += 2
        elif c == "'":
            return "".join(out), i + 1
        else:
            out.append(c)
            i += 1


def _read_identifier(sql: str) -> tuple[str, int]:
    """
    This function reads one double-quoted PostgreSQL identifier at the start of ``sql``.

    Args:
        sql (str): Text that starts with the identifier.

    Returns:
        tuple[str, int]: The name, and the index just after it.
    """
    assert sql[0] == '"'
    out, i = [], 1
    while True:
        if sql[i] == '"' and sql[i + 1 : i + 2] == '"':
            out.append('"')
            i += 2
        elif sql[i] == '"':
            return "".join(out), i + 1
        else:
            out.append(sql[i])
            i += 1


_HOSTILE = [
    "",
    "plain",
    "O'Brien",
    "'",
    "''",
    "'''",
    "' OR '1'='1",
    "x'; DROP TABLE t; --",
    "\\",
    "\\'",
    "\\' OR 1=1 --",
    "a\\'b''c\\\\'",
    "C:\\data\\new",
    "\\n is not a newline",
    'double "quotes"',
    "line\nbreak\ttab",
    "$$dollar$$",
    "/* comment */ --",
    "Região Sul ☀",
    "'\\",
]


@pytest.mark.parametrize("text", _HOSTILE)
@pytest.mark.parametrize("conforming", [True, False])
def test_sql_literal_reads_back_as_one_literal(text: str, conforming: bool) -> None:
    """
    This function checks that every string reads back unchanged and ends exactly where the literal ends.

    This holds whether or not the server treats backslashes as escapes in
    plain literals, so nothing in the value can close the literal early.
    """
    literal = ckan.sql_literal(text)
    value, end = _read_string(literal + " AND x", conforming=conforming)
    assert value == text
    assert end == len(literal)


def test_sql_literal_forms() -> None:
    """This function checks that quotes are doubled and a backslash makes an escape string."""
    assert ckan.sql_literal("O'Brien") == "'O''Brien'"
    assert ckan.sql_literal("x'; DROP TABLE t; --") == "'x''; DROP TABLE t; --'"
    assert ckan.sql_literal("C:\\data") == "E'C:\\\\data'"
    assert ckan.sql_literal("\\'") == "E'\\\\'''"


@pytest.mark.parametrize(
    ("value", "literal"),
    [
        (None, "NULL"),
        (True, "TRUE"),
        (False, "FALSE"),
        (0, "0"),
        (-42, "-42"),
        (10**20, "100000000000000000000"),
        (1.5, "1.5"),
        (-2.5e-10, "-2.5e-10"),
        (np.float64(2.5), "2.5"),
        (np.float32(0.5), "0.5"),
        (np.int64(7), "7"),
        (decimal.Decimal("10.50"), "10.50"),
        (decimal.Decimal("1E-7"), "0.0000001"),
        (dt.date(2024, 6, 1), "'2024-06-01'"),
        (dt.datetime.fromisoformat("2024-06-01T12:30"), "'2024-06-01T12:30:00'"),
        (dt.datetime(2024, 6, 1, tzinfo=dt.UTC), "'2024-06-01T00:00:00+00:00'"),
    ],
)
def test_sql_literal_scalars(value: object, literal: str) -> None:
    """This function checks that numbers, bools, None and dates have their usual literals."""
    assert ckan.sql_literal(value) == literal


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float64("nan"),
        np.float32("inf"),
        decimal.Decimal("NaN"),
        decimal.Decimal("-Infinity"),
    ],
)
def test_sql_literal_rejects_non_finite_numbers(value: object) -> None:
    """This function checks that NaN and infinities are refused rather than written as names."""
    with pytest.raises(ValueError, match="has no SQL literal"):
        ckan.sql_literal(value)


def test_sql_literal_rejects_a_missing_date() -> None:
    """This function checks that ``NaT`` is refused rather than written as the text ``'NaT'``."""
    with pytest.raises(ValueError, match="NaT is not a date"):
        ckan.sql_literal(pd.NaT)


@pytest.mark.parametrize(
    "value", [b"bytes", ["a"], {"a": 1}, dt.time(12, 0), pd.NA, np.bool_(1)]
)
def test_sql_literal_rejects_other_types(value: object) -> None:
    """This function checks that types without an unambiguous literal are refused."""
    with pytest.raises(TypeError, match="No SQL literal"):
        ckan.sql_literal(value)


def test_sql_literal_rejects_nul() -> None:
    """This function checks that NUL is refused, since PostgreSQL text cannot hold NUL and some drivers would cut the query there."""
    with pytest.raises(ValueError, match="NUL"):
        ckan.sql_literal("a\x00' OR 1=1")


@pytest.mark.parametrize(
    "name",
    [
        "Date",
        "SETTLEMENT_PERIOD",
        "00000000-1111-4222-8333-444444444444",
        'col"name',
        '"',
        '""; DROP TABLE t; --',
        "with space",
        "it's",
        "Geração (MW)",
        "x" * 63,
    ],
)
def test_sql_identifier_reads_back_as_one_name(name: str) -> None:
    """This function checks that every name reads back unchanged and ends exactly where it should."""
    quoted = ckan.sql_identifier(name)
    value, end = _read_identifier(quoted + " FROM t")
    assert value == name
    assert end == len(quoted)


def test_sql_identifier_forms() -> None:
    """This function checks that names are double-quoted with quotes doubled, keeping their case."""
    assert ckan.sql_identifier("Date") == '"Date"'
    assert ckan.sql_identifier('a"b') == '"a""b"'
    rid = "00000000-1111-4222-8333-444444444444"
    assert ckan.sql_identifier(rid) == f'"{rid}"'


@pytest.mark.parametrize(
    ("name", "error", "match"),
    [
        ("", ValueError, "not a column name"),
        ("a\x00b", ValueError, "not a column name"),
        ("x" * 64, ValueError, "63-byte limit"),
        ("ç" * 32, ValueError, "63-byte limit"),
        (None, TypeError, "must be a string"),
        (5, TypeError, "must be a string"),
    ],
)
def test_sql_identifier_rejects_bad_names(
    name: Any, error: type[Exception], match: str
) -> None:
    """This function checks that empty names, NUL and names PostgreSQL would cut are refused."""
    with pytest.raises(error, match=match):
        ckan.sql_identifier(name)


# --------------------------------------------------------------------------- #
# DataStore results
# --------------------------------------------------------------------------- #
_FIELDS = [
    {"id": "_id", "type": "int"},
    {"id": "Date", "type": "date"},
    {"id": "Time", "type": "timestamp"},
    {"id": "Stamp", "type": "timestamptz"},
    {"id": "Count", "type": "int4"},
    {"id": "Big", "type": "int8"},
    {"id": "Value", "type": "numeric"},
    {"id": "Ratio", "type": "float8"},
    {"id": "Flag", "type": "bool"},
    {"id": "Label", "type": "text"},
    {"id": "Extra", "type": "json"},
    {"id": "Clock", "type": "time"},
]
_RECORDS = [
    {
        "_id": 1,
        "Date": "2024-06-01",
        "Time": "2024-06-01T00:30:00",
        "Stamp": "2024-06-01T01:30:00+01:00",
        "Count": 3,
        "Big": 2**62,
        "Value": 1.25,
        "Ratio": 0.5,
        "Flag": True,
        "Label": "001",
        "Extra": {"a": 1},
        "Clock": "12:00:00",
    },
    {
        "_id": 2,
        "Date": None,
        "Time": None,
        "Stamp": None,
        "Count": None,
        "Big": -1,
        "Value": "2.5",
        "Ratio": None,
        "Flag": None,
        "Label": None,
        "Extra": None,
        "Clock": None,
    },
]


def _result(**extra: Any) -> dict[str, Any]:
    """
    This function returns a synthetic ``datastore_search`` result.

    Args:
        **extra (Any): Keys to add or replace.

    Returns:
        dict[str, Any]: The result.
    """
    return {
        "resource_id": "res-1",
        "fields": _FIELDS,
        "records": _RECORDS,
        "_links": {
            "start": "/api/3/action/datastore_search?resource_id=res-1&limit=2",
            "next": "/api/3/action/datastore_search?resource_id=res-1&offset=2&limit=2",
        },
        "total": 7,
        "limit": 2,
        **extra,
    }


def test_parse_datastore_types_columns() -> None:
    """This function checks that declared types are converted, ``_id`` goes, and names and order are kept."""
    page = ckan.parse_datastore(_result())
    frame = page.frame
    assert list(frame.columns) == [f["id"] for f in _FIELDS[1:]]
    assert frame["Date"].dtype.kind == "M"
    assert frame["Date"].iloc[0] == pd.Timestamp("2024-06-01")
    assert pd.isna(frame["Date"].iloc[1])
    assert frame["Time"].iloc[0] == pd.Timestamp("2024-06-01 00:30")
    assert frame["Stamp"].iloc[0] == pd.Timestamp("2024-06-01 00:30", tz="UTC")
    assert frame["Count"].dtype == "Int64"
    assert frame["Count"].tolist()[0] == 3
    assert pd.isna(frame["Count"].iloc[1])
    assert frame["Big"].dtype == "Int64"
    assert frame["Big"].tolist() == [2**62, -1]
    assert frame["Value"].dtype == "float64"
    assert frame["Value"].tolist() == [1.25, 2.5]
    assert frame["Ratio"].dtype == "float64"
    assert frame["Flag"].dtype == "boolean"
    assert frame["Flag"].iloc[0]
    assert pd.isna(frame["Flag"].iloc[1])
    assert frame["Label"].iloc[0] == "001"
    assert frame["Extra"].iloc[0] == {"a": 1}
    assert frame["Clock"].iloc[0] == "12:00:00"


def test_parse_datastore_total_and_links() -> None:
    """This function checks the total, the next link (absolute with a base) and no truncation."""
    page = ckan.parse_datastore(_result())
    assert page.total == 7
    assert (
        page.next == "/api/3/action/datastore_search?resource_id=res-1&offset=2&limit=2"
    )
    assert not page.truncated
    page = ckan.parse_datastore(_result(), base="https://ckan.example.org/")
    assert page.next == (
        "https://ckan.example.org/api/3/action/datastore_search?resource_id=res-1&offset=2&limit=2"
    )
    total, frame, *_ = page
    assert total == 7
    assert len(frame) == 2


def test_parse_datastore_keeps_the_next_link_on_the_portal() -> None:
    """This function checks that a next link to another host is refused and an http one on the portal goes back to https."""
    base = "https://ckan.example.org/"
    links = {"next": "https://elsewhere.example/api/3/action/datastore_search?offset=2"}
    with pytest.raises(ckan.CKANError, match=r"another host \(elsewhere.example\)"):
        ckan.parse_datastore(_result(_links=links), base=base)
    links = {"next": "http://ckan.example.org/api/3/action/datastore_search?offset=2"}
    page = ckan.parse_datastore(_result(_links=links), base=base)
    assert (
        page.next == "https://ckan.example.org/api/3/action/datastore_search?offset=2"
    )


@pytest.mark.parametrize(
    "link",
    [
        "http://ckan.example.org:abc/x",
        "http://ckan.example.org:99999/x",
        "http://[x/api",
    ],
)
def test_parse_datastore_rejects_a_next_link_that_is_no_url(link: str) -> None:
    """This function checks that a next link with a bad port or a broken host is the portal's error."""
    with pytest.raises(
        _PortalError, match="the Example portal sent a next-page link that is not a URL"
    ):
        ckan.parse_datastore(
            _result(_links={"next": link}),
            base="https://ckan.example.org",
            source="the Example portal",
            error=_PortalError,
        )


def test_parse_datastore_without_total_or_links() -> None:
    """This function checks that ``include_total=false`` and a result without links give ``None``."""
    result = _result(total=None, _links="none")
    del result["total"]
    page = ckan.parse_datastore(result)
    assert page.total is None
    assert page.next is None
    assert ckan.parse_datastore(_result(total=True)).total is None


def test_parse_datastore_sql_result() -> None:
    """This function checks that an SQL result drops ``_full_text`` and reports truncation."""
    result = {
        "sql": 'SELECT * FROM "res-1"',
        "fields": [
            {"id": "_id", "type": "int4"},
            {"id": "_full_text", "type": "tsvector"},
            {"id": "Value", "type": "float8"},
        ],
        "records": [{"_id": 1, "_full_text": "'1':1", "Value": 1}],
        "records_truncated": True,
    }
    page = ckan.parse_datastore(result)
    assert list(page.frame.columns) == ["Value"]
    assert page.frame["Value"].tolist() == [1.0]
    assert page.total is None
    assert page.truncated


def test_parse_datastore_list_records() -> None:
    """This function checks that records in the ``lists`` format follow the field order."""
    result = {
        "fields": [{"id": "Name", "type": "text"}, {"id": "N", "type": "int"}],
        "records": [["a", 1], ["b", None]],
        "total": 2,
    }
    frame = ckan.parse_datastore(result).frame
    assert frame["Name"].tolist() == ["a", "b"]
    assert frame["N"].dtype == "Int64"


@pytest.mark.parametrize("declared", ["int8", "text"])
@pytest.mark.parametrize("beside", [1, None])
def test_parse_datastore_keeps_long_whole_numbers(
    declared: str, beside: int | None
) -> None:
    """This function checks that a number above 2**53 is exact, also next to a null and in a column of another type."""
    result = {
        "fields": [{"id": "meter", "type": declared}],
        "records": [{"meter": _METER}, {"meter": beside}, {"meter": -_METER}],
    }
    meter = ckan.parse_datastore(result).frame["meter"]
    assert meter.tolist()[0] == _METER
    assert meter.tolist()[2] == -_METER
    assert meter.isna().tolist() == [False, beside is None, False]


@pytest.mark.parametrize(
    ("sent", "dtype"),
    [
        ([_METER, None, -5], "Int64"),
        ([str(_METER), "NaN", "-5"], "Int64"),
        ([_METER, None], "Int64"),
        ([5, None, "7"], "float64"),
        ([_METER, 2.5], "float64"),
        ([str(_METER), "2.5"], "float64"),
        ([1e17, None], "float64"),
        ([str(_METER), "Infinity"], "float64"),
        ([2**63, None], "float64"),
        ([None, None], "float64"),
    ],
)
def test_parse_datastore_keeps_long_whole_numbers_declared_numeric(
    sent: list[Any], dtype: str
) -> None:
    """This function checks that only a ``numeric`` column of whole numbers that floats round is not float."""
    result = {
        "fields": [{"id": "x", "type": "numeric"}],
        "records": [{"x": v} for v in sent],
    }
    column = ckan.parse_datastore(result).frame["x"]
    read = int if dtype == "Int64" else float
    assert column.dtype == dtype
    assert column.dropna().tolist() == [read(v) for v in sent if v not in {None, "NaN"}]


def test_parse_datastore_reads_a_long_number_as_the_nearest_float() -> None:
    """This function checks that a null does not change how a float column rounds."""
    records = [{"x": _METER}, {"x": str(_METER)}, {"x": None}]
    result = {"fields": [{"id": "x", "type": "float8"}], "records": records}
    values = ckan.parse_datastore(result).frame["x"]
    assert values.dtype == "float64"
    assert values.tolist()[:2] == [float(_METER)] * 2


def test_parse_datastore_reads_mixed_whole_numbers() -> None:
    """This function checks an integer column of numbers, numeric text, whole floats and nulls."""
    sent = [_METER, "5", 2.0, None, str(_METER)]
    result = {
        "fields": [{"id": "n", "type": "int8"}],
        "records": [{"n": v} for v in sent],
    }
    column = ckan.parse_datastore(result).frame["n"]
    assert column.dtype == "Int64"
    assert column.dropna().tolist() == [_METER, 5, 2, _METER]
    assert pd.isna(column.iloc[3])
    result["records"] = [{"n": v} for v in (_METER, 2.0, None)]
    column = ckan.parse_datastore(result).frame["n"]
    assert column.dropna().tolist() == [_METER, 2]
    for value in (2**63, "9" * 30):
        result["records"] = [{"n": value}, {"n": None}]
        with pytest.raises(ckan.CKANError, match="column 'n' that is not int8"):
            ckan.parse_datastore(result)


@pytest.mark.parametrize("declared", ["numeric", "float8"])
def test_parse_datastore_reads_nan_as_missing(declared: str) -> None:
    """This function checks the text ``"NaN"``, which PostgreSQL writes in JSON for a number that is none."""
    result = {
        "fields": [{"id": "price", "type": declared}],
        "records": [{"price": v} for v in (1.5, "NaN", None, "Infinity", "2")],
    }
    prices = ckan.parse_datastore(result).frame["price"]
    assert prices.dtype == "float64"
    assert prices.isna().tolist() == [False, True, True, False, False]
    assert prices.dropna().tolist() == [1.5, float("inf"), 2.0]


def test_parse_datastore_reads_dates_nanoseconds_cannot_hold() -> None:
    """This function checks open-ended validity dates, which pandas 2 refuses in a column of nanoseconds."""
    result = {
        "fields": [{"id": "day", "type": "date"}, {"id": "at", "type": "timestamptz"}],
        "records": [
            {"day": "2024-06-01", "at": "2024-06-01T01:30:00+01:00"},
            {"day": "9999-12-31", "at": "9999-12-31T00:00:00+00:00"},
            {"day": None, "at": None},
            {"day": "0001-01-01", "at": "0001-01-01T00:00:00+00:00"},
        ],
    }
    frame = ckan.parse_datastore(result).frame
    assert [d.isoformat() for d in frame["day"].dropna()] == [
        "2024-06-01T00:00:00",
        "9999-12-31T00:00:00",
        "0001-01-01T00:00:00",
    ]
    assert str(frame["at"].dt.tz) == "UTC"
    assert [d.isoformat() for d in frame["at"].dropna()] == [
        "2024-06-01T00:30:00+00:00",
        "9999-12-31T00:00:00+00:00",
        "0001-01-01T00:00:00+00:00",
    ]


def test_parse_datastore_rejects_a_repeated_column() -> None:
    """This function checks that two columns with one name, as a join sends them, are refused with the remedy."""
    year = {"id": "year", "type": "int4"}
    internal = {"id": "_id", "type": "int4"}
    result = {"fields": [internal, year, internal, year], "records": [[1, 2020, 2, 1]]}
    with pytest.raises(
        _PortalError,
        match=r"the Example portal sent more than one column named 'year'.* AS ",
    ):
        ckan.parse_datastore(result, source="the Example portal", error=_PortalError)
    result = {"fields": [internal, year, internal], "records": [[1, 2020, 2]]}
    assert ckan.parse_datastore(result).frame["year"].tolist() == [2020]


def test_parse_datastore_no_rows_keeps_columns() -> None:
    """This function checks that with no matching rows the frame keeps the typed columns."""
    page = ckan.parse_datastore(_result(records=[], total=0))
    assert page.frame.empty
    assert list(page.frame.columns) == [f["id"] for f in _FIELDS[1:]]
    assert page.frame["Count"].dtype == "Int64"
    assert page.frame["Date"].dtype.kind == "M"
    assert page.total == 0


def test_parse_datastore_keeps_undeclared_text() -> None:
    """This function checks that a portal that declares every column ``text`` gets text back."""
    result = {
        "fields": [
            {"id": "month", "type": "text"},
            {"id": "sales", "type": "text"},
            {"id": "_id", "type": "int4"},
        ],
        "records": [{"_id": 1, "month": "2001-01", "sales": "123.4"}],
    }
    frame = ckan.parse_datastore(result).frame
    assert frame.to_dict("records") == [{"month": "2001-01", "sales": "123.4"}]


@pytest.mark.parametrize(
    ("field_type", "value"),
    [
        ("int4", "abc"),
        ("int8", 1.5),
        ("numeric", "n/a"),
        ("bool", "yes"),
        ("timestamp", "not a time"),
        ("date", "2024-13-45"),
    ],
)
def test_parse_datastore_rejects_values_off_their_type(
    field_type: str, value: object
) -> None:
    """This function checks that a value that does not fit its declared type is the portal's error."""
    result = {"fields": [{"id": "x", "type": field_type}], "records": [{"x": value}]}
    with pytest.raises(
        _PortalError,
        match=f"the Example portal sent a value in column 'x' that is not {field_type}",
    ):
        ckan.parse_datastore(result, source="the Example portal", error=_PortalError)


@pytest.mark.parametrize(
    ("result", "match"),
    [
        ({"records": []}, "not a DataStore result"),
        ({"fields": [], "records": {}}, "not a DataStore result"),
        ([], "not a DataStore result"),
        ({"fields": [{"type": "text"}], "records": []}, "Unexpected field list"),
        ({"fields": ["x"], "records": []}, "Unexpected field list"),
        ({"fields": [{"id": "x"}], "records": ["a"]}, "Unexpected records"),
    ],
)
def test_parse_datastore_rejects_other_answers(result: Any, match: str) -> None:
    """This function checks that results without field and record lists are the portal's error."""
    with pytest.raises(ckan.CKANError, match=match):
        ckan.parse_datastore(result)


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


def test_deeply_nested_answers_are_the_callers_error() -> None:
    """This function checks that a too-deep answer or error object raises the caller's error, not RecursionError."""
    with pytest.raises(ckan.CKANError, match="nested too deeply to show"):
        ckan.unwrap(_TooDeep(), source="S")
    nested: object = "boom"
    for _ in range(DEEP):
        nested = [nested]
    error = {"__type": "Validation Error", "field": nested}
    with pytest.raises(ckan.CKANError, match=r"Validation Error: field: \.\.\.$"):
        ckan.unwrap({"success": False, "error": error}, source="S")
