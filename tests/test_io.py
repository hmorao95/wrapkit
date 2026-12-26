"""This module tests :mod:`wrapkit.io`."""

from __future__ import annotations  # For postponed evaluation of annotations

import dataclasses  # For a retrieval at another time
import datetime as dt  # For the times written to JSON and Excel
import enum  # For a float with a name
import json  # For reading back the JSON output
import shutil  # For finding icacls
import subprocess  # For running icacls, which prints access rights  # ruff: ignore[suspicious-subprocess-import] - runs icacls on test files
import sys  # For the tests of what only Windows does
import tarfile  # For the names in a .tar.gz
from decimal import Decimal  # For the decimal numbers written to JSON
from typing import TYPE_CHECKING, Any  # For the type hints

import pandas as pd  # For the frames written and read back
import pyarrow as pa  # For the Arrow text columns
import pytest  # For parametrize and raises

from wrapkit import (
    io,  # For the module under test
    provenance,  # For the records written beside a file
)

if TYPE_CHECKING:
    from collections.abc import Callable  # For the type of a CSV reader
    from pathlib import Path  # For the tmp_path type hints


@pytest.mark.parametrize(
    ("name", "fmt"),
    [
        ("a.xlsx", "excel"),
        ("a.XLS", "excel"),
        ("a.parquet", "parquet"),
        ("a.json", "json"),
        ("a.csv", "csv"),
        ("a.txt", "csv"),
        ("a.CSV", "csv"),
        ("a.csv.gz", "csv"),
        ("a.csv.bz2", "csv"),
        ("a.csv.tar.xz", "csv"),
        ("a.gz", "csv"),
        ("a.json.gz", "json"),
        ("A.JSON.ZIP", "json"),
        ("a.json.tar", "json"),
        ("a.json.tar.gz", "json"),
        ("a.xlsx.gz", "excel"),
        ("a.parquet.zst", "parquet"),
        ("json.gz", "csv"),
    ],
)
def test_frame_format(name: str, fmt: str) -> None:
    """This function checks that the extension picks the format."""
    assert io.frame_format(name) == fmt


def _frame() -> pd.DataFrame:
    """
    This function returns a frame with a timezone-aware column.

    Returns:
        pd.DataFrame: Two rows.
    """
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC"),
            "value": [1.0, 2.0],
        }
    )


def test_write_each_format(tmp_path: Path) -> None:
    """This function checks that every format round-trips the values."""
    frame = _frame()
    csv = io.write_frame(frame, tmp_path / "a.csv")
    assert pd.read_csv(csv)["value"].tolist() == [1.0, 2.0]
    xlsx = io.write_frame(frame, tmp_path / "a.xlsx")
    back = pd.read_excel(xlsx, sheet_name="data")
    assert back["value"].tolist() == [1.0, 2.0]
    assert frame["date"].dt.tz is not None  # input untouched
    parquet = io.write_frame(frame, str(tmp_path / "a.parquet"))
    assert pd.read_parquet(parquet)["value"].tolist() == [1.0, 2.0]
    js = io.write_frame(frame, tmp_path / "a.json")
    records = json.loads(js.read_text("utf-8"))
    assert records[0]["value"] == 1.0
    assert records[0]["date"].startswith("2024-01-01T00:00:00")


def test_excel_keeps_formula_text_inert(tmp_path: Path) -> None:
    """This function checks that text that starts with ``=`` is stored as text, in cells and headers."""
    import openpyxl  # For reading the cell types of the written workbook

    link = '=HYPERLINK("https://example.invalid/?q="&B2,"open")'
    frame = pd.DataFrame({"=1+1": [link, "plain"], "value": [1.5, 2.0]})
    path = io.write_frame(frame, tmp_path / "a.xlsx")
    sheet = openpyxl.load_workbook(path)["data"]
    cells = [cell for row in sheet.iter_rows() for cell in row]
    assert "f" not in {cell.data_type for cell in cells}
    assert sheet["A1"].value == "=1+1"
    assert sheet["A2"].value == link
    assert sheet["B2"].data_type == "n"
    back = pd.read_excel(path, sheet_name="data")
    assert back["=1+1"].tolist() == [link, "plain"]
    assert back["value"].tolist() == [1.5, 2.0]


def test_write_explicit_format(tmp_path: Path) -> None:
    """This function checks that an explicit format overrides the extension."""
    path = io.write_frame(_frame(), tmp_path / "a.dat", "json")
    assert json.loads(path.read_text("utf-8"))[1]["value"] == 2.0


@pytest.mark.parametrize("name", ["a.xls", "A.XLS"])
def test_write_frame_refuses_xls(tmp_path: Path, name: str) -> None:
    """This function checks that Excel output to a ``.xls`` name is refused, and nothing is written."""
    with pytest.raises(ValueError, match=r"\.xlsx"):
        io.write_frame(pd.DataFrame({"a": [1]}), tmp_path / name)
    assert not (tmp_path / name).exists()


@pytest.mark.parametrize(
    ("name", "fmt", "use"),
    [
        ("a.xlsx.gz", None, ".xlsx"),
        ("a.XLSX.ZIP", None, ".xlsx"),
        ("a.xls.gz", None, ".xlsx"),
        ("a.xlsx.gz", "excel", ".xlsx"),
        ("a.parquet.gz", None, ".parquet"),
    ],
)
def test_write_frame_refuses_compressed_workbooks(
    tmp_path: Path, name: str, fmt: io.FrameFormat | None, use: str
) -> None:
    """This function checks that a name that asks for a compressed Excel or Parquet file is refused."""
    with pytest.raises(ValueError, match=f"use a {use} file name") as caught:
        io.write_frame(pd.DataFrame({"a": [1]}), tmp_path / name, fmt)
    assert name in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_parquet_format_keeps_any_name(tmp_path: Path) -> None:
    """This function checks that a caller who names the Parquet format can use any file name, as with pandas."""
    path = io.write_frame(
        pd.DataFrame({"a": [1]}), tmp_path / "a.parquet.gz", "parquet"
    )
    assert pd.read_parquet(path)["a"].tolist() == [1]


def _mixed() -> pd.DataFrame:
    """
    This function returns a frame of text, integers, floats with a gap, dates and datetimes.

    Returns:
        pd.DataFrame: Three rows, one value with a comma and one with a
        newline, a midnight in the datetime column.
    """
    return pd.DataFrame(
        {
            "name": ["São Tomé", "a,b", "line\nbreak"],
            "count": [1, 2, 300],
            "value": [1.5, float("nan"), 110.0],
            "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
            "time": pd.to_datetime(
                ["2024-01-01 00:00", "2024-01-01 13:30", "2024-01-02 01:00:05"],
                format="ISO8601",
            ),
        }
    )


@pytest.mark.parametrize("name", ["a.csv", "a.json"])
def test_text_output_is_utf8_with_lf(tmp_path: Path, name: str) -> None:
    r"""This function checks that CSV and JSON end lines with ``\n`` on every OS."""
    raw = io.write_frame(_mixed(), tmp_path / name).read_bytes()
    assert b"\n" in raw
    assert b"\r\n" not in raw
    raw.decode("utf-8")


FORMULAS = pd.DataFrame(
    {
        "name": ['=HYPERLINK("https://x.test/","x")', "plain", "@SUM(A1)", None],
        "=total": [1, 2, 3, 4],
        "note": ["-1.5", "--", "+351 21", "\tTAB"],
        "value": [-1.0, 2.0, 3.0, 4.0],
    }
)


def test_csv_warns_about_formula_text_and_keeps_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that formula-like text is written as sent, with a warning naming its columns."""
    path = tmp_path / "out.csv"
    with caplog.at_level("WARNING", logger="wrapkit.io"):
        io.write_frame(FORMULAS, path)
    (message,) = [r.getMessage() for r in caplog.records]
    assert message.startswith("Columns name, =total, note of out.csv hold text")
    assert "formula_guard=True" in message
    back = pd.read_csv(path)
    assert list(back.columns) == list(FORMULAS.columns)
    assert back["name"].iloc[0] == FORMULAS["name"].iloc[0]
    assert io.frame_digest(back) == io.frame_digest(FORMULAS)
    caplog.clear()
    with caplog.at_level("WARNING", logger="wrapkit.io"):
        io.write_frame(pd.DataFrame({"x": ["-1.5", "--", "a"], "y": [-1, 2, 3]}), path)
        io.write_frame(FORMULAS, tmp_path / "out.xlsx")
        io.write_frame(FORMULAS, tmp_path / "out.json")
    assert caplog.records == []


@pytest.mark.parametrize("dtype", ["str", "object"])
@pytest.mark.parametrize("guard", [False, True])
def test_csv_of_an_empty_table(tmp_path: Path, dtype: str, *, guard: bool) -> None:
    """This function checks that a table with a text column and no rows is written, header only."""
    empty = pd.DataFrame({"name": pd.Series([], dtype=dtype), "=v": []})
    path = tmp_path / "empty.csv"
    io.write_frame(empty, path, formula_guard=guard)
    header = "name,'=v" if guard else "name,=v"
    assert path.read_text(encoding="utf-8-sig").splitlines() == [header]


LINK = '=HYPERLINK("https://x.test/")'


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
@pytest.mark.parametrize(
    ("texts", "zone", "written"),
    [
        (["0001-01-01", "0999-05-01"], None, ["0001-01-01", "0999-05-01"]),
        (
            ["0001-01-01", "0999-05-01 04:03:02"],
            None,
            ["0001-01-01 00:00:00", "0999-05-01 04:03:02"],
        ),
        (
            ["0001-01-01", "0999-05-01 04:03:02"],
            "UTC",
            ["0001-01-01 00:00:00+00:00", "0999-05-01 04:03:02+00:00"],
        ),
    ],
    ids=["dates", "times", "zone"],
)
def test_csv_years_have_four_digits(
    tmp_path: Path, unit: str, texts: list[str], zone: str | None, written: list[str]
) -> None:
    """This function checks dates before the year 1000, which pandas 2 writes as ``1-01-01``."""
    dtype: Any = f"M8[{unit}]"
    times = pd.Series([*texts, "2024-01-02", None]).astype(dtype)
    if zone:
        times = times.dt.tz_localize(zone)
    later = written[0].replace("0001-01-01", "2024-01-02")
    frame = pd.DataFrame({"v": range(4), "at": times})
    path = io.write_frame(frame, tmp_path / "a.csv")
    lines = path.read_text("utf-8").splitlines()
    cells = [*written, later, ""]
    assert lines == ["v,at", *(f"{i},{cell}" for i, cell in enumerate(cells))]
    assert io.frame_digest(pd.read_csv(path)) == io.frame_digest(frame)


def test_csv_years_have_four_digits_everywhere(tmp_path: Path) -> None:
    """This function checks early times with a fraction, in a column of categories and as column labels."""
    dtype: Any = "M8[us]"
    times = pd.Series(["0987-06-05 04:03:02.5", "2024-01-02"]).astype(dtype)
    days = pd.Series(["0987-06-05", None]).astype(dtype).astype("category")
    path = io.write_frame(pd.DataFrame({"at": times, "day": days}), tmp_path / "a.csv")
    assert path.read_text("utf-8").splitlines() == [
        "at,day",
        "0987-06-05 04:03:02.500,0987-06-05",
        "2024-01-02 00:00:00.000,",
    ]
    labels = pd.Index(pd.Series(["0001-01-01", "2024-01-02"]).astype(dtype))
    path = io.write_frame(pd.DataFrame([[1, 2]], columns=labels), tmp_path / "b.csv")
    assert path.read_text("utf-8") == "0001-01-01,2024-01-02\n1,2\n"


@pytest.mark.parametrize(
    "column",
    [
        pd.Series([LINK, None], dtype="category"),
        pd.Series([LINK, None], dtype=pd.ArrowDtype(pa.string())),
        pd.Series([LINK, None], dtype="string"),
        pd.Series([LINK, 1], dtype=object),
    ],
    ids=["category", "arrow", "string", "object"],
)
def test_csv_formula_guard_reads_every_text_column(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, column: pd.Series[Any]
) -> None:
    """This function checks the guard and the warning for each type a text column can have."""
    frame = pd.DataFrame({"name": column, "n": pd.Series([1, None], dtype=object)})
    before = frame.copy()
    guarded = io.write_frame(frame, tmp_path / "a.csv", formula_guard=True)
    pd.testing.assert_frame_equal(frame, before)
    assert caplog.records == []
    plain = io.write_frame(frame, tmp_path / "b.csv")
    assert "Columns name of b.csv hold text" in caplog.text
    text = plain.read_text("utf-8")
    assert LINK.replace('"', '""') in text
    # Only the formula changes; the 1 beside the missing value does not turn into 1.0.
    assert guarded.read_text("utf-8") == text.replace("=HYPER", "'=HYPER")


def test_csv_formula_guard_reads_every_level_of_a_header(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks the guard and the warning for a header of two rows."""
    labels = pd.MultiIndex.from_tuples([("=a", "x"), ("b", "@y"), ("c", "z")])
    frame = pd.DataFrame([[1, 2, 3]], columns=labels)
    path = io.write_frame(frame, tmp_path / "a.csv", formula_guard=True)
    assert path.read_text("utf-8") == "'=a,b,c\nx,'@y,z\n1,2,3\n"
    assert frame.columns is labels
    assert caplog.records == []
    io.write_frame(frame, path)
    assert path.read_text("utf-8") == "=a,b,c\nx,@y,z\n1,2,3\n"
    assert "('=a', 'x'), ('b', '@y') of a.csv" in caplog.text


@pytest.mark.parametrize(
    "text",
    [
        "=1+1",
        " =1+1",
        "\ufeff=1+1",
        "\n=1+1",
        "\xa0 @SUM(A1)",
        " -cmd|'/c calc'!A0",
        "\u3000+A1",
        "\uff1d1+1",
        "\uff0bA1",
        "\uff0dA1",
        "\uff20SUM(A1)",
        "\tx",
        "\rx",
        "- Men",
        "+351 21",
    ],
)
def test_csv_formula_guard_finds(tmp_path: Path, text: str) -> None:
    """This function checks the spellings of a formula that the guard finds, in a cell and in a header."""
    frame = pd.DataFrame({text: ["a"], "b": [text]})
    path = io.write_frame(frame, tmp_path / "a.csv", formula_guard=True)
    back = pd.read_csv(path)
    assert back.columns[0] == f"'{text}"
    assert back["b"].tolist() == [f"'{text}"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "-",
        " -- ",
        "-1.5",
        " -1.5 ",
        "\n-1.5",
        "-1,234.5",
        "+1.234,5",
        "-3%",
        "+1e-5",
        "\uff0d",
        "\u3000\uff0d\uff11\uff0e\uff15",
        "a=b",
        " a - b",
        "  - of which: men",
        "\n- first\n- second",
        "\nx",
        "\ufeffx",
        "a@b.pt",
        "'=1",
        "\u22125",
    ],
)
def test_csv_formula_guard_leaves_numbers_and_text_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, text: str
) -> None:
    """This function checks that ordinary numbers and text are neither changed nor reported."""
    frame = pd.DataFrame({"a": [text], "b": ["x"]})
    guarded = io.write_frame(frame, tmp_path / "a.csv", formula_guard=True)
    plain = io.write_frame(frame, tmp_path / "b.csv")
    assert guarded.read_bytes() == plain.read_bytes()
    assert caplog.records == []


def test_csv_formula_guard(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """This function checks that formula_guard prefixes ' to formula-like text and headers, and leaves the frame alone."""
    before = FORMULAS.copy()
    path = tmp_path / "out.csv"
    with caplog.at_level("WARNING", logger="wrapkit.io"):
        io.write_frame(FORMULAS, path, formula_guard=True, record=True)
    assert caplog.records == []
    pd.testing.assert_frame_equal(FORMULAS, before)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "name,'=total,note,value"
    assert lines[1].startswith("\"'=HYPERLINK(")
    assert lines[3] == "'@SUM(A1),3,'+351 21,3.0"
    assert lines[2] == "plain,2,--,2.0"
    back = pd.read_csv(path)
    assert back["note"].tolist() == ["-1.5", "--", "'+351 21", "'\tTAB"]
    strings = pd.DataFrame({"s": pd.array(["=x", "y"], dtype="string")})
    io.write_frame(strings, path, formula_guard=True)
    assert path.read_text(encoding="utf-8") == "s\n'=x\ny\n"


# Numbers that 10 decimals do not hold.
LONG = [
    3.3e-11,
    1e-15,
    1.23456789012e-07,
    0.123456789012345,
    -1 / 3,
    100 / 3,
    5e-324,
    1.2345678901e20,
]


def _json_cells(column: object, tmp_path: Path) -> list[Any]:
    """
    This function writes one column to JSON and returns its cells as ``json.loads`` reads them.

    Args:
        column (object): The cells.
        tmp_path (Path): The folder of the file.

    Returns:
        list[Any]: The cells.
    """
    path = io.write_frame(pd.DataFrame({"a": column}), tmp_path / "a.json")
    return [record["a"] for record in json.loads(path.read_text("utf-8"))]


def _pandas_json(frame: pd.DataFrame) -> str:
    """
    This function returns the JSON text pandas gives a frame, the reference for the layout.

    Args:
        frame (pd.DataFrame): The data.

    Returns:
        str: The text.
    """
    return frame.to_json(orient="records", date_format="iso", indent=2)


@pytest.mark.parametrize(
    "dtype", ["float64", "Float64", "double[pyarrow]", "object", "category"]
)
def test_json_keeps_every_digit(tmp_path: Path, dtype: str) -> None:
    """This function checks that a number in JSON reads back as the same float, and a missing one as null."""
    assert _json_cells(pd.Series([*LONG, None], dtype=dtype), tmp_path) == [*LONG, None]


def test_json_writes_numbers_that_are_not_finite_as_null(tmp_path: Path) -> None:
    """This function checks NaN and the infinities next to a number that needs all its digits."""
    values = [float("nan"), float("inf"), -float("inf"), 1 / 3]
    expected = [None, None, None, 1 / 3]
    assert _json_cells(values, tmp_path) == expected
    assert _json_cells([values], tmp_path) == [expected]


def test_json_keeps_every_digit_inside_a_cell(tmp_path: Path) -> None:
    """This function checks numbers in lists, mappings, arrays and intervals."""
    array = pd.Series([1 / 3, 0.5]).to_numpy()
    cells = [
        [1 / 3, "x", None, (0.5, {"k": [1 / 7]})],
        {"a": 1 / 3, "b": {1: 3.3e-11}},
        array,
        pd.Series([array, array.astype("float32")]).to_numpy(),
        {1 / 3},
        complex(1 / 3, 1),
        "0.3333333333333333",
    ]
    assert _json_cells(pd.Series(cells, dtype=object), tmp_path) == [
        [1 / 3, "x", None, [0.5, {"k": [1 / 7]}]],
        {"a": 1 / 3, "b": {"1": 3.3e-11}},
        [1 / 3, 0.5],
        [[1 / 3, 0.5], [0.3333333433, 0.5]],
        [1 / 3],
        {"imag": 1.0, "real": 1 / 3},
        "0.3333333333333333",
    ]
    (cut,) = _json_cells(pd.arrays.IntervalArray.from_tuples([(0, 1 / 3)]), tmp_path)
    assert (cut["left"], cut["right"], cut["closed"]) == (0.0, 1 / 3, "right")


@pytest.mark.parametrize("dtype", ["float32", "Float32", "float[pyarrow]"])
def test_json_float32_reads_back_as_float32(tmp_path: Path, dtype: str) -> None:
    """This function checks that a float32 number has the digits a float32 needs, no more."""
    column = pd.Series([0.1, 3.3e-11, 16777216.0, 1.2345678e-05], dtype=dtype)
    path = io.write_frame(pd.DataFrame({"a": column}), tmp_path / "a.json")
    texts = [line[8:] for line in path.read_text("utf-8").split("\n") if ":" in line]
    assert texts == ["0.1000000015", "3.3e-11", "16777216.0", "1.2345678e-05"]
    back = pd.Series(_json_cells(column, tmp_path), dtype="float32")
    assert back.tolist() == column.astype("float32").tolist()


@pytest.mark.parametrize("dtype", ["object", "decimal128(20, 15)[pyarrow]"])
def test_json_keeps_decimals(tmp_path: Path, dtype: str) -> None:
    """This function checks Decimal numbers, which pandas 2 writes as numbers and pandas 3 as text."""
    import pyarrow as pa  # For the decimal type of an Arrow column

    numbers = [Decimal("0.100000000000000"), Decimal("0.123456789012345")]
    arrow = pd.ArrowDtype(pa.decimal128(20, 15))
    column = pd.Series(numbers, dtype=dtype if dtype == "object" else arrow)
    cells = _json_cells(column, tmp_path)
    assert [float(cell) for cell in cells] == [0.1, 0.123456789012345]
    kept = pd.DataFrame({"a": column.iloc[:1]})
    path = io.write_frame(kept, tmp_path / "b.json")
    assert path.read_text("utf-8") == _pandas_json(kept)


def test_json_decimals_get_no_digits_of_a_float(tmp_path: Path) -> None:
    """This function checks Decimal numbers that no float holds, which pandas 2 writes as the nearest float."""
    texts = ["588108565953.135", "89352182972487.7", "1234567890123456.78", "0.1"]
    frame = pd.DataFrame({"a": pd.Series([Decimal(t) for t in texts], dtype=object)})
    path = io.write_frame(frame, tmp_path / "a.json")
    records = json.loads(path.read_text("utf-8"), parse_float=Decimal)
    assert [Decimal(record["a"]) for record in records] == [Decimal(t) for t in texts]


def test_json_of_a_float_that_prints_itself_in_another_way(tmp_path: Path) -> None:
    """This function checks subclasses of ``float`` with their own text, which is no number in JSON."""

    class Share(float):
        """This class prints a share in percent."""

        def __str__(self) -> str:
            """This function returns the share in percent."""
            return f"{float(self):.1%}"

    class Level(float, enum.Enum):
        """This class names a number that needs all its digits."""

        LOW = 1 / 3

    cells = pd.Series([Share(1 / 3), Level.LOW], dtype=object)
    assert _json_cells(cells, tmp_path) == [1 / 3, 1 / 3]


def test_json_keeps_times_finer_than_a_millisecond(tmp_path: Path) -> None:
    """This function checks that a time has the digits it needs: three, six or nine."""
    texts = ["2024-07-01 12:00", "2024-07-01 12:00:00.5", "2024-07-01 12:00:00.123456"]
    texts += ["1969-12-31 23:59:59.999999999", "NaT"]
    times = pd.Series(pd.to_datetime(texts, format="ISO8601"))
    expected = [
        "2024-07-01T12:00:00.000",
        "2024-07-01T12:00:00.500",
        "2024-07-01T12:00:00.123456",
        "1969-12-31T23:59:59.999999999",
        None,
    ]
    assert _json_cells(times, tmp_path) == expected
    assert _json_cells(times.astype(object), tmp_path) == expected
    assert _json_cells([[times[2], times.to_numpy()]], tmp_path) == [
        [expected[2], expected]
    ]
    zoned = times.dt.tz_localize("UTC").dt.tz_convert("Europe/Lisbon")
    utc = [text and f"{text}Z" for text in expected]
    assert _json_cells(zoned, tmp_path) == utc
    assert _json_cells(zoned.astype(object), tmp_path) == utc
    back = pd.Series(pd.to_datetime(pd.Series(utc)))
    assert back.dropna().tolist() == zoned.dropna().tolist()


# 1.5 s, minus a day and a microsecond, and a gap, in microseconds.
SHORT = [1_500_000, -86_400_000_001, None]
SHORT_TEXT = ["P0DT0H0M1.500S", "P-2DT23H59M59.999999S", None]


def _durations(values: list[int | None], unit: str) -> pd.Series[Any]:
    """
    This function returns a column of durations held in a given unit.

    Args:
        values (list[int | None]): The durations, in that unit.
        unit (str): ``"s"``, ``"ms"``, ``"us"`` or ``"ns"``.

    Returns:
        pd.Series[Any]: The column.
    """
    dtype: Any = f"m8[{unit}]"
    return pd.Series(pd.array(values, dtype="Int64")).astype(dtype)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_json_durations_in_every_unit(tmp_path: Path, unit: str) -> None:
    """This function checks a day in each unit, which pandas 2 reads as a number of nanoseconds."""
    dtype: Any = f"m8[{unit}]"
    day = pd.Series([pd.Timedelta(days=1), pd.NaT]).astype(dtype)
    assert _json_cells(day, tmp_path) == ["P1DT0H0M0S", None]
    labels = pd.DataFrame([[1]], columns=pd.Index(day[:1]))
    path = io.write_frame(labels, tmp_path / "labels.json")
    assert json.loads(path.read_text("utf-8")) == [{"P1DT0H0M0S": 1}]


@pytest.mark.parametrize(
    "change",
    [
        lambda column: column,
        lambda column: column.astype(object),
        lambda column: column.astype("category"),
        lambda column: column.astype(pd.ArrowDtype(pa.duration("us"))),
    ],
    ids=["numpy", "object", "category", "arrow"],
)
def test_json_durations_in_every_kind_of_column(
    tmp_path: Path, change: Callable[[pd.Series[Any]], pd.Series[Any]]
) -> None:
    """This function checks durations in microseconds with a fraction, a sign and a gap."""
    column = change(_durations(SHORT, "us"))
    assert _json_cells(column, tmp_path) == SHORT_TEXT


def test_json_durations_in_a_cell(tmp_path: Path) -> None:
    """This function checks a list and an array of durations in one cell."""
    held = _durations(SHORT, "us")
    array = held.to_numpy()
    cells = pd.Series([held.tolist(), array, array.reshape(3, 1)], dtype=object)
    rows = [[text] for text in SHORT_TEXT]
    assert _json_cells(cells, tmp_path) == [SHORT_TEXT, SHORT_TEXT, rows]


@pytest.mark.parametrize("dtype", ["m8[us]", object])
def test_json_durations_too_long_for_nanoseconds(tmp_path: Path, dtype: Any) -> None:
    """This function checks durations of 400 years, which pandas writes as others in objects, and pandas 2 always."""
    years = 146_000 * 86_400_000_000
    column = _durations([years, years + 500, -years - 1_500_000], "us")
    texts = ["P146000DT0H0M0S", "P146000DT0H0M0.000500S", "P-146001DT23H59M58.500S"]
    assert _json_cells(column.astype(dtype), tmp_path) == texts
    if pd.__version__ >= "3":  # where pandas writes such a column right
        path = io.write_frame(pd.DataFrame({"a": column}), tmp_path / "own.json")
        assert path.read_text("utf-8") == _pandas_json(pd.DataFrame({"a": column}))
    longest = pd.Series([dt.timedelta.max], dtype=object)
    text = "P999999999DT23H59M59.999999S"
    assert _json_cells(longest, tmp_path) == [text]


def test_json_keeps_column_labels_that_are_times(tmp_path: Path) -> None:
    """This function checks a label with microseconds, next to one without and to other labels."""
    fine = pd.Timestamp("2024-01-01 00:00:00.000001")
    frame = pd.DataFrame([[1, 2, 3, 4]], columns=[fine, dt.date(2024, 1, 2), 1 / 3, 5])
    path = io.write_frame(frame, tmp_path / "a.json")
    assert list(json.loads(path.read_text("utf-8"))[0].items()) == [
        ("2024-01-01T00:00:00.000001", 1),
        ("2024-01-02T00:00:00.000", 2),
        ("0.3333333333333333", 3),
        ("5", 4),
    ]


def _unchanged() -> pd.DataFrame:
    """
    This function returns a frame of many types that pandas writes to JSON without losing anything.

    Returns:
        pd.DataFrame: Three rows, an index that repeats and labels that are
        not all text.
    """
    numbers = [0.1, 1234567.89, 306428.3505424645]
    frame = pd.DataFrame(
        {
            "a/é": ["x/y", 'quote "', None],
            1: numbers,
            2.5: pd.array([1e20, None, 1e-7], dtype="Float64"),
            "small": pd.array([0.1, 1e-9, 2.5], dtype="float32"),
            "int": pd.array([2**62, None, 1], dtype="Int64"),
            "big": [2**64, 1, True],
            "flag": [True, False, True],
            "cat": pd.Categorical(["b", None, "a"]),
            "time": pd.to_datetime(
                ["2024-01-01", "NaT", "2024-01-01 00:00:00.5"], format="ISO8601"
            ),
            "span": pd.to_timedelta([1, 1500, None], unit="us"),
            "cell": [[0.5, {"k": (1, None)}, []], {}, dt.time(1, 2, 3, 4)],
            "day": [dt.date(2024, 1, 1), None, b"bytes"],
        },
        index=[7, 7, 8],
    )
    zoned = pd.to_datetime(["2024-07-01", "NaT", "2024-07-02"]).tz_localize("UTC")
    return frame.assign(zoned=zoned.tz_convert("Europe/Lisbon"))


def test_json_bytes_are_those_of_pandas(tmp_path: Path) -> None:
    """This function checks that data pandas writes exactly gives the bytes pandas gives it."""
    many = _unchanged()
    limits = pd.DataFrame({"a": [-0.0, 1e15, 1e16, 9e-16, 1.7e300]})
    for frame in (many, many.iloc[:0], many[[]], pd.DataFrame(), limits):
        before = frame.copy()
        path = io.write_frame(frame, tmp_path / "a.json")
        assert path.read_bytes() == _pandas_json(frame).encode("ascii")
        pd.testing.assert_frame_equal(frame, before)


def test_json_changes_only_the_cells_that_lost_digits(tmp_path: Path) -> None:
    """This function checks the text around a number and a time that need more digits."""
    frame = _unchanged()
    before = _pandas_json(frame)
    frame.isetitem(1, [0.1, 1234567.89, 1 / 3])
    frame.isetitem(8, [*frame["time"][:2], pd.Timestamp("2024-01-01 00:00:00.000001")])
    copy = frame.copy()
    path = io.write_frame(frame, tmp_path / "a.json")
    expected = before.replace("306428.3505424645", "0.3333333333333333")
    expected = expected.replace("T00:00:00.500", "T00:00:00.000001")
    assert path.read_text("utf-8") == expected
    pd.testing.assert_frame_equal(frame, copy)


def test_json_file_holds_the_data_its_record_names(tmp_path: Path) -> None:
    """This function checks that the digest in the record is that of the data read back from the JSON file."""
    fine = pd.to_datetime(["2024-01-01T00:00:00.000", "2024-01-01T00:00:00.123456"])
    frame = pd.DataFrame(
        {"share": [3.3e-11, 0.123456789012345], "time": fine, "count": [1, 2]}
    ).assign(zoned=fine.tz_localize("Europe/Lisbon"))
    path = io.write_frame(frame, tmp_path / "a.json", record=[])
    digest = provenance.read_record(path).data_sha256
    assert digest == io.frame_digest(frame)
    text = path.read_text("utf-8")
    for back in (
        pd.DataFrame(json.loads(text)),
        pd.read_json(path, precise_float=True, convert_dates=False),
    ):
        parsed = back.assign(
            time=pd.to_datetime(back["time"]), zoned=pd.to_datetime(back["zoned"])
        )
        assert io.frame_digest(parsed) == digest


@pytest.mark.parametrize("value", [0.5, 1 / 3])
def test_json_keeps_the_compression_of_its_name(tmp_path: Path, value: float) -> None:
    """This function checks a ``.gz`` name: one member named after the file, no time of writing."""
    import gzip  # For decompressing the output

    frame = pd.DataFrame({"a": [value]})
    raw = io.write_frame(frame, tmp_path / "a.json.gz", "json").read_bytes()
    assert raw[4:8] == b"\0\0\0\0"  # the gzip header's MTIME field
    assert b"a.json\0" in raw[:32]
    plain = io.write_frame(frame, tmp_path / "a.dat", "json").read_bytes()
    assert gzip.decompress(raw) == plain
    assert json.loads(plain) == [{"a": value}]


def test_json_refuses_duplicate_columns(tmp_path: Path) -> None:
    """This function checks that two columns of one name are refused as pandas refuses them."""
    frame = pd.DataFrame([[1 / 3, 0.5]], columns=["a", "a"])
    with pytest.raises(ValueError, match="columns must be unique for orient='records'"):
        io.write_frame(frame, tmp_path / "a.json")
    assert list(tmp_path.iterdir()) == []


def test_csv_is_utf8(tmp_path: Path) -> None:
    """This function checks that CSV text is UTF-8, whatever the locale."""
    raw = io.write_frame(_mixed(), tmp_path / "a.csv").read_bytes()
    assert "São Tomé".encode() in raw
    assert raw.startswith(b"name,count,value,date,time\n")


def test_gzip_csv_is_reproducible(tmp_path: Path) -> None:
    """This function checks that a ``.gz`` CSV has a zero gzip timestamp and names the destination."""
    import gzip  # For decompressing the output

    path = io.write_frame(_mixed(), tmp_path / "a.csv.gz")
    raw = path.read_bytes()
    assert raw[4:8] == b"\0\0\0\0"  # the gzip header's MTIME field
    assert b"a.csv\0" in raw[:32]  # the original file name, not a temporary one
    assert b"\r\n" not in gzip.decompress(raw)
    assert pd.read_csv(path)["count"].tolist() == [1, 2, 300]


@pytest.mark.parametrize("fmt", ["csv", "json"])
@pytest.mark.parametrize(
    "ending",
    ["zip", "tar", "tar.gz", "TAR.GZ", "tar.xz", "TAR.XZ", "TAR.BZ2", "bz2"],
)
def test_archives_are_reproducible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, ending: str
) -> None:
    """This function checks that a compressed file reads back and does not hold the time of writing."""
    frame = pd.DataFrame({"a": [1, 2]})
    path = tmp_path / f"a.{fmt}.{ending}"
    first = io.write_frame(frame, path).read_bytes()
    _move_clock(monkeypatch)
    assert io.write_frame(frame, path).read_bytes() == first
    back = pd.read_csv(path) if fmt == "csv" else pd.read_json(path)
    assert back["a"].tolist() == [1, 2]
    if ending.lower() == "tar.gz":
        with tarfile.open(path, "r:gz") as archive:
            assert archive.getnames() == [f"a.{fmt}"]
    magic = {"tar.gz": b"\x1f\x8b", "tar.xz": b"\xfd7zXZ", "tar.bz2": b"BZh"}
    assert first.startswith(magic.get(ending.lower(), b""))


def _move_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    This function moves the clocks openpyxl and zipfile read to 2031.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patch after the test.
    """
    import datetime as dt  # For the fake clock
    import gzip  # For its clock
    import time  # For the local-time conversion zipfile uses
    import types  # For the stand-in datetime and time modules
    import zipfile  # For its clock

    import openpyxl.packaging.core  # For the clock of the created time
    import openpyxl.writer.excel  # For the clock of the modified time

    class _Later(dt.datetime):
        """This class is a datetime whose ``now`` is in 2031."""

        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> _Later:
            """
            This method returns a fixed instant in 2031.

            Args:
                tz (dt.tzinfo | None): The time zone.

            Returns:
                _Later: 2031-05-06 07:08:09.
            """
            return cls(2031, 5, 6, 7, 8, 9, tzinfo=tz)

    fake_datetime = types.SimpleNamespace(datetime=_Later, timezone=dt.timezone)
    monkeypatch.setattr(openpyxl.packaging.core, "datetime", fake_datetime)
    monkeypatch.setattr(openpyxl.writer.excel, "datetime", fake_datetime)
    fake_time = types.SimpleNamespace(time=lambda: 1.94e9, localtime=time.localtime)
    monkeypatch.setattr(zipfile, "time", fake_time)
    monkeypatch.setattr(gzip, "time", fake_time)


def _plain_xlsx(frame: pd.DataFrame) -> bytes:
    """
    This function returns the workbook pandas and openpyxl write on their own.

    Args:
        frame (pd.DataFrame): The data.

    Returns:
        bytes: The .xlsx file.
    """
    from io import BytesIO  # For writing in memory

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False)
    return buffer.getvalue()


def test_excel_is_byte_identical_across_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that the same frame gives the same .xlsx bytes at another time."""
    import openpyxl  # For reading the document properties

    frame = _mixed().assign(zoned=_frame()["date"].reindex(range(3)))
    first = io.write_frame(frame, tmp_path / "a.xlsx").read_bytes()
    plain = _plain_xlsx(_mixed())
    _move_clock(monkeypatch)
    # The new clock reaches openpyxl and zipfile: their own output changes.
    assert _plain_xlsx(_mixed()) != plain
    path = io.write_frame(frame, tmp_path / "b.xlsx")
    assert path.read_bytes() == first
    props = openpyxl.load_workbook(path).properties
    assert str(props.created) == str(props.modified) == "2000-01-01 00:00:00"
    assert props.lastModifiedBy is None
    back = pd.read_excel(path, sheet_name="data")
    pd.testing.assert_frame_equal(back, pd.read_excel(tmp_path / "a.xlsx"))
    assert back["name"].tolist() == frame["name"].tolist()
    assert back["time"].tolist() == frame["time"].tolist()
    assert back["zoned"].tolist()[:2] == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
    ]


def test_excel_archive_is_normalised(tmp_path: Path) -> None:
    """This function checks the order, timestamps and attributes of the .xlsx members."""
    import zipfile  # For reading the archive

    path = io.write_frame(_mixed(), tmp_path / "a.xlsx")
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        assert archive.testzip() is None
    names = [info.filename for info in infos]
    assert names == sorted(names)
    assert names[0] == "[Content_Types].xml"
    assert {info.date_time for info in infos} == {(1980, 1, 1, 0, 0, 0)}
    assert {info.compress_type for info in infos} == {zipfile.ZIP_DEFLATED}
    assert {info.create_system for info in infos} == {3}


def test_excel_keeps_columns_of_one_name(tmp_path: Path) -> None:
    """This function checks that a table that repeats a column name is written, each column with its own cells."""
    import openpyxl  # For reading the names as written

    times = _frame()["date"]
    frame = pd.DataFrame({0: [1, 2], 1: times, 2: times.dt.tz_convert("Asia/Tokyo")})
    frame.columns = pd.Index(["value", "value", "value"])
    path = io.write_frame(frame, tmp_path / "a.xlsx")
    rows = list(openpyxl.load_workbook(path)["data"].values)
    assert rows[0] == ("value", "value", "value")
    assert rows[1] == (
        1,
        times[0].replace(tzinfo=None),
        pd.Timestamp("2024-01-01 09:00"),
    )


# Two dates that Excel cannot hold, and its first one.
OLD = [pd.Timestamp(day) for day in ("1850-12-31", "1899-12-31", "1900-01-01")]


@pytest.mark.parametrize(
    "column",
    [
        pd.Series(OLD),
        pd.Series([day.to_pydatetime() for day in OLD], dtype=object),
        pd.Series([day.date() for day in OLD], dtype=object),
        pd.Series(OLD).dt.tz_localize("UTC"),
    ],
    ids=["times", "objects", "dates", "zoned"],
)
def test_excel_writes_dates_before_1900_as_text(
    tmp_path: Path, column: pd.Series[Any]
) -> None:
    """This function checks that dates Excel cannot hold are text, and the others stay dates."""
    frame = pd.DataFrame({"date": column, "gap": [pd.NaT, *OLD[1:]]})
    before = frame.copy()
    path = io.write_frame(frame, tmp_path / "a.xlsx")
    pd.testing.assert_frame_equal(frame, before)
    back = pd.read_excel(path)
    assert back["date"].tolist() == ["1850-12-31", "1899-12-31", OLD[2]]
    assert back["gap"].tolist()[1:] == ["1899-12-31", OLD[2]]
    assert pd.to_datetime(back["date"]).tolist() == OLD


def test_excel_keeps_the_time_of_day_before_1900(tmp_path: Path) -> None:
    """This function checks that a time before 1900 is written in full, in a cell and as a column name."""
    late = pd.Timestamp("1899-12-31 13:30")
    frame = pd.DataFrame({"t": [OLD[0], late, None], late: [1, 2, 3]})
    back = pd.read_excel(io.write_frame(frame, tmp_path / "a.xlsx"))
    assert back["t"].tolist()[:2] == ["1850-12-31 00:00:00", "1899-12-31 13:30:00"]
    assert list(back.columns) == ["t", "1899-12-31 13:30:00"]


def test_excel_reads_back_the_first_days_of_1900(tmp_path: Path) -> None:
    """This function checks the days around 29 February 1900, which Excel counts although it did not exist."""
    frame = pd.DataFrame({"day": pd.date_range("1900-01-01", "1900-03-05")})
    back = pd.read_excel(io.write_frame(frame, tmp_path / "a.xlsx"))
    assert back["day"].tolist() == frame["day"].tolist()


def test_excel_drops_one_time_zone_and_writes_several_as_text(tmp_path: Path) -> None:
    """This function checks zoned times in a column of objects and in the header."""
    utc = pd.Timestamp("2024-01-01", tz="UTC")
    lisbon = pd.Timestamp("2024-07-01", tz="Europe/Lisbon")
    plain = pd.Timestamp("2024-03-01")
    frame = pd.DataFrame(
        {
            "one": pd.Series([lisbon, None, lisbon.to_pydatetime()], dtype=object),
            "two": pd.Series([utc, lisbon, None], dtype=object),
            "both": pd.Series([utc, lisbon, plain], dtype=object),
        }
    )
    before = frame.copy()
    back = pd.read_excel(io.write_frame(frame, tmp_path / "a.xlsx"))
    pd.testing.assert_frame_equal(frame, before)
    assert back["one"].tolist()[::2] == [pd.Timestamp("2024-07-01")] * 2
    texts = ["2024-01-01 00:00:00+00:00", "2024-07-01 00:00:00+01:00"]
    assert back["two"].tolist()[:2] == texts
    assert back["both"].tolist() == [*texts, plain]
    wide = pd.DataFrame([[1]], columns=pd.DatetimeIndex([lisbon]))
    back = pd.read_excel(io.write_frame(wide, tmp_path / "b.xlsx"))
    assert list(back.columns) == [pd.Timestamp("2024-07-01")]


def test_parquet_is_byte_identical(tmp_path: Path) -> None:
    """This function checks that two Parquet writes of a frame match, and record the pyarrow version."""
    import pyarrow as pa  # For the installed version
    import pyarrow.parquet as pq  # For the file metadata

    frame = _mixed().assign(zoned=_frame()["date"].reindex(range(3)))
    first = io.write_frame(frame, tmp_path / "a.parquet").read_bytes()
    second = io.write_frame(frame, tmp_path / "b.parquet").read_bytes()
    assert first == second
    created_by = pq.ParquetFile(tmp_path / "a.parquet").metadata.created_by
    assert pa.__version__ in created_by


def test_parquet_bytes_do_not_hold_the_time_of_retrieval(tmp_path: Path) -> None:
    """This function checks that data fetched again, or read from the cache, give the same Parquet bytes."""
    first = _item(b"a")
    again = dataclasses.replace(
        first, retrieved_at="2026-12-20T09:00:00Z", source="cache"
    )
    raw = set()
    for item in (first, again):
        frame = provenance.attach(pd.DataFrame({"v": [1]}), [item])
        frame.attrs["unit"] = "EUR"
        path = io.write_frame(frame, tmp_path / "a.parquet", record=True)
        raw.add(path.read_bytes())
        assert provenance.retrievals_of(frame) == (item,)
        assert provenance.read_record(path).retrievals == (item,)
    assert len(raw) == 1
    back = pd.read_parquet(path)
    assert back.attrs["unit"] == "EUR"
    assert provenance.retrievals_of(back) == (
        dataclasses.replace(first, retrieved_at="", source="network"),
    )
    # The data read back can be saved with a record of their own.
    copy = io.write_frame(back, tmp_path / "b.csv", record=True)
    assert provenance.read_record(copy).retrievals == provenance.retrievals_of(back)


def test_parquet_leaves_out_attributes_json_cannot_hold(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that such an attribute does not stop the write, and that a warning names it."""
    frame = pd.DataFrame({"v": [1]})
    frame.attrs.update(updated=pd.Timestamp("2026-12-25"), unit="EUR")
    path = io.write_frame(frame, tmp_path / "a.parquet")
    assert pd.read_parquet(path).attrs == {"unit": "EUR"}
    assert "updated" in frame.attrs
    (message,) = [r.getMessage() for r in caplog.records]
    assert "attributes updated of the data" in message
    # Attributes of another shape under wrapkit's name are left as they are.
    frame.attrs = {provenance.ATTR: "x"}
    io.write_frame(frame, path)
    assert pd.read_parquet(path).attrs == {provenance.ATTR: "x"}


@pytest.mark.parametrize("name", ["a.csv", "a.json", "a.parquet", "a.xlsx"])
def test_failed_write_keeps_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """This function checks that a write that fails halfway leaves the old file and no temporary file."""
    kind = io.frame_format(name)

    def broken(frame: pd.DataFrame, path: Path) -> None:
        path.write_text("half a dataset", "utf-8")
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setitem(io._WRITERS, kind, broken)
    path = tmp_path / name
    path.write_text("old", "utf-8")
    with pytest.raises(OSError, match="disk full"):
        io.write_frame(_mixed(), path)
    assert path.read_text("utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_failed_write_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a failing pandas writer leaves no file when there was none."""

    def broken(*args: object, **kwargs: object) -> None:
        msg = "interrupted"
        raise KeyboardInterrupt(msg)

    monkeypatch.setattr(pd.DataFrame, "to_csv", broken)
    with pytest.raises(KeyboardInterrupt):
        io.write_frame(_mixed(), tmp_path / "a.csv")
    assert list(tmp_path.iterdir()) == []


def _refuse_replace(
    monkeypatch: pytest.MonkeyPatch, path: Path, times: int
) -> list[float]:
    """
    This function refuses to replace a file, as Windows does while another program has it open.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patches after the test.
        path (Path): The file.
        times (int): How many attempts fail before the file is free.

    Returns:
        list[float]: The waits asked for so far, in seconds.
    """
    waits: list[float] = []
    left = [times]
    real = type(path).replace

    def refuse(self: Path, target: Path) -> Path:
        if target == path and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Access is denied", str(self))
        return real(self, target)

    monkeypatch.setattr("wrapkit._files._WINDOWS", True)
    monkeypatch.setattr("wrapkit._files.time.sleep", waits.append)
    monkeypatch.setattr(type(path), "replace", refuse)
    return waits


def test_write_waits_for_a_file_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a file open for a moment, in a virus scanner say, is still replaced."""
    path = tmp_path / "a.csv"
    path.write_text("old", "utf-8")
    waits = _refuse_replace(monkeypatch, path, 3)
    io.write_frame(_mixed(), path)
    assert len(waits) == 3
    assert pd.read_csv(path)["count"].tolist() == [1, 2, 300]
    assert [p.name for p in tmp_path.iterdir()] == ["a.csv"]


def test_write_to_a_file_that_stays_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks a file open in Excel: a clear error within a second, and nothing changed."""
    path = tmp_path / "a.xlsx"
    path.write_text("old", "utf-8")
    waits = _refuse_replace(monkeypatch, path, 1_000)
    with pytest.raises(PermissionError, match="open in another program") as caught:
        io.write_frame(_mixed(), path, record=[])
    assert caught.value.filename == str(path)
    assert ".wrapkit-" not in str(caught.value)
    assert 0 < sum(waits) <= 1.0
    assert path.read_text("utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.xlsx"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_write_while_a_reader_has_the_file_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks a real reader: the write waits until it closes the file, or raises."""
    path = io.write_frame(_mixed(), tmp_path / "a.csv", record=[])
    before = path.read_bytes()
    names = sorted(p.name for p in tmp_path.iterdir())
    monkeypatch.setattr("wrapkit._files.time.sleep", lambda _: None)
    with path.open("rb"), pytest.raises(PermissionError, match=r"a\.csv"):
        io.write_frame(_frame(), path, record=[])
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == names
    with path.open("rb") as reader:
        # The reader closes the file while the write waits for the first time.
        monkeypatch.setattr("wrapkit._files.time.sleep", lambda _: reader.close())
        io.write_frame(_frame(), path, record=[])
    assert pd.read_csv(path)["value"].tolist() == [1.0, 2.0]
    assert sorted(p.name for p in tmp_path.iterdir()) == names


def test_write_in_a_folder_that_refuses_new_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a folder without the right to write is a clear error at once, not a hang."""
    path = tmp_path / "a.csv"
    path.write_text("old", "utf-8")
    tried: list[str] = []

    def refuse(folder: object, *_args: object, **_kwargs: object) -> None:
        tried.append(str(folder))
        if len(tried) > 100:
            pytest.fail("still trying other names")
        raise PermissionError(13, "Access is denied", str(folder))

    monkeypatch.setattr("os.mkdir", refuse)
    with pytest.raises(PermissionError, match="Cannot create a file") as caught:
        io.write_frame(_mixed(), path, record=[])
    assert len(tried) == 1
    assert caught.value.filename == str(tmp_path)
    assert path.read_text("utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["a.csv"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows access rights")
def test_a_written_file_has_the_access_rights_of_its_folder(tmp_path: Path) -> None:
    """This function checks that others who may read the folder may read the file, as with any file made there."""
    folder = tmp_path / "shared"
    folder.mkdir()
    # Everyone may read the folder and what is in it (S-1-1-0 is Everyone).
    icacls = shutil.which("icacls") or "icacls"
    grant = [icacls, str(folder), "/grant", "*S-1-1-0:(OI)(CI)R"]
    subprocess.run(grant, check=True, capture_output=True)  # ruff: ignore[subprocess-without-shell-equals-true] - icacls, no shell
    plain = folder / "plain.csv"
    plain.write_text("x", "utf-8")
    written = io.write_frame(_mixed(), folder / "a.csv", record=[])
    rights = []
    for file in (plain, written, provenance.record_path(written)):
        done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - icacls, no shell
            [icacls, str(file)], check=True, capture_output=True
        )
        rights.append(done.stdout.replace(str(file).encode("mbcs"), b"").count(b"(I)"))
    assert rights[0] > 1
    assert len(set(rights)) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no file modes")
def test_a_file_written_again_keeps_its_mode(tmp_path: Path) -> None:
    """This function checks the modes of a new file, of one written again and of their records."""
    plain = tmp_path / "plain.csv"
    plain.write_text("x", "utf-8")
    usual = plain.stat().st_mode
    path = tmp_path / "a.csv"
    record = provenance.record_path(path)
    io.write_frame(_mixed(), path, record=[])
    assert (path.stat().st_mode, record.stat().st_mode) == (usual, usual)
    for mode in (0o600, 0o664):
        path.chmod(mode)
        io.write_frame(_mixed(), path, record=[])
        assert path.stat().st_mode & 0o777 == mode
        assert record.stat().st_mode & 0o777 == mode


def test_write_replaces_existing_file(tmp_path: Path) -> None:
    """This function checks that a write replaces an existing file and leaves only it."""
    path = tmp_path / "a.csv"
    path.write_text("old", "utf-8")
    io.write_frame(_mixed(), path)
    assert pd.read_csv(path)["count"].tolist() == [1, 2, 300]
    assert [p.name for p in tmp_path.iterdir()] == ["a.csv"]


def test_frame_digest_ignores_row_and_column_order() -> None:
    """This function checks that shuffling rows, columns and the index keeps the digest."""
    frame = _mixed()
    shuffled = frame.iloc[[2, 0, 1], [3, 1, 4, 0, 2]].set_axis([7, 8, 9])
    assert io.frame_digest(shuffled) == io.frame_digest(frame)


def test_frame_digest_survives_csv_round_trip(tmp_path: Path) -> None:
    """This function checks that a frame and the CSV read back from it have the same digest."""
    frame = _mixed()
    back = pd.read_csv(io.write_frame(frame, tmp_path / "a.csv"))
    assert back["date"].dtype != frame["date"].dtype  # the dates came back as text
    assert io.frame_digest(back) == io.frame_digest(frame)
    parsed = pd.read_csv(tmp_path / "a.csv", parse_dates=["date", "time"])
    assert io.frame_digest(parsed) == io.frame_digest(frame)


def test_frame_digest_survives_parquet_round_trip(tmp_path: Path) -> None:
    """This function checks that a frame and the Parquet read back from it have the same digest."""
    frame = _mixed().assign(zoned=_frame()["date"].reindex(range(3)))
    frame["count"] = frame["count"].astype("Int64")
    frame["name"] = frame["name"].astype("string")
    back = pd.read_parquet(io.write_frame(frame, tmp_path / "a.parquet"))
    assert io.frame_digest(back) == io.frame_digest(frame)


# Times of which only some have a fraction of a second.
MIXED = [pd.Timestamp("2024-07-01 12:00:00.5"), pd.Timestamp("2024-07-02")]


def _read_text(path: Path) -> pd.DataFrame:
    """
    This function reads a CSV with its codes as text.

    Args:
        path (Path): The file.

    Returns:
        pd.DataFrame: The data.
    """
    return pd.read_csv(path, dtype={"v": str}, keep_default_na=False, na_values=[""])


def _read_float32(path: Path) -> pd.DataFrame:
    """
    This function reads a CSV with ``float32`` numbers.

    Args:
        path (Path): The file.

    Returns:
        pd.DataFrame: The data.
    """
    return pd.read_csv(path, dtype={"v": "float32"})


def _read_long_integers(path: Path) -> pd.DataFrame:
    """
    This function reads a CSV with long integers and gaps.

    Args:
        path (Path): The file.

    Returns:
        pd.DataFrame: The data.
    """
    return pd.read_csv(path, dtype={"v": "Int64"})


def _read_long_numbers(path: Path) -> pd.DataFrame:
    """
    This function reads a CSV with every digit of its numbers, which pandas does by default since 3.1.

    Args:
        path (Path): The file.

    Returns:
        pd.DataFrame: The data.
    """
    if tuple(map(int, pd.__version__.split(".")[:2])) >= (3, 1):
        return pd.read_csv(path)
    return pd.read_csv(path, float_precision="round_trip")


def _read_times(path: Path) -> pd.DataFrame:
    """
    This function reads a CSV and parses its times.

    Args:
        path (Path): The file.

    Returns:
        pd.DataFrame: The data.
    """
    back = pd.read_csv(path)
    return back.assign(v=pd.to_datetime(back["v"], format="ISO8601"))


def _read_zoned_times(path: Path) -> pd.DataFrame:
    """
    This function reads a CSV and parses its times in a local zone.

    Args:
        path (Path): The file.

    Returns:
        pd.DataFrame: The data.
    """
    back = pd.read_csv(path)
    return back.assign(v=pd.to_datetime(back["v"], utc=True, format="ISO8601"))


@pytest.mark.parametrize(
    ("column", "read"),
    [
        (pd.Series(["01", "NA", "True", None]), _read_text),
        (pd.Series([0.1, 0.5], dtype="float32"), _read_float32),
        (pd.Series([2**62 + 1, None, 3], dtype="Int64"), _read_long_integers),
        (pd.Series([i / 7 for i in range(500)]), _read_long_numbers),
        (
            pd.Series(pd.date_range("2024-07-01", periods=3, tz="Europe/Lisbon")),
            _read_zoned_times,
        ),
        (pd.Series(MIXED).dt.tz_localize("Europe/Lisbon"), _read_zoned_times),
        (
            pd.Series([time.tz_localize("UTC") for time in MIXED], dtype=object),
            _read_zoned_times,
        ),
        (pd.Series(MIXED), _read_times),
        (pd.Series(MIXED, dtype=object), _read_times),
        (pd.Series(OLD, dtype=object), _read_times),
    ],
    ids=[
        "codes",
        "float32",
        "long integers",
        "long numbers",
        "local times",
        "local times, some with fractions",
        "zoned objects, some with fractions",
        "some with fractions",
        "objects, some with fractions",
        "midnights",
    ],
)
def test_frame_digest_of_a_csv_read_as_documented(
    tmp_path: Path, column: pd.Series[Any], read: Callable[[Path], pd.DataFrame]
) -> None:
    """This function checks the way of reading a CSV that the docstring gives for each kind of column."""
    count = pd.Series(range(len(column))).where(lambda n: n != 1)  # with a gap
    frame = pd.DataFrame({"n": count, "v": column})
    path = io.write_frame(frame, tmp_path / "a.csv")
    assert io.frame_digest(read(path)) == io.frame_digest(frame)


@pytest.mark.parametrize(
    "dtype",
    ["float64", "Int64", "boolean", "object", "string", "category", "M8[ns, UTC]"],
)
def test_frame_digest_of_a_column_without_values(tmp_path: Path, dtype: str) -> None:
    """This function checks that a column that is all missing gives one digest, whatever its type."""
    gaps = pd.Series([None, None], dtype=dtype)
    for frame in (pd.DataFrame({"k": [1, 2], "v": gaps}), pd.DataFrame({"v": gaps})):
        digest = io.frame_digest(frame)
        back = pd.read_csv(io.write_frame(frame, tmp_path / "a.csv"))
        assert io.frame_digest(back) == digest
        back = pd.read_parquet(io.write_frame(frame, tmp_path / "a.parquet"))
        assert io.frame_digest(back) == digest


def test_frame_digest_ignores_int_float_flip() -> None:
    """This function checks that ``110`` and ``110.0`` give the same digest."""
    assert io.frame_digest(pd.DataFrame({"a": [110, 2]})) == io.frame_digest(
        pd.DataFrame({"a": [110.0, 2.0]})
    )


def test_frame_digest_changes_with_a_value() -> None:
    """This function checks that changing one value, or a column name, changes the digest."""
    frame = _mixed()
    changed = frame.copy()
    changed.loc[1, "value"] = 2.5
    renamed = frame.rename(columns={"value": "values"})
    digests = {io.frame_digest(f) for f in (frame, changed, renamed)}
    assert len(digests) == 3


def test_frame_digest_canonical_form() -> None:
    """This function pins the canonical text :func:`wrapkit.io.frame_digest` hashes."""
    import hashlib  # For the expected digest

    frame = pd.DataFrame(
        {
            "b": [True, None, False],
            "a": [1e20, 0.1, -0.0],
            "c": pd.to_datetime(
                ["2024-01-01 00:00", "2024-07-01 12:00:00.5", "NaT"], format="ISO8601"
            ).tz_localize("Europe/Lisbon"),
            "d": pd.to_datetime(["2024-01-01", "NaT", "2024-01-03"]),
            "e": ["x", pd.NA, '"q",\n'],
            "f": [float("inf"), 3, pd.Timestamp("2024-01-01 00:00:00.000000001")],
        }
    )
    lines = [
        '["a","b","c","d","e","f"]',
        '["100000000000000000000","true","2024-01-01 00:00:00+00:00","2024-01-01","x","inf"]',
        '["0.1","","2024-07-01 11:00:00.500000+00:00","","","3"]',
        '["0","false","","2024-01-03","\\"q\\",\\n","2024-01-01 00:00:00.000000001"]',
    ]
    text = "\n".join([lines[0], *sorted(lines[1:])])
    expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert io.frame_digest(frame) == expected


def test_frame_digest_other_values() -> None:
    """This function checks the text of values that are neither numbers nor timestamps."""
    import hashlib  # For the expected digest

    frame = pd.DataFrame({"a": [[1, 2], "é"]})
    text = '["a"]\n["[1, 2]"]\n["\\u00e9"]'
    assert io.frame_digest(frame) == hashlib.sha256(text.encode()).hexdigest()
    empty = pd.DataFrame(columns=["b", "a"])
    expected = hashlib.sha256(b'["a","b"]').hexdigest()
    assert io.frame_digest(empty) == expected


def _array(values: list[Any], dtype: str | None = None) -> Any:
    """
    This function returns a numpy array, as a list in a Parquet file reads back.

    Args:
        values (list[Any]): The values.
        dtype (str | None): Their type.

    Returns:
        Any: The array.
    """
    return pd.Series(values, dtype=dtype).to_numpy()


def test_frame_digest_reads_all_of_a_long_array(tmp_path: Path) -> None:
    """This function checks that arrays of over 1,000 values, which numpy's text shortens, are hashed in full."""
    numbers = list(range(3000))
    other = [*numbers[:1500], -1, *numbers[1501:]]
    nested = [
        (_array(numbers), _array(other)),
        ([1, _array(numbers)], [1, _array(other)]),
        ({"a": (_array(numbers),)}, {"a": (_array(other),)}),
        (_array([_array(numbers), 1], "object"), _array([_array(other), 1], "object")),
        (_array(numbers).reshape(50, 60), _array(other).reshape(50, 60)),
    ]
    for one, two in nested:
        digests = {io.frame_digest(pd.DataFrame({"c": [cell]})) for cell in (one, two)}
        assert len(digests) == 2
    # Written as the list of its values, so a long list survives Parquet.
    lists = pd.DataFrame({"c": [numbers, other]})
    back = pd.read_parquet(io.write_frame(lists, tmp_path / "a.parquet"))
    assert not isinstance(back["c"].iloc[0], list)
    assert io.frame_digest(back) == io.frame_digest(lists)


def test_frame_digest_at_the_length_where_numpy_shortens_arrays() -> None:
    """This function pins the digests of arrays of 1,000 values, as wrapkit 0.11.9 gave it, and of 1,001."""
    digests = [
        io.frame_digest(pd.DataFrame({"c": [cell]}))
        for count in (1000, 1001)
        for cell in (_array(list(range(count))), list(range(count)))
    ]
    assert digests == [
        "3bd00105bd1544637cc0c0774bbab68025e9c530bcf446a4fecfd188877e8d9b",
        "575a623d84ad6919cd4174547497dadab10ffd95e5df73e99ab779fa61aa3d14",
        "faa17c2015dadb9441040bd044dde7f3a04fda85818a16ae7d44b29d58f8f174",
        "faa17c2015dadb9441040bd044dde7f3a04fda85818a16ae7d44b29d58f8f174",
    ]


def test_frame_digest_of_a_short_array_is_the_text_of_numpy() -> None:
    """This function pins the digest of an array of up to 1,000 values, which published digests rely on."""
    import hashlib  # For the expected digest

    cells = [_array([1, 2]), _array([0.1234567891, 0.5]), [_array(["x", "y"])]]
    rows = [json.dumps([str(cell)], separators=(",", ":")) for cell in cells]
    assert rows[1] == '["[0.12345679 0.5       ]"]'
    text = "\n".join(['["c"]', *sorted(rows)])
    digest = io.frame_digest(pd.DataFrame({"c": pd.Series(cells, dtype=object)}))
    assert digest == hashlib.sha256(text.encode()).hexdigest()


def test_frame_digest_refuses_duplicate_columns() -> None:
    """This function checks that duplicate column names are refused."""
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="unique column names"):
        io.frame_digest(frame)


def _item(content: bytes) -> provenance.Retrieval:
    """
    This function builds a retrieval of one answer.

    Args:
        content (bytes): The answer's body.

    Returns:
        provenance.Retrieval: The record.
    """
    return provenance.retrieval(
        "GET",
        "https://api.example.org/v1/x",
        [("code", "A")],
        status=200,
        headers={},
        content=content,
        retrieved_at="2026-12-19T10:00:00Z",
    )


def test_write_frame_record_from_attached_retrievals(tmp_path: Path) -> None:
    """This function checks record=True: the record holds the frame's retrievals, hashes and shape."""
    frame = pd.DataFrame({"date": ["2024-01-01"], "value": [1.5]})
    provenance.attach(frame, [_item(b"a")])
    path = io.write_frame(frame, tmp_path / "d.csv", record=True)
    saved = provenance.read_record(path)
    assert saved.retrievals == (_item(b"a"),)
    assert saved.data_sha256 == io.frame_digest(frame)
    assert saved.rows == 1
    assert saved.columns == {"date": str(frame["date"].dtype), "value": "float64"}
    assert saved.file == "d.csv"


def test_write_frame_record_from_given_retrievals(tmp_path: Path) -> None:
    """This function checks a record built from retrievals the caller passes."""
    frame = pd.DataFrame({"value": [1]})
    path = io.write_frame(frame, tmp_path / "d.parquet", record=iter([_item(b"b")]))
    assert provenance.read_record(path).retrievals == (_item(b"b"),)


def test_write_frame_without_record_writes_no_record(tmp_path: Path) -> None:
    """This function checks that the record file is written only on request."""
    path = io.write_frame(pd.DataFrame({"value": [1]}), tmp_path / "d.csv")
    assert not provenance.record_path(path).exists()


def test_write_frame_warns_about_a_record_it_leaves_behind(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks the warning when a file with a record is replaced without a new one."""
    path = io.write_frame(pd.DataFrame({"v": [1]}), tmp_path / "d.csv", record=[])
    io.write_frame(pd.DataFrame({"v": [1]}), path)  # the same bytes
    assert caplog.records == []
    io.write_frame(pd.DataFrame({"v": [2]}), path)
    (message,) = [r.getMessage() for r in caplog.records]
    assert message.startswith(
        "The provenance record d.csv.provenance.json does not describe d.csv"
    )
    assert "write_record" in message
    provenance.write_record(path, [])  # as after a wrapper's own to_csv
    caplog.clear()
    io.write_frame(pd.DataFrame({"v": [2]}), path)
    assert caplog.records == []
    io.write_frame(pd.DataFrame({"v": [2]}), path, record=[])
    assert caplog.records == []


def test_write_frame_warns_about_times_a_parquet_file_did_not_keep(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks a record made from a Parquet file read back, and the way to keep the times."""
    item = _item(b"a")
    frame = provenance.attach(pd.DataFrame({"v": [1]}), [item])
    raw = io.write_frame(frame, tmp_path / "raw.parquet", record=True)
    back = pd.read_parquet(raw)
    assert caplog.records == []
    path = io.write_frame(back, tmp_path / "d.csv", record=True)
    (message,) = [r.getMessage() for r in caplog.records]
    assert message.startswith("The provenance record of d.csv does not say when 1 of")
    assert [r.retrieved_at for r in provenance.read_record(path).retrievals] == [""]
    caplog.clear()
    known = provenance.read_record(raw).retrievals
    io.write_frame(back, path, record=known)
    assert caplog.records == []
    assert provenance.read_record(path).retrievals == (item,)


def test_write_frame_record_refused_before_writing(tmp_path: Path) -> None:
    """This function checks that a frame the record refuses leaves no data file."""
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="unique column names"):
        io.write_frame(frame, tmp_path / "d.csv", record=True)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["d.csv", "d.xlsx", "d.parquet", "d.json"])
def test_write_frame_missing_folder_gives_pandas_message(
    tmp_path: Path, name: str
) -> None:
    """This function checks the missing-folder error wrappers show their users."""
    target = tmp_path / "nodir" / name
    with pytest.raises(
        OSError, match=r"^Cannot save file into a non-existent directory: '"
    ) as caught:
        io.write_frame(pd.DataFrame({"value": [1]}), target)
    assert str(target.parent) in str(caught.value)
    assert list(tmp_path.iterdir()) == []
