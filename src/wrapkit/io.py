"""
This module writes a DataFrame to CSV, Excel, Parquet or JSON, chosen by file extension.

The wrappers' ``to_csv`` / ``to_excel`` / ``to_parquet`` / ``to_json`` methods
and their CLIs' ``--out`` flag all route through :func:`write_frame`, so every
wrapper writes the same way: no index, an Excel sheet named ``data`` with
timezone-naive datetimes (Excel has no time zones), and JSON as a list of
records with ISO dates.

Text that starts with ``=`` is written to Excel as text, never as a formula:
the data comes from third-party APIs, and a formula such as ``=HYPERLINK(...)``
or ``=WEBSERVICE(...)`` in a cell could send the sheet's contents elsewhere
when the file is opened.
"""

from __future__ import annotations  # For postponed evaluation of annotations

from pathlib import Path  # For the destination path and its suffix
from typing import Literal  # For the FrameFormat type

import pandas as pd  # For the DataFrame and its Excel writer

__all__ = ["FrameFormat", "frame_format", "write_frame"]

#: The formats :func:`write_frame` writes.
FrameFormat = Literal["csv", "excel", "parquet", "json"]


def frame_format(path: str | Path) -> FrameFormat:
    """
    This function picks the output format from a file name.

    Args:
        path (str | Path): The destination.

    Returns:
        FrameFormat: ``excel`` for ``.xlsx``/``.xls``, ``parquet`` for
        ``.parquet``, ``json`` for ``.json``, otherwise ``csv``. A ``.xls``
        name is still refused when written (see :func:`write_frame`).
    """
    suffix = Path(path).suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return "excel"
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".json":
        return "json"
    return "csv"


def write_frame(
    frame: pd.DataFrame, path: str | Path, fmt: FrameFormat | None = None
) -> Path:
    """
    This function writes ``frame`` to ``path``.

    Args:
        frame (pd.DataFrame): The data.
        path (str | Path): The destination; its parent must exist.
        fmt (FrameFormat | None): The format, or ``None`` to choose by
            extension (see :func:`frame_format`).

    Returns:
        Path: The path written.

    Raises:
        ValueError: For Excel output to a ``.xls`` name. The file would be
            written as ``.xlsx`` (the only Excel format openpyxl writes), and
            Excel warns about such a file when it is opened.
    """
    path = Path(path)
    kind = fmt or frame_format(path)
    if kind == "excel" and path.suffix.lower() == ".xls":
        msg = (
            f"Cannot write {path.name}: Excel output is written in the .xlsx "
            "format; use a .xlsx file name."
        )
        raise ValueError(msg)
    if kind == "excel":
        out = frame.copy()
        for col in out.columns:
            if getattr(out[col].dtype, "tz", None) is not None:
                out[col] = out[col].dt.tz_localize(None)
        _write_excel(out, path)
    elif kind == "parquet":
        frame.to_parquet(path, index=False)
    elif kind == "json":
        frame.to_json(path, orient="records", date_format="iso", indent=2)
    else:
        frame.to_csv(path, index=False)
    return path


def _write_excel(frame: pd.DataFrame, path: Path) -> None:
    """
    This function writes ``frame`` to an ``.xlsx`` sheet named ``data``, formulas kept as text.

    openpyxl stores any string that starts with ``=`` as a formula, and so
    does xlsxwriter, which pandas would pick instead when it is installed. The
    engine is fixed to openpyxl, a dependency, and every cell it marked as a
    formula, header included, is turned back into the text it came from.

    Args:
        frame (pd.DataFrame): The data, without time zones.
        path (Path): The destination.
    """
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="data")
        for row in writer.sheets["data"].iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"
