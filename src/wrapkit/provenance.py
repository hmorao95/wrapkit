r"""
This module records where downloaded data came from: what was requested, when, and what came back.

A replication package has to say which data a paper used. For data pulled from
an API that means more than the name of the source: the series and the
parameters asked for, the date they were retrieved (the access date a data
citation needs) and a fingerprint of what the server sent. Statistical offices
revise their figures, so the same request made a year later may return
different numbers; the fingerprint, a SHA-256 hash of the raw answer, shows
whether the data a replicator downloads are the data the paper used.

Every answer a client receives can be described by a :class:`Retrieval`: the
method, the URL and query parameters (with secret ones such as API keys left
out), a hash of any request body, the status code, the retrieval time in UTC,
the hash and size of the answer, the server's ``Last-Modified`` and ``ETag``
headers and whether the answer came from the network, the disk cache or a
stored snapshot. :func:`retrieval` builds one from a request and its answer, a
:class:`Recorder` keeps the ones a client made in order, and :func:`attach`
stores them in a DataFrame's ``attrs`` so they travel with the data
(:func:`retrievals_of` reads them back). A Parquet file keeps them without
their times (see :func:`~wrapkit.io.write_frame`); the record beside it has
the times.

When a frame is saved, :func:`write_record` writes a small JSON file next to
it (``data.csv`` gets ``data.csv.provenance.json``) with the hash of the saved
file, its row count and column types, the Python and package versions that
produced it, and the retrievals behind it. :func:`read_record` reads such a
file back as a :class:`Record`. The file is plain, indented JSON with ``\n``
line endings on every system, so it can be committed with the package and
compared between runs.
"""

from __future__ import annotations  # For postponed evaluation of annotations

import dataclasses  # For the frozen Retrieval and Record classes
import hashlib  # For the SHA-256 hashes of bodies, answers and data files
import importlib.metadata  # For the installed package versions
import json  # For hashing request bodies and the record file
import logging  # For the warning about requests whose time is not known
import os  # For telling Windows, where a file takes the rights of its folder
import platform  # For the Python version in the environment
import re  # For the pattern a retrieval time must match
import shutil  # For giving a record the access rights of its data file
import sys  # For the platform name in the environment
import threading  # For the lock that guards a Recorder
from collections.abc import Mapping  # For telling header and body mappings apart
from datetime import UTC, datetime  # For the current UTC time and its validation
from pathlib import Path  # For the data and record paths
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    cast,
    get_args,
)  # For type hints and casts
from urllib.parse import unquote_plus  # For decoding query parameter names

from wrapkit._files import (
    retry_while_in_use,  # For reading a data file another program has open
    write_atomic,  # For writing a record in full or not at all
)
from wrapkit._urls import without_user_info  # For leaving a password out of a URL

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable  # For parameter type hints

    import pandas as pd  # For the DataFrame type hints

__all__ = [
    "ATTR",
    "RECORD_SUFFIX",
    "SCHEMA",
    "Record",
    "Recorder",
    "Retrieval",
    "Source",
    "attach",
    "environment",
    "read_record",
    "record_matches",
    "record_path",
    "retrieval",
    "retrievals_of",
    "session_recorder",
    "utc_now",
    "write_record",
]

#: Version of the record layout; :func:`read_record` refuses any other.
SCHEMA: int = 1

#: Where an answer came from: the server, the disk cache or a stored snapshot.
Source = Literal["network", "cache", "snapshot"]

#: Key of a DataFrame's ``attrs`` entry that holds its retrievals.
ATTR: str = "wrapkit.provenance"

#: What :func:`record_path` appends to a data file's name.
RECORD_SUFFIX: str = ".provenance.json"

# What a refused write says: of a folder, and of the file to replace.
CANNOT_CREATE = "Cannot create a file in this folder"
CANNOT_REPLACE = (
    "Cannot replace the file: it is open in another program, or you may not write to it"
)

# The logger of the warning about requests whose time is not known.
_LOGGER = logging.getLogger("wrapkit.provenance")

# The format of a retrieval time: ISO 8601 in UTC, to the second.
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_TIME_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

# The packages whose versions environment() reports, when installed.
_PACKAGES = ("wrapkit", "pandas", "numpy", "pyarrow", "requests", "httpx", "polars")


@dataclasses.dataclass(frozen=True)
class Retrieval:
    """
    This class describes one HTTP answer a client received.

    Attributes:
        method (str): The HTTP method, in upper case.
        url (str): The request URL, without the query parameters named secret.
        params (tuple[tuple[str, str], ...]): The query parameters in the order
            they were sent, values as text, secret ones left out.
        body_sha256 (str | None): SHA-256 hex digest of the request body, or
            ``None`` when there was none.
        status (int): The HTTP status code.
        retrieved_at (str): When the answer was received, ISO 8601 in UTC to
            the second (``"2026-12-19T10:15:30Z"``). Empty when it is not
            known, as for data read from a Parquet file.
        content_sha256 (str): SHA-256 hex digest of the raw answer bytes.
        size (int): Length of the answer in bytes.
        last_modified (str | None): The answer's ``Last-Modified`` header.
        etag (str | None): The answer's ``ETag`` header.
        source (Source): Whether the answer came from the network, the disk
            cache or a snapshot. Always ``"network"`` for data read from a
            Parquet file.
        client (str | None): The client that made the request, such as
            ``"pyfred-client 1.2.0"``.
    """

    method: str
    url: str
    params: tuple[tuple[str, str], ...]
    body_sha256: str | None
    status: int
    retrieved_at: str
    content_sha256: str
    size: int
    last_modified: str | None
    etag: str | None
    source: Source
    client: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """
        This method returns the retrieval as a JSON-ready dict.

        Returns:
            dict[str, Any]: One entry per field, with ``params`` as a list of
            ``[name, value]`` lists.
        """
        data = {
            field.name: getattr(self, field.name) for field in dataclasses.fields(self)
        }
        data["params"] = [[name, value] for name, value in self.params]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Retrieval:
        """
        This method builds a retrieval from the dict :meth:`to_dict` returns.

        Keys that are not fields are ignored; ``client`` may be missing.

        Args:
            data (Mapping[str, Any]): A dict as written by :meth:`to_dict`.

        Returns:
            Retrieval: The retrieval it describes.

        Raises:
            ValueError: When a field is missing or has the wrong type, naming
                the field.
        """
        where = "A retrieval"
        if not isinstance(data, Mapping):
            msg = f"{where} must be a JSON object, not {type(data).__name__}."
            raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - malformed content, not a misuse
        retrieved_at = _text(data, "retrieved_at", where)
        if retrieved_at:
            _check_time(retrieved_at, "retrieved_at")
        source = _text(data, "source", where)
        if source not in get_args(Source):
            msg = f"{where} has an unknown 'source' {source!r}."
            raise ValueError(msg)
        return cls(
            method=_text(data, "method", where),
            url=_text(data, "url", where),
            params=_params(data, where),
            body_sha256=_maybe_text(data, "body_sha256", where),
            status=_count(data, "status", where),
            retrieved_at=retrieved_at,
            content_sha256=_text(data, "content_sha256", where),
            size=_count(data, "size", where),
            last_modified=_maybe_text(data, "last_modified", where),
            etag=_maybe_text(data, "etag", where),
            source=cast("Source", source),  # checked against Source above
            client=_maybe_text(data, "client", where) if "client" in data else None,
        )


def utc_now() -> str:
    """
    This function returns the current time in the format of :attr:`Retrieval.retrieved_at`.

    Returns:
        str: The UTC time to the second, such as ``"2026-12-19T10:15:30Z"``.
    """
    return datetime.now(UTC).strftime(_TIME_FORMAT)


def retrieval(  # ruff: ignore[too-many-parameters] - mirrors one request and its answer
    method: str,
    url: str,
    params: Iterable[tuple[str, Any]] | None,
    *,
    status: int,
    headers: Mapping[str, str] | Iterable[tuple[str, str]],
    content: bytes,
    body: object = None,
    hidden: Iterable[str] = (),
    source: Source = "network",
    client: str | None = None,
    retrieved_at: str | None = None,
    mask: Callable[[str], str] | None = None,
) -> Retrieval:
    """
    This function describes one request and the answer it got.

    The secret parameters named in ``hidden`` (an API key, say) are left out of
    ``params``, of the query string of ``url`` and of a mapping ``body`` before
    it is hashed, and so is a ``user:password@`` in ``url``, so the record can
    be published. ``mask``, a client's secret
    masker, is applied to the URL and every parameter value as a second line of
    defence, for secrets that sit in a path or in a parameter with another name.

    Args:
        method (str): The HTTP method; stored in upper case.
        url (str): The request URL. Only the query parameters named in
            ``hidden`` and any user info are removed from it; the rest is
            kept as it is.
        params (Iterable[tuple[str, Any]] | None): The query parameters as
            (name, value) pairs; values are stored as ``str(value)``.
        status (int): The HTTP status code.
        headers (Mapping[str, str] | Iterable[tuple[str, str]]): The answer's
            headers. ``Last-Modified`` and ``ETag`` are looked up regardless of
            case.
        content (bytes): The raw answer body.
        body (object): The request body: ``None`` for none, bytes or text as
            sent, anything else as the JSON it encodes to.
        hidden (Iterable[str]): Names of secret parameters (and body keys).
        source (Source): Where the answer came from.
        client (str | None): The client that made the request, such as
            ``"pyfred-client 1.2.0"``.
        retrieved_at (str | None): When the answer was received, in the format
            of :func:`utc_now`; now when ``None``.
        mask (Callable[[str], str] | None): Function that masks secrets in a
            string.

    Returns:
        Retrieval: The description.

    Raises:
        ValueError: When ``retrieved_at`` is not in the format of
            :func:`utc_now`, or ``body`` cannot be encoded as JSON.
    """  # ruff: ignore[extraneous-docstring-exception] - _check_time and _body_sha256 raise it
    skip = set(hidden)
    when = (
        utc_now() if retrieved_at is None else _check_time(retrieved_at, "retrieved_at")
    )
    clean_url = _strip_query(without_user_info(url), skip)
    pairs = [
        (str(name), str(value)) for name, value in params or () if str(name) not in skip
    ]
    if mask is not None:
        clean_url = mask(clean_url)
        pairs = [(name, mask(value)) for name, value in pairs]
    return Retrieval(
        method=method.upper(),
        url=clean_url,
        params=tuple(pairs),
        body_sha256=_body_sha256(body, skip),
        status=status,
        retrieved_at=when,
        content_sha256=hashlib.sha256(content).hexdigest(),
        size=len(content),
        last_modified=_header(headers, "last-modified"),
        etag=_header(headers, "etag"),
        source=source,
        client=client,
    )


def _check_time(value: str, name: str) -> str:
    """
    This function checks that a time is in the format of :func:`utc_now`.

    Args:
        value (str): The time.
        name (str): The field it belongs to, for the error message.

    Returns:
        str: ``value``, unchanged.

    Raises:
        ValueError: When it is not ``YYYY-MM-DDTHH:MM:SSZ`` or not a real time.
    """
    if isinstance(value, str) and _TIME_PATTERN.fullmatch(value):
        try:
            # The pattern fixes the layout; parsing rejects days such as 02-30.
            datetime.strptime(value[:-1] + "+0000", "%Y-%m-%dT%H:%M:%S%z")
        except ValueError:
            pass
        else:
            return value
    msg = f"{name} must be a UTC time such as '2026-12-19T10:15:30Z', not {value!r}."
    raise ValueError(msg)


def _strip_query(url: str, hidden: set[str]) -> str:
    """
    This function removes the named query parameters from a URL and leaves the rest as it is.

    Args:
        url (str): The URL.
        hidden (set[str]): Names of the parameters to remove (exact match,
            compared after percent-decoding).

    Returns:
        str: The URL without those parameters; without ``?`` when none is left.
    """
    base, question, rest = url.partition("?")
    if not question or not hidden:
        return url
    query, hash_sign, fragment = rest.partition("#")
    kept = [
        piece
        for piece in query.split("&")
        if _unquote(piece.partition("=")[0]) not in hidden
    ]
    stripped = f"{base}?{'&'.join(kept)}" if kept else base
    return f"{stripped}{hash_sign}{fragment}"


def _unquote(text: str) -> str:
    """
    This function decodes a query-string name (``+`` as a space, ``%XX`` escapes).

    Args:
        text (str): The encoded name.

    Returns:
        str: The decoded name.
    """
    return unquote_plus(text)


def _body_sha256(body: object, hidden: set[str]) -> str | None:
    """
    This function hashes a request body.

    Args:
        body (object): ``None``, bytes, text or a JSON-encodable value.
        hidden (set[str]): Keys dropped from a mapping body before hashing.

    Returns:
        str | None: The SHA-256 hex digest, ``None`` for no body.

    Raises:
        ValueError: When ``body`` cannot be encoded as JSON.
    """
    if body is None:
        return None
    if isinstance(body, bytes | bytearray):
        data = bytes(body)
    elif isinstance(body, str):
        data = body.encode("utf-8")
    else:
        if isinstance(body, Mapping):
            body = {key: value for key, value in body.items() if key not in hidden}
        try:
            text = json.dumps(body, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            msg = f"The request body cannot be encoded as JSON: {exc}"
            raise ValueError(msg) from exc
        data = text.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _header(
    headers: Mapping[str, str] | Iterable[tuple[str, str]], name: str
) -> str | None:
    """
    This function looks up a header regardless of case.

    Args:
        headers (Mapping[str, str] | Iterable[tuple[str, str]]): The headers.
        name (str): The header name, in lower case.

    Returns:
        str | None: The first value under that name, ``None`` when absent.
    """
    # dict() takes either shape; names differing in case stay separate keys.
    for key, value in dict(headers).items():
        if key.lower() == name:
            return value
    return None


class Recorder:
    """
    This class keeps, in order, the retrievals a client made; it is safe to share between threads.

    :meth:`mark` and :meth:`since` pick out the retrievals of one call: take a
    mark before the call and ask for what was recorded since afterwards.
    Another part of the program may empty the log in between: a mark counts
    the retrievals ever recorded, so it still holds after :meth:`clear`.
    """

    def __init__(self) -> None:
        """This method starts an empty log."""
        self._items: list[Retrieval] = []
        self._cleared = 0  # how many retrievals clear() has removed
        self._lock = threading.Lock()

    def record(self, item: Retrieval) -> None:
        """
        This method adds a retrieval to the log.

        Args:
            item (Retrieval): The retrieval.
        """
        with self._lock:
            self._items.append(item)

    def retrievals(self) -> tuple[Retrieval, ...]:
        """
        This method returns every retrieval recorded, oldest first.

        Returns:
            tuple[Retrieval, ...]: The log.
        """
        with self._lock:
            return tuple(self._items)

    def mark(self) -> int:
        """
        This method returns how many retrievals have been recorded so far, those since cleared included.

        Returns:
            int: A mark to pass to :meth:`since`.
        """
        with self._lock:
            return self._cleared + len(self._items)

    def since(self, mark: int) -> tuple[Retrieval, ...]:
        """
        This method returns the retrievals recorded after a mark.

        Args:
            mark (int): A value :meth:`mark` returned.

        Returns:
            tuple[Retrieval, ...]: The retrievals recorded after it, oldest
            first, without those :meth:`clear` has removed.

        Raises:
            ValueError: When ``mark`` is negative.
        """
        if mark < 0:
            msg = f"A mark is a count of retrievals and cannot be negative, not {mark}."
            raise ValueError(msg)
        with self._lock:
            return tuple(self._items[max(0, mark - self._cleared) :])

    def clear(self) -> None:
        """This method empties the log."""
        with self._lock:
            self._cleared += len(self._items)
            self._items.clear()

    def __len__(self) -> int:
        """
        This method returns how many retrievals are in the log.

        Returns:
            int: The count.
        """
        with self._lock:
            return len(self._items)


#: The log every client of the process writes to (see :func:`session_recorder`).
_SESSION = Recorder()


def session_recorder() -> Recorder:
    """
    This function returns the process-wide log every wrapkit client records its answers in.

    It holds the answers of every client, including those a wrapper builds
    internally, so a data-build script can collect the retrievals behind a
    dataset without access to the clients: take a :meth:`Recorder.mark`
    before the calls and give what :meth:`Recorder.since` returns to
    :func:`~wrapkit.io.write_frame` as its ``record``. Where a method of the
    wrapper writes the file, call :func:`write_record` after it. When that
    file is built again with other data, a warning first says that the old
    record does not describe it; :func:`write_record` then replaces the
    record.

    The log grows for the life of the process; :meth:`Recorder.clear` empties
    it.

    Returns:
        Recorder: The same recorder on every call.
    """
    return _SESSION


def attach(frame: pd.DataFrame, retrievals: Iterable[Retrieval]) -> pd.DataFrame:
    """
    This function stores retrievals in a frame's ``attrs``, after any already there.

    They are kept under :data:`ATTR` as a list of :meth:`Retrieval.to_dict`
    dicts; one already stored is not added again.

    Args:
        frame (pd.DataFrame): The frame the retrievals produced.
        retrievals (Iterable[Retrieval]): The retrievals.

    Returns:
        pd.DataFrame: ``frame`` itself.
    """
    stored = list(frame.attrs.get(ATTR, []))
    for item in retrievals:
        entry = item.to_dict()
        if entry not in stored:
            stored.append(entry)
    frame.attrs[ATTR] = stored
    return frame


def retrievals_of(frame: pd.DataFrame) -> tuple[Retrieval, ...]:
    """
    This function returns the retrievals stored in a frame's ``attrs`` by :func:`attach`.

    Args:
        frame (pd.DataFrame): The frame.

    Returns:
        tuple[Retrieval, ...]: The retrievals, in the order stored; empty when
        there are none.

    Raises:
        ValueError: When the stored entry is not a list of retrievals.
    """
    stored = frame.attrs.get(ATTR)
    if stored is None:
        return ()
    if not isinstance(stored, list | tuple):
        msg = f"frame.attrs[{ATTR!r}] must be a list of retrievals, not {type(stored).__name__}."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - malformed content, not a misuse
    return tuple(Retrieval.from_dict(entry) for entry in stored)


def without_times(entries: object) -> object:
    """
    This function removes what differs between two runs that get the same answers from a frame's stored retrievals.

    That is when each answer was received, and whether it came from the
    network, the cache or a snapshot. :func:`~wrapkit.io.write_frame` puts
    the result in a Parquet file, so the same data give the same bytes.

    Args:
        entries (object): The ``attrs`` entry :func:`attach` stores.

    Returns:
        object: The entries with an empty ``retrieved_at`` and ``"network"``,
        where every answer first came from, as their ``source``; ``entries``
        itself when it is not a list of dicts.
    """
    if not isinstance(entries, list | tuple) or not all(
        isinstance(entry, dict) for entry in entries
    ):
        return entries
    return [{**entry, "retrieved_at": "", "source": "network"} for entry in entries]


@dataclasses.dataclass(frozen=True)
class Record:
    """
    This class is a provenance record as :func:`read_record` reads it.

    Attributes:
        file (str): The data file's name, without its folder.
        file_sha256 (str): SHA-256 hex digest of the data file's bytes.
        data_sha256 (str | None): A digest of the data themselves, as the
            writer computed it, if given.
        rows (int | None): The number of rows, if given.
        columns (dict[str, str] | None): Column names and their types, if given.
        created_at (str): When the record was written.
        environment (dict[str, Any]): The Python, platform and package versions
            (see :func:`environment`).
        retrievals (tuple[Retrieval, ...]): The retrievals behind the data.
        extra (dict[str, Any]): Anything else the writer stored.
    """

    file: str
    file_sha256: str
    data_sha256: str | None
    rows: int | None
    columns: dict[str, str] | None
    created_at: str
    environment: dict[str, Any]
    retrievals: tuple[Retrieval, ...]
    extra: dict[str, Any]


def record_path(data_path: str | Path) -> Path:
    """
    This function returns where the record of a data file goes: next to it, with :data:`RECORD_SUFFIX` appended.

    Args:
        data_path (str | Path): The data file, such as ``data.csv``.

    Returns:
        Path: The record file, such as ``data.csv.provenance.json``.
    """
    path = Path(data_path)
    return path.with_name(path.name + RECORD_SUFFIX)


def environment() -> dict[str, Any]:
    """
    This function describes the software that produced a file.

    Returns:
        dict[str, Any]: ``python`` (the version), ``platform`` (``sys.platform``)
        and ``packages``, the versions of wrapkit, pandas, numpy, pyarrow,
        requests, httpx and polars, for those installed.
    """
    packages: dict[str, str] = {}
    for name in _PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(),
        "platform": sys.platform,
        "packages": packages,
    }


def write_record(
    data_path: str | Path,
    retrievals: Iterable[Retrieval],
    *,
    data_sha256: str | None = None,
    rows: int | None = None,
    columns: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
    created_at: str | None = None,
) -> Path:
    r"""
    This function writes the provenance record of a saved data file next to it.

    The record (see :func:`record_path`) is UTF-8 JSON indented by two spaces,
    with ``\n`` line endings on every system and a final newline. It is
    written to a temporary file in the same folder first and then renamed, so
    a reader never sees half a record. If Windows refuses that because another
    program has the old record open, it tries again for up to a second. Those
    who may read the data file may read the record too. A retrieval listed
    twice is written once.

    Retrievals taken from a Parquet file (:func:`retrievals_of` the frame read
    from it) have no time and no true source. The record then lacks them too,
    and a warning on the ``wrapkit.provenance`` logger says so. The record
    beside the Parquet file has both: pass
    ``read_record("data.parquet").retrievals`` instead.

    Args:
        data_path (str | Path): The data file; it must exist.
        retrievals (Iterable[Retrieval]): The retrievals behind the data.
        data_sha256 (str | None): A digest of the data themselves (one that does
            not depend on the file format), if the caller has one.
        rows (int | None): The number of rows.
        columns (Mapping[str, str] | None): Column names and their types.
        extra (Mapping[str, Any] | None): Anything else to store; it must be
            JSON-encodable.
        created_at (str | None): When the record is written; now (see
            :func:`utc_now`) when ``None``.

    Returns:
        Path: The record file.

    Raises:
        FileNotFoundError: When ``data_path`` is not an existing file.
        PermissionError: When the folder refuses new files, or the old record
            stays open in another program or may not be replaced. The old
            record then stays as it was.
        ValueError: When ``extra`` cannot be encoded as JSON.
    """
    path = Path(data_path)
    if not path.is_file():
        msg = f"Cannot write a provenance record: {path} is not an existing file."
        raise FileNotFoundError(msg)
    target = record_path(path)
    unique = dict.fromkeys(retrievals)
    document = {
        "schema": SCHEMA,
        "file": path.name,
        "file_sha256": _file_sha256(path),
        "data_sha256": data_sha256,
        "rows": rows,
        "columns": None if columns is None else dict(columns),
        "created_at": created_at or utc_now(),
        "environment": environment(),
        "retrievals": [item.to_dict() for item in unique],
        "extra": dict(extra or {}),
    }
    # Encode first: a record JSON cannot encode raises before any file exists.
    try:
        text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    except (TypeError, ValueError) as exc:
        msg = f"The provenance record cannot be encoded as JSON: {exc}"
        raise ValueError(msg) from exc
    try:
        # Bytes, not text: Windows would turn every "\n" into "\r\n".
        write_atomic(target, text.encode("utf-8"))
    except PermissionError as exc:
        if exc.filename2 is None:  # only a replacement has two file names
            raise PermissionError(exc.errno, CANNOT_CREATE, str(target.parent)) from exc
        raise PermissionError(exc.errno, CANNOT_REPLACE, str(target)) from exc
    if os.name != "nt":  # there write_atomic makes files that only their owner reads
        shutil.copymode(path, target)
    if unknown := sum(not item.retrieved_at for item in unique):
        _LOGGER.warning(
            "The provenance record of %s does not say when %d of its %d requests"
            " were made: they come from a Parquet file, which does not keep the"
            " time. If that file has a record of its own, take the requests from"
            " there: read_record(<the Parquet file>).retrievals.",
            path.name,
            unknown,
            len(unique),
        )
    return target


def _file_sha256(path: Path) -> str:
    """
    This function hashes a file's bytes, a megabyte at a time.

    Args:
        path (Path): The file.

    Returns:
        str: The SHA-256 hex digest.
    """
    digest = hashlib.sha256()
    with retry_while_in_use(lambda: path.open("rb")) as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_record(path: str | Path) -> Record:
    """
    This function reads a provenance record written by :func:`write_record`.

    Args:
        path (str | Path): The record file, or the data file it describes.

    Returns:
        Record: The record.

    Raises:
        ValueError: When the file is not valid JSON, has another schema than
            :data:`SCHEMA`, or a field is missing or has the wrong type.
    """
    file = Path(path)
    if not file.name.endswith(RECORD_SUFFIX):
        file = record_path(file)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        msg = f"{file} is not a provenance record: {exc}"
        raise ValueError(msg) from exc
    where = f"The provenance record {file}"
    if not isinstance(data, dict):
        msg = f"{where} must hold a JSON object, not {type(data).__name__}."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - malformed content, not a misuse
    schema = data.get("schema")
    if type(schema) is not int or schema != SCHEMA:
        msg = f"{where} has schema {schema!r}; this version of wrapkit reads schema {SCHEMA}."
        raise ValueError(msg)
    entries = _value(data, "retrievals", where)
    if not isinstance(entries, list):
        msg = f"{where} has a 'retrievals' field that is not a list."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - malformed content, not a misuse
    return Record(
        file=_text(data, "file", where),
        file_sha256=_text(data, "file_sha256", where),
        data_sha256=_maybe_text(data, "data_sha256", where),
        rows=_maybe_count(data, "rows", where),
        columns=_columns(data, where),
        created_at=_text(data, "created_at", where),
        environment=_object(data, "environment", where),
        retrievals=tuple(Retrieval.from_dict(entry) for entry in entries),
        extra=_object(data, "extra", where),
    )


def record_matches(data_path: str | Path) -> bool:
    """
    This function tells whether a data file has a provenance record that describes it as it is now.

    Args:
        data_path (str | Path): The data file.

    Returns:
        bool: ``False`` when there is no such file or record, when the record
        cannot be read, or when its ``file_sha256`` is that of another version
        of the file.
    """
    path = Path(data_path)
    try:
        return read_record(record_path(path)).file_sha256 == _file_sha256(path)
    except (OSError, ValueError):
        return False


def _value(data: Mapping[str, Any], name: str, where: str) -> object:
    """
    This function returns a field of a JSON object, which must be there.

    Args:
        data (Mapping[str, Any]): The object.
        name (str): The field.
        where (str): What the object is, for the error message.

    Returns:
        object: The value.

    Raises:
        ValueError: When the field is missing.
    """
    if name not in data:
        msg = f"{where} has no {name!r} field."
        raise ValueError(msg)
    value: object = data[name]
    return value


def _wrong(name: str, where: str, expected: str, value: object) -> str:
    """
    This function returns the message for a field of the wrong type.

    Args:
        name (str): The field.
        where (str): What the object is.
        expected (str): What the field should hold.
        value (object): What it holds.

    Returns:
        str: The message, naming the field.
    """
    return f"{where} has a {name!r} field that is not {expected}: {value!r}."


def _text(data: Mapping[str, Any], name: str, where: str) -> str:
    """
    This function returns a text field.

    Args:
        data (Mapping[str, Any]): The object.
        name (str): The field.
        where (str): What the object is.

    Returns:
        str: The text.

    Raises:
        ValueError: When the field is missing or not text.
    """
    value = _value(data, name, where)
    if not isinstance(value, str):
        msg = _wrong(name, where, "text", value)
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - malformed content, not a misuse
    return value


def _maybe_text(data: Mapping[str, Any], name: str, where: str) -> str | None:
    """
    This function returns a text field that may be ``null``.

    Args:
        data (Mapping[str, Any]): The object.
        name (str): The field.
        where (str): What the object is.

    Returns:
        str | None: The text, or ``None``.

    Raises:
        ValueError: When the field is missing or neither text nor ``null``.
    """
    value = _value(data, name, where)
    if value is not None and not isinstance(value, str):
        msg = _wrong(name, where, "text or null", value)
        raise ValueError(msg)
    return value


def _count(data: Mapping[str, Any], name: str, where: str) -> int:
    """
    This function returns a whole-number field (a JSON ``true`` does not count).

    Args:
        data (Mapping[str, Any]): The object.
        name (str): The field.
        where (str): What the object is.

    Returns:
        int: The number.

    Raises:
        ValueError: When the field is missing or not a whole number.
    """
    value = _value(data, name, where)
    if type(value) is not int:
        msg = _wrong(name, where, "a whole number", value)
        raise ValueError(msg)
    return value


def _maybe_count(data: Mapping[str, Any], name: str, where: str) -> int | None:
    """
    This function returns a whole-number field that may be ``null``.

    Args:
        data (Mapping[str, Any]): The object.
        name (str): The field.
        where (str): What the object is.

    Returns:
        int | None: The number, or ``None``.

    Raises:
        ValueError: When the field is missing or neither a whole number nor ``null``.
    """  # ruff: ignore[extraneous-docstring-exception] - _value and _count raise it
    if _value(data, name, where) is None:
        return None
    return _count(data, name, where)


def _object(data: Mapping[str, Any], name: str, where: str) -> dict[str, Any]:
    """
    This function returns a field that holds a JSON object.

    Args:
        data (Mapping[str, Any]): The object.
        name (str): The field.
        where (str): What the object is.

    Returns:
        dict[str, Any]: The nested object.

    Raises:
        ValueError: When the field is missing or not an object.
    """
    value = _value(data, name, where)
    if not isinstance(value, dict):
        msg = _wrong(name, where, "an object", value)
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - malformed content, not a misuse
    return value


def _columns(data: Mapping[str, Any], where: str) -> dict[str, str] | None:
    """
    This function returns the ``columns`` field: column names and their types, or ``null``.

    Args:
        data (Mapping[str, Any]): The record.
        where (str): What the record is.

    Returns:
        dict[str, str] | None: The columns, or ``None``.

    Raises:
        ValueError: When the field is missing or not an object of text values.
    """
    value = _value(data, "columns", where)
    if value is None:
        return None
    if not isinstance(value, dict) or not all(
        isinstance(v, str) for v in value.values()
    ):
        msg = _wrong("columns", where, "an object of text values or null", value)
        raise ValueError(msg)
    return value


def _params(data: Mapping[str, Any], where: str) -> tuple[tuple[str, str], ...]:
    """
    This function returns the ``params`` field of a retrieval as (name, value) pairs.

    Args:
        data (Mapping[str, Any]): The retrieval.
        where (str): What the object is.

    Returns:
        tuple[tuple[str, str], ...]: The parameters.

    Raises:
        ValueError: When the field is missing or not a list of
            ``[name, value]`` text pairs.
    """
    value = _value(data, "params", where)
    if not isinstance(value, list | tuple):
        msg = _wrong("params", where, "a list of [name, value] pairs", value)
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - malformed content, not a misuse
    pairs: list[tuple[str, str]] = []
    for pair in value:
        if (
            not isinstance(pair, list | tuple)
            or len(pair) != 2  # ruff: ignore[magic-value-comparison] - a pair
            or not all(isinstance(part, str) for part in pair)
        ):
            msg = _wrong("params", where, "a list of [name, value] pairs", value)
            raise ValueError(msg)
        pairs.append((pair[0], pair[1]))
    return tuple(pairs)
