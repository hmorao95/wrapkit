"""This module tests :mod:`wrapkit.provenance`."""

from __future__ import annotations  # For postponed evaluation of annotations

import dataclasses  # For a retrieval without its time
import hashlib  # For the expected digests
import importlib.metadata  # For faking a missing package
import json  # For reading and tampering with record files
import re  # For the retrieved_at format check
import threading  # For recording from several threads
from typing import TYPE_CHECKING, Any, cast  # For type hints and the bad-input cast

import pandas as pd  # For the frames retrievals are attached to
import pytest  # For raises, parametrize and monkeypatch

from wrapkit import provenance  # For the module under test

if TYPE_CHECKING:
    from pathlib import Path  # For the tmp_path type hints

_WHEN = "2026-12-19T10:15:30Z"


def _sha(data: bytes) -> str:
    """
    This function returns the SHA-256 hex digest of some bytes.

    Args:
        data (bytes): The bytes.

    Returns:
        str: The digest.
    """
    return hashlib.sha256(data).hexdigest()


def _make(content: bytes = b'{"v": 1}', **kwargs: Any) -> provenance.Retrieval:
    """
    This function builds a retrieval of a fixed GET request.

    Args:
        content (bytes): The answer body.
        **kwargs (Any): Overrides of the keyword arguments of ``retrieval``.

    Returns:
        provenance.Retrieval: The retrieval.
    """
    options: dict[str, Any] = {
        "status": 200,
        "headers": {"Content-Type": "application/json"},
        "content": content,
        "retrieved_at": _WHEN,
    }
    options.update(kwargs)
    return provenance.retrieval(
        "get", "https://api.example.org/series", [("id", "GDP")], **options
    )


def test_retrieval_fills_every_field() -> None:
    """This function checks the fields of a plain retrieval."""
    item = provenance.retrieval(
        "get",
        "https://api.example.org/series",
        [("id", "GDP"), ("start", 2020)],
        status=200,
        headers={"Last-Modified": "Tue, 01 Dec 2026 00:00:00 GMT", "ETag": '"abc"'},
        content=b"payload",
        client="pyfred-client 1.2.0",
        retrieved_at=_WHEN,
    )
    assert item == provenance.Retrieval(
        method="GET",
        url="https://api.example.org/series",
        params=(("id", "GDP"), ("start", "2020")),
        body_sha256=None,
        status=200,
        retrieved_at=_WHEN,
        content_sha256=_sha(b"payload"),
        size=7,
        last_modified="Tue, 01 Dec 2026 00:00:00 GMT",
        etag='"abc"',
        source="network",
        client="pyfred-client 1.2.0",
    )


def test_retrieval_defaults() -> None:
    """This function checks no params, no headers, the default source and the current time."""
    item = provenance.retrieval(
        "post", "https://x.org", None, status=404, headers={}, content=b""
    )
    assert item.method == "POST"
    assert item.params == ()
    assert item.last_modified is None
    assert item.etag is None
    assert item.source == "network"
    assert item.client is None
    assert item.size == 0
    assert item.content_sha256 == _sha(b"")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", item.retrieved_at)


def test_utc_now_format() -> None:
    """This function checks the format of the current time."""
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", provenance.utc_now())


def test_hidden_params_are_stripped_from_params_and_url() -> None:
    """This function checks that secret parameters leave the params and only them leave the URL."""
    item = provenance.retrieval(
        "GET",
        "https://x.org/a/b?api_key=SECRET&series=GDP&x=%20y&api_key=AGAIN#frag",
        [("api_key", "SECRET"), ("series", "GDP"), ("api_keys", "kept")],
        status=200,
        headers=[],
        content=b"",
        hidden=["api_key"],
        retrieved_at=_WHEN,
    )
    assert item.url == "https://x.org/a/b?series=GDP&x=%20y#frag"
    assert item.params == (("series", "GDP"), ("api_keys", "kept"))
    assert "SECRET" not in json.dumps(item.to_dict())


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://x.org/p?key=1", "https://x.org/p"),
        ("https://x.org/p?key=1#top", "https://x.org/p#top"),
        ("https://x.org/p?k%65y=1&a=2", "https://x.org/p?a=2"),
        ("https://x.org/p?keyed=1&a", "https://x.org/p?keyed=1&a"),
        ("https://x.org/p", "https://x.org/p"),
        ("https://x.org/p#key=1", "https://x.org/p#key=1"),
        ("https://me:pass@x.org/p?key=1&a=b@c", "https://x.org/p?a=b@c"),
    ],
)
def test_hidden_url_cases(url: str, expected: str) -> None:
    """
    This function checks how a secret parameter is removed from a URL.

    Args:
        url (str): The request URL.
        expected (str): The stored URL.
    """
    item = provenance.retrieval(
        "GET", url, None, status=200, headers={}, content=b"", hidden={"key"}
    )
    assert item.url == expected


def test_url_unchanged_without_hidden() -> None:
    """This function checks that a URL is kept byte for byte when nothing is hidden."""
    url = "https://x.org/p?b=2&a=1&a=%2F"
    item = provenance.retrieval("GET", url, None, status=200, headers={}, content=b"")
    assert item.url == url


def test_mask_applies_to_url_and_param_values() -> None:
    """This function checks that the masker sees the URL and every parameter value."""
    item = provenance.retrieval(
        "GET",
        "https://x.org/TOKEN/data?q=TOKEN",
        [("q", "TOKEN"), ("TOKEN", "v")],
        status=200,
        headers={},
        content=b"",
        mask=lambda text: text.replace("TOKEN", "***"),
    )
    assert item.url == "https://x.org/***/data?q=***"
    assert item.params == (("q", "***"), ("TOKEN", "v"))


@pytest.mark.parametrize(
    "headers",
    [
        {"last-modified": "LM", "ETAG": "E"},
        [("LAST-MODIFIED", "LM"), ("Etag", "E"), ("etag", "second")],
    ],
)
def test_headers_case_insensitive(headers: Any) -> None:
    """
    This function checks that Last-Modified and ETag are found in any case.

    Args:
        headers (Any): A mapping or a list of pairs.
    """
    item = _make(headers=headers)
    assert item.last_modified == "LM"
    assert item.etag == "E"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (None, None),
        (b"raw", _sha(b"raw")),
        (bytearray(b"raw"), _sha(b"raw")),
        ("S\u00e3o Paulo", _sha("S\u00e3o Paulo".encode())),
        ({"b": 1, "a": [1, 2]}, _sha(b'{"a":[1,2],"b":1}')),
        ({"b": 1, "a": [1, 2], "token": "S"}, _sha(b'{"a":[1,2],"b":1}')),
        ([3, {"z": None}], _sha(b'[3,{"z":null}]')),
        (5, _sha(b"5")),
    ],
)
def test_body_hash(body: object, expected: str | None) -> None:
    """
    This function checks how each kind of request body is hashed.

    Args:
        body (object): The request body.
        expected (str | None): Its digest.
    """
    assert _make(body=body, hidden=["token"]).body_sha256 == expected


def test_body_hash_ignores_key_order() -> None:
    """This function checks that a mapping body hashes the same in any key order."""
    assert _make(body={"a": 1, "b": 2}) == _make(body={"b": 2, "a": 1})


def test_body_that_is_not_json_raises() -> None:
    """This function checks that a body JSON cannot encode is refused."""
    with pytest.raises(ValueError, match="cannot be encoded as JSON"):
        _make(body={"when": object()})


@pytest.mark.parametrize(
    "when",
    [
        "2026-12-19 10:15:30Z",
        "2026-12-19T10:15:30",
        "2026-12-19T10:15:30.5Z",
        "2026-12-19T10:15:30+00:00",
        "2026-13-19T10:15:30Z",
        "2026-02-30T10:15:30Z",
        "",
    ],
)
def test_bad_retrieved_at_raises(when: str) -> None:
    """
    This function checks that a retrieval time in another format is refused.

    Args:
        when (str): The time.
    """
    with pytest.raises(ValueError, match="retrieved_at"):
        _make(retrieved_at=when)


def test_source_and_client_are_kept() -> None:
    """This function checks the source and client arguments."""
    item = _make(source="cache", client="c 1.0")
    assert item.source == "cache"
    assert item.client == "c 1.0"


def test_to_dict_from_dict_round_trip() -> None:
    """This function checks that to_dict is JSON-ready and from_dict inverts it."""
    item = _make(body={"a": 1}, headers={"ETag": "E"}, client="c 1.0")
    data = item.to_dict()
    assert data["params"] == [["id", "GDP"]]
    assert set(data) == {
        "method",
        "url",
        "params",
        "body_sha256",
        "status",
        "retrieved_at",
        "content_sha256",
        "size",
        "last_modified",
        "etag",
        "source",
        "client",
    }
    restored = provenance.Retrieval.from_dict(json.loads(json.dumps(data)))
    assert restored == item


def test_from_dict_tolerates_missing_client_and_extra_keys() -> None:
    """This function checks that client may be missing and unknown keys are ignored."""
    data = _make(client="c").to_dict()
    del data["client"]
    data["future"] = 1
    assert provenance.Retrieval.from_dict(data).client is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("method", None),
        ("url", 3),
        ("params", "id=GDP"),
        ("params", [["id"]]),
        ("params", [["id", 1]]),
        ("params", ["ab"]),
        ("body_sha256", 1),
        ("status", "200"),
        ("status", True),
        ("status", 200.0),
        ("retrieved_at", "yesterday"),
        ("retrieved_at", None),
        ("content_sha256", None),
        ("size", None),
        ("last_modified", 1),
        ("etag", []),
        ("source", "disk"),
        ("client", 1),
    ],
)
def test_from_dict_rejects_bad_fields(field: str, value: object) -> None:
    """
    This function checks that a badly typed field is refused and named.

    Args:
        field (str): The field.
        value (object): Its bad value.
    """
    data = _make().to_dict()
    data[field] = value
    with pytest.raises(ValueError, match=field):
        provenance.Retrieval.from_dict(data)


@pytest.mark.parametrize("field", ["method", "params", "status", "source", "etag"])
def test_from_dict_rejects_missing_fields(field: str) -> None:
    """
    This function checks that a missing field is refused and named.

    Args:
        field (str): The field removed.
    """
    data = _make().to_dict()
    del data[field]
    with pytest.raises(ValueError, match=field):
        provenance.Retrieval.from_dict(data)


def test_from_dict_rejects_non_mapping() -> None:
    """This function checks that a retrieval must be an object."""
    with pytest.raises(ValueError, match="JSON object"):
        provenance.Retrieval.from_dict(cast("Any", [1, 2]))


def test_recorder_basics() -> None:
    """This function checks recording, marks, since and clear."""
    recorder = provenance.Recorder()
    first, second, third = (_make(content=bytes([n])) for n in range(3))
    assert len(recorder) == 0
    recorder.record(first)
    mark = recorder.mark()
    assert mark == 1
    recorder.record(second)
    recorder.record(third)
    assert recorder.since(mark) == (second, third)
    assert recorder.since(0) == (first, second, third)
    assert recorder.retrievals() == (first, second, third)
    assert len(recorder) == 3
    recorder.clear()
    assert recorder.retrievals() == ()
    assert recorder.since(mark) == ()
    with pytest.raises(ValueError, match="negative"):
        recorder.since(-1)


def test_recorder_mark_outlives_clear() -> None:
    """This function checks that a mark taken before clear gives every retrieval recorded after it."""
    recorder = provenance.Recorder()
    old, first, second = (_make(content=bytes([n])) for n in range(3))
    recorder.record(old)
    mark = recorder.mark()
    recorder.clear()
    recorder.record(first)
    recorder.record(second)
    assert recorder.since(mark) == (first, second)
    later = recorder.mark()
    recorder.record(old)
    assert recorder.since(later) == (old,)
    recorder.clear()
    assert recorder.since(later) == ()
    assert recorder.since(recorder.mark()) == ()


def test_recorder_mark_counts_every_clear() -> None:
    """This function checks marks taken before and after a log that is emptied more than once."""
    recorder = provenance.Recorder()
    items = [_make(content=bytes([n])) for n in range(6)]
    recorder.record(items[0])
    early = recorder.mark()
    recorder.record(items[1])
    recorder.clear()
    for item in items[2:5]:
        recorder.record(item)
    # More was recorded since than the mark lies behind what clear() removed.
    assert recorder.since(early) == tuple(items[2:5])
    recorder.clear()
    assert recorder.mark() == 5
    late = recorder.mark()
    recorder.record(items[5])
    assert recorder.since(late) == (items[5],)
    assert recorder.since(early) == (items[5],)


def test_recorder_from_several_threads() -> None:
    """This function checks that no retrieval is lost when threads record at once."""
    recorder = provenance.Recorder()
    items = [_make(content=str(n).encode()) for n in range(50)]
    start = threading.Barrier(8)

    def work() -> None:
        start.wait()
        for item in items:
            recorder.record(item)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(recorder) == 400
    logged = recorder.retrievals()
    assert all(logged.count(item) == 8 for item in items)


def test_attach_and_retrievals_of() -> None:
    """This function checks storing retrievals on a frame, appending and skipping duplicates."""
    frame = pd.DataFrame({"v": [1, 2]})
    assert provenance.retrievals_of(frame) == ()
    first, second = _make(content=b"1"), _make(content=b"2")
    assert provenance.attach(frame, [first, first]) is frame
    provenance.attach(frame, [second, first])
    assert provenance.retrievals_of(frame) == (first, second)
    assert frame.attrs[provenance.ATTR] == [first.to_dict(), second.to_dict()]
    json.dumps(frame.attrs[provenance.ATTR])


def test_attach_keeps_retrievals_that_differ_only_in_time() -> None:
    """This function checks that the same answer at another time is a new retrieval."""
    frame = pd.DataFrame()
    early = _make(retrieved_at="2026-01-01T00:00:00Z")
    late = _make(retrieved_at="2026-01-02T00:00:00Z")
    provenance.attach(frame, [early, late])
    assert provenance.retrievals_of(frame) == (early, late)


def _without_url() -> dict[str, Any]:
    """
    This function returns a stored retrieval with its ``url`` field missing.

    Returns:
        dict[str, Any]: The malformed entry.
    """
    data = _make().to_dict()
    del data["url"]
    return data


def test_retrievals_of_rejects_malformed_attrs() -> None:
    """This function checks that a non-list or bad entry in attrs is refused."""
    frame = pd.DataFrame()
    frame.attrs[provenance.ATTR] = "nope"
    with pytest.raises(ValueError, match="list of retrievals"):
        provenance.retrievals_of(frame)
    frame.attrs[provenance.ATTR] = [_without_url()]
    with pytest.raises(ValueError, match="url"):
        provenance.retrievals_of(frame)


def test_record_path(tmp_path: Path) -> None:
    """
    This function checks where a record goes.

    Args:
        tmp_path (Path): A scratch folder.
    """
    assert provenance.record_path(tmp_path / "data.csv") == (
        tmp_path / "data.csv.provenance.json"
    )
    assert provenance.record_path("data.parquet").name == "data.parquet.provenance.json"


def test_environment() -> None:
    """This function checks the environment description."""
    env = provenance.environment()
    assert set(env) == {"python", "platform", "packages"}
    assert env["packages"]["pandas"] == pd.__version__
    assert "wrapkit" in env["packages"]
    assert set(env["packages"]) <= {
        "wrapkit",
        "pandas",
        "numpy",
        "pyarrow",
        "requests",
        "httpx",
        "polars",
    }


def test_environment_skips_missing_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    This function checks that a package that is not installed is left out.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fakes polars being absent.
    """
    real = importlib.metadata.version

    def version(name: str) -> str:
        if name == "polars":
            raise importlib.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert "polars" not in provenance.environment()["packages"]


def _data_file(tmp_path: Path) -> Path:
    """
    This function writes a small data file.

    Args:
        tmp_path (Path): The folder.

    Returns:
        Path: The file.
    """
    path = tmp_path / "gdp.csv"
    path.write_bytes(b"date,v\n2024-01-01,1\n")
    return path


def test_write_and_read_record(tmp_path: Path) -> None:
    """
    This function checks a full write and read round trip.

    Args:
        tmp_path (Path): A scratch folder.
    """
    data = _data_file(tmp_path)
    first, second = _make(content=b"1"), _make(content=b"2", source="cache")
    out = provenance.write_record(
        data,
        [first, second, first],
        data_sha256="d" * 64,
        rows=1,
        columns={"date": "object", "v": "int64"},
        extra={"note": "S\u00e3o Paulo", "series": ["GDP"]},
        created_at=_WHEN,
    )
    assert out == tmp_path / "gdp.csv.provenance.json"
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["schema"] == 1
    assert raw["file"] == "gdp.csv"
    assert raw["file_sha256"] == _sha(data.read_bytes())
    assert list(raw) == [
        "schema",
        "file",
        "file_sha256",
        "data_sha256",
        "rows",
        "columns",
        "created_at",
        "environment",
        "retrievals",
        "extra",
    ]
    record = provenance.read_record(out)
    assert record == provenance.Record(
        file="gdp.csv",
        file_sha256=_sha(data.read_bytes()),
        data_sha256="d" * 64,
        rows=1,
        columns={"date": "object", "v": "int64"},
        created_at=_WHEN,
        environment=provenance.environment(),
        retrievals=(first, second),
        extra={"note": "S\u00e3o Paulo", "series": ["GDP"]},
    )
    assert provenance.read_record(data) == record
    assert provenance.read_record(str(data)) == record


def test_write_record_defaults(tmp_path: Path) -> None:
    """
    This function checks the optional fields left out.

    Args:
        tmp_path (Path): A scratch folder.
    """
    data = _data_file(tmp_path)
    record = provenance.read_record(provenance.write_record(data, []))
    assert record.data_sha256 is None
    assert record.rows is None
    assert record.columns is None
    assert record.extra == {}
    assert record.retrievals == ()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record.created_at)


def test_record_bytes_use_lf_and_utf8(tmp_path: Path) -> None:
    """
    This function checks the record's line endings, final newline and non-ASCII text on disk.

    Args:
        tmp_path (Path): A scratch folder.
    """
    out = provenance.write_record(
        _data_file(tmp_path), [_make()], extra={"note": "S\u00e3o Paulo"}
    )
    raw = out.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"}\n")
    assert not raw.endswith(b"\n\n")
    assert "S\u00e3o Paulo".encode() in raw
    assert b'\n  "schema": 1,\n' in raw


def test_write_record_leaves_no_temp_files(tmp_path: Path) -> None:
    """
    This function checks that only the data file and its record remain, even after a rewrite.

    Args:
        tmp_path (Path): A scratch folder.
    """
    data = _data_file(tmp_path)
    provenance.write_record(data, [_make()])
    provenance.write_record(data, [_make(content=b"new")])
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "gdp.csv",
        "gdp.csv.provenance.json",
    ]
    assert provenance.read_record(data).retrievals == (_make(content=b"new"),)


def test_write_record_bad_extra_leaves_nothing(tmp_path: Path) -> None:
    """
    This function checks that an extra JSON cannot encode is refused before any file is written.

    Args:
        tmp_path (Path): A scratch folder.
    """
    data = _data_file(tmp_path)
    with pytest.raises(ValueError, match="cannot be encoded as JSON"):
        provenance.write_record(data, [], extra={"x": object()})
    assert [p.name for p in tmp_path.iterdir()] == ["gdp.csv"]


def test_write_record_failure_removes_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    This function checks that a failed rename leaves no temp file behind.

    Args:
        tmp_path (Path): A scratch folder.
        monkeypatch (pytest.MonkeyPatch): Makes the rename fail.
    """
    data = _data_file(tmp_path)

    def fail(self: Path, target: Path) -> Path:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(type(data), "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        provenance.write_record(data, [])
    assert [p.name for p in tmp_path.iterdir()] == ["gdp.csv"]


def _refuse_replace(
    monkeypatch: pytest.MonkeyPatch, data: Path, times: int
) -> list[float]:
    """
    This function makes Windows' refusal of a file in use happen on any system.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patches after the test.
        data (Path): Any path; its class gets the refusing ``replace``.
        times (int): How many calls of ``replace`` fail.

    Returns:
        list[float]: The waits asked for so far, in seconds.
    """
    waits: list[float] = []
    left = [times]
    real = type(data).replace

    def refuse(self: Path, target: Path) -> Path:
        if left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Access is denied", str(self), 5, str(target))
        return real(self, target)

    monkeypatch.setattr("wrapkit._files._WINDOWS", True)
    monkeypatch.setattr("wrapkit._files.time.sleep", waits.append)
    monkeypatch.setattr(type(data), "replace", refuse)
    return waits


def test_write_record_waits_for_a_record_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    This function checks that a record another program has open for a moment is still replaced.

    Args:
        tmp_path (Path): A scratch folder.
        monkeypatch (pytest.MonkeyPatch): Refuses the first renames.
    """
    data = _data_file(tmp_path)
    provenance.write_record(data, [_make()])
    waits = _refuse_replace(monkeypatch, data, 3)
    provenance.write_record(data, [_make(content=b"new")])
    assert len(waits) == 3
    assert provenance.read_record(data).retrievals == (_make(content=b"new"),)


def test_write_record_raises_when_the_record_stays_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    This function checks that a record that stays open is an error within a second, and stays as it was.

    Args:
        tmp_path (Path): A scratch folder.
        monkeypatch (pytest.MonkeyPatch): Refuses every rename.
    """
    data = _data_file(tmp_path)
    provenance.write_record(data, [_make()])
    waits = _refuse_replace(monkeypatch, data, 1_000)
    with pytest.raises(PermissionError, match="Cannot replace the file") as caught:
        provenance.write_record(data, [_make(content=b"new")])
    assert caught.value.filename == str(provenance.record_path(data))
    assert 0 < sum(waits) <= 1.0
    assert provenance.read_record(data).retrievals == (_make(),)
    assert len(list(tmp_path.iterdir())) == 2


def test_write_record_in_a_folder_that_refuses_new_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    This function checks that a folder without the right to write is an error at once, not a hang.

    Args:
        tmp_path (Path): A scratch folder.
        monkeypatch (pytest.MonkeyPatch): Refuses every new file.
    """
    data = _data_file(tmp_path)
    provenance.write_record(data, [_make()])
    tried: list[str] = []

    def refuse(path: object, *_args: object, **_kwargs: object) -> int:
        tried.append(str(path))
        if len(tried) > 100:
            pytest.fail("still trying other names")
        raise PermissionError(13, "Access is denied", str(path))

    with monkeypatch.context() as patch:
        patch.setattr("wrapkit._files.open", refuse, raising=False)
        with pytest.raises(PermissionError, match="Cannot create a file") as caught:
            provenance.write_record(data, [_make(content=b"new")])
    assert caught.value.filename == str(tmp_path)
    assert len(tried) == 1
    assert provenance.read_record(data).retrievals == (_make(),)
    assert len(list(tmp_path.iterdir())) == 2


def test_write_record_needs_the_data_file(tmp_path: Path) -> None:
    """
    This function checks that a missing data file (or a folder) is refused.

    Args:
        tmp_path (Path): A scratch folder.
    """
    with pytest.raises(FileNotFoundError, match="not an existing file"):
        provenance.write_record(tmp_path / "missing.csv", [])
    with pytest.raises(FileNotFoundError, match="not an existing file"):
        provenance.write_record(tmp_path, [])


def _tamper(tmp_path: Path, **changes: Any) -> Path:
    """
    This function writes a record and then changes fields of it.

    Args:
        tmp_path (Path): A scratch folder.
        **changes (Any): New values; ``...`` removes the field.

    Returns:
        Path: The record file.
    """
    out = provenance.write_record(_data_file(tmp_path), [_make()])
    raw = json.loads(out.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is ...:
            del raw[key]
        else:
            raw[key] = value
    out.write_text(json.dumps(raw), encoding="utf-8")
    return out


@pytest.mark.parametrize("schema", [2, 0, "1", True, None, ...])
def test_read_record_rejects_other_schemas(tmp_path: Path, schema: object) -> None:
    """
    This function checks that only schema 1 is read.

    Args:
        tmp_path (Path): A scratch folder.
        schema (object): The schema written (``...`` for none).
    """
    out = _tamper(tmp_path, schema=schema)
    with pytest.raises(ValueError, match="schema"):
        provenance.read_record(out)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("file", None),
        ("file_sha256", ...),
        ("data_sha256", 1),
        ("rows", "1"),
        ("rows", False),
        ("columns", ["date"]),
        ("columns", {"date": 1}),
        ("created_at", 0),
        ("environment", []),
        ("retrievals", {}),
        ("retrievals", ...),
        ("extra", None),
    ],
)
def test_read_record_rejects_bad_fields(
    tmp_path: Path, field: str, value: object
) -> None:
    """
    This function checks that a missing or badly typed field is refused and named.

    Args:
        tmp_path (Path): A scratch folder.
        field (str): The field.
        value (object): Its bad value (``...`` removes it).
    """
    out = _tamper(tmp_path, **{field: value})
    with pytest.raises(ValueError, match=field):
        provenance.read_record(out)


def test_read_record_rejects_bad_retrieval(tmp_path: Path) -> None:
    """
    This function checks that a malformed retrieval inside a record is refused.

    Args:
        tmp_path (Path): A scratch folder.
    """
    out = _tamper(tmp_path, retrievals=[_without_url()])
    with pytest.raises(ValueError, match="url"):
        provenance.read_record(out)


def test_read_record_rejects_non_json_and_non_object(tmp_path: Path) -> None:
    """
    This function checks that a file that is not a JSON object is refused.

    Args:
        tmp_path (Path): A scratch folder.
    """
    out = tmp_path / "x.csv.provenance.json"
    out.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not a provenance record"):
        provenance.read_record(out)
    out.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        provenance.read_record(out)


def test_read_record_missing_file(tmp_path: Path) -> None:
    """
    This function checks that reading a record that does not exist fails.

    Args:
        tmp_path (Path): A scratch folder.
    """
    with pytest.raises(FileNotFoundError):
        provenance.read_record(tmp_path / "none.csv")


def test_write_record_warns_about_unknown_times(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    This function checks the warning for requests whose time a Parquet file did not keep.

    Args:
        tmp_path (Path): A scratch folder.
        caplog (pytest.LogCaptureFixture): Catches the warning.
    """
    data = _data_file(tmp_path)
    provenance.write_record(data, [_make()])
    assert caplog.records == []
    unknown = dataclasses.replace(_make(content=b"old"), retrieved_at="")
    provenance.write_record(data, [_make(), unknown])
    (record,) = caplog.records
    assert record.name == "wrapkit.provenance"
    message = record.getMessage()
    assert message.startswith("The provenance record of gdp.csv does not say when 1 of")
    assert "Parquet" in message
    assert "read_record(" in message


def test_read_record_with_an_unknown_time(tmp_path: Path) -> None:
    """
    This function checks a retrieval read from a Parquet file, which does not hold its time.

    Args:
        tmp_path (Path): A scratch folder.
    """
    item = dataclasses.replace(_make(), retrieved_at="")
    data = _data_file(tmp_path)
    provenance.write_record(data, [item])
    assert provenance.read_record(data).retrievals == (item,)
    with pytest.raises(ValueError, match="retrieved_at"):
        _make(retrieved_at="")


def test_record_matches_the_file_it_was_written_for(tmp_path: Path) -> None:
    """
    This function checks that a record counts only while it describes the data file as it is.

    Args:
        tmp_path (Path): A scratch folder.
    """
    data = _data_file(tmp_path)
    assert not provenance.record_matches(data)  # no record
    record = provenance.write_record(data, [_make()])
    assert provenance.record_matches(data)
    data.write_bytes(data.read_bytes() + b"2024-02-01,3\n")
    assert not provenance.record_matches(data)  # another version of the file
    provenance.write_record(data, [])
    assert provenance.record_matches(data)
    record.write_text("{not json", encoding="utf-8")
    assert not provenance.record_matches(data)
    provenance.write_record(data, [])
    data.unlink()
    assert not provenance.record_matches(data)


def test_session_recorder_is_one_process_wide_log() -> None:
    """This function checks that every call returns the same recorder."""
    assert provenance.session_recorder() is provenance.session_recorder()
    assert isinstance(provenance.session_recorder(), provenance.Recorder)
