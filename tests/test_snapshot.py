"""This module tests :mod:`wrapkit.snapshot`."""

from __future__ import annotations  # For postponed evaluation of annotations

import hashlib  # For the expected object digests
import io  # For an output that takes the characters of one code page
import json  # For reading and damaging entry files
import logging  # For the level caplog captures
import os  # For mkfifo, the environment git runs in and the OS name
import shutil  # For finding git
import subprocess  # For running git in tmp_path  # ruff: ignore[suspicious-subprocess-import] - runs git on test folders
import sys  # For skipping the tests that need Windows or POSIX
from pathlib import Path  # For the snapshot folder and its files
from typing import TYPE_CHECKING, Any  # For type hints and a bad mode

import pytest  # For fixtures, parametrize, skips and raises

from wrapkit import (
    _files,  # ruff: ignore[import-private-name] - for the function that writes the files
    snapshot,  # For the module under test
)
from wrapkit.snapshot import (  # For the API under test
    Snapshot,
    SnapshotMiss,
    StoredAnswer,
)

if TYPE_CHECKING:
    from collections.abc import Mapping  # For the type hint of the put helper

WHEN = "2026-12-19T10:15:30Z"
BODY = b'{"value": [1, 2, 3]}'
DIGEST = hashlib.sha256(BODY).hexdigest()


def _record(directory: Path) -> Snapshot:
    """
    This function opens a snapshot in record mode.

    Args:
        directory (Path): The snapshot folder.

    Returns:
        Snapshot: The snapshot.
    """
    return Snapshot(directory, "record")


def _put(
    snap: Snapshot,
    namespace: str = "pkg",
    key: str = "k1",
    content: bytes = BODY,
    *,
    status: int = 200,
    url: str = "https://api.example.org/data?series=A",
    retrieved_at: str = WHEN,
    request: Mapping[str, Any] | None = None,
) -> StoredAnswer:
    """
    This function stores an answer with ordinary defaults.

    Args:
        snap (Snapshot): The snapshot, in record mode.
        namespace (str): The namespace.
        key (str): The key.
        content (bytes): The body.
        status (int): The status code.
        url (str): The URL.
        retrieved_at (str): The retrieval time.
        request (Mapping[str, Any] | None): The request description.

    Returns:
        StoredAnswer: What put returned.
    """
    return snap.put(
        namespace,
        key,
        status=status,
        headers={"Content-Type": "application/json", "ETag": "abc"},
        url=url,
        content=content,
        retrieved_at=retrieved_at,
        request=request,
    )


def _object(directory: Path, digest: str = DIGEST) -> Path:
    """
    This function returns the object file of a digest.

    Args:
        directory (Path): The snapshot folder.
        digest (str): The digest.

    Returns:
        Path: The object file.
    """
    return directory / "objects" / digest[:2] / digest


def _link_or_skip(link: Path, target: Path) -> None:
    """
    This function makes a symlink, or skips the test where that is not allowed.

    Creating a symlink on Windows needs a privilege (or Developer Mode).

    Args:
        link (Path): Where the link goes.
        target (Path): What it points to.
    """
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create a symbolic link here: {exc}")


def _all_files(directory: Path) -> list[str]:
    """
    This function lists every file under a folder, relative and with forward slashes.

    Args:
        directory (Path): The folder.

    Returns:
        list[str]: The sorted relative paths.
    """
    return sorted(
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
    )


def test_round_trip(tmp_path: Path) -> None:
    """This function checks that put stores an answer that get returns unchanged."""
    snap = _record(tmp_path / "snap")
    stored = snap.put(
        "pkg",
        "k1",
        status=200,
        headers={"b": "2", "a": "1"},
        url="https://api.example.org/data?series=A",
        content=BODY,
        retrieved_at=WHEN,
    )
    assert stored == StoredAnswer(
        status=200,
        headers={"a": "1", "b": "2"},
        url="https://api.example.org/data?series=A",
        content=BODY,
        retrieved_at=WHEN,
        content_sha256=DIGEST,
    )
    assert list(stored.headers) == ["a", "b"]
    assert snap.get("pkg", "k1") == stored
    assert Snapshot(tmp_path / "snap").get("pkg", "k1") == stored
    assert snap.get("pkg", "other") is None
    assert snap.get("other", "k1") is None
    assert _object(tmp_path / "snap").read_bytes() == BODY


def test_entry_file_layout_and_line_endings(tmp_path: Path) -> None:
    """This function checks the entry file's fields, sorting, LF line endings and trailing newline."""
    snap = _record(tmp_path)
    _put(snap, request={"method": "GET", "params": [["series", "A"]], "note": "é"})
    raw = (tmp_path / "entries" / "pkg" / "k1.json").read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"}\n")
    assert "é".encode() in raw
    data = json.loads(raw.decode("utf-8"))
    assert data == {
        "schema": 1,
        "status": 200,
        "url": "https://api.example.org/data?series=A",
        "headers": {"Content-Type": "application/json", "ETag": "abc"},
        "content_sha256": DIGEST,
        "size": len(BODY),
        "retrieved_at": WHEN,
        "request": {"method": "GET", "params": [["series", "A"]], "note": "é"},
    }
    text = raw.decode("utf-8")
    assert text == json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def test_request_defaults_to_empty(tmp_path: Path) -> None:
    """This function checks that an entry without a request description stores ``{}``."""
    snap = _record(tmp_path)
    _put(snap)
    data = json.loads((tmp_path / "entries" / "pkg" / "k1.json").read_text("utf-8"))
    assert data["request"] == {}


def test_identical_answers_share_one_object(tmp_path: Path) -> None:
    """This function checks that identical bodies are stored once and an existing object is not rewritten."""
    snap = _record(tmp_path)
    _put(snap, key="a")
    obj = _object(tmp_path)
    before = obj.stat().st_mtime_ns
    os.utime(obj, ns=(before - 10**9, before - 10**9))
    _put(snap, key="b")
    _put(snap, namespace="other", key="a")
    assert obj.stat().st_mtime_ns == before - 10**9
    objects = [p for p in (tmp_path / "objects").rglob("*") if p.is_file()]
    assert objects == [obj]


def test_put_replaces_entry_and_keeps_old_object(tmp_path: Path) -> None:
    """This function checks that the latest put wins and the earlier object stays."""
    snap = _record(tmp_path)
    _put(snap, content=b"old")
    new = _put(snap, content=b"new", status=203)
    assert snap.get("pkg", "k1") == new
    assert new.status == 203
    assert _object(tmp_path, hashlib.sha256(b"old").hexdigest()).read_bytes() == b"old"
    assert snap.verify() == []


def test_answers_recorded_in_this_run_are_known(tmp_path: Path) -> None:
    """This function checks that a second Snapshot of the folder knows what this process stored, while it is there."""
    assert _record(tmp_path).recorded_in_this_run("pkg", "k1") is None
    _put(_record(tmp_path), status=203)
    second = _record(tmp_path)
    assert second.recorded_in_this_run("pkg", "k1") == (203, DIGEST)
    assert second.recorded_in_this_run("pkg", "k2") is None
    assert _record(tmp_path / "other").recorded_in_this_run("pkg", "k1") is None
    (tmp_path / "entries" / "pkg" / "k1.json").unlink()
    assert second.recorded_in_this_run("pkg", "k1") is None


def test_put_repairs_a_damaged_object(tmp_path: Path) -> None:
    """This function checks that recording the same body again rewrites an object whose bytes are wrong."""
    snap = _record(tmp_path)
    _put(snap)
    _object(tmp_path).write_bytes(b"garbage")
    _put(snap)
    assert _object(tmp_path).read_bytes() == BODY
    assert snap.get("pkg", "k1") is not None


def test_no_temp_files_left(tmp_path: Path) -> None:
    """This function checks that puts leave only objects and entries behind."""
    snap = _record(tmp_path)
    _put(snap, key="a")
    _put(snap, key="a", content=b"other")
    _put(snap, key="b")
    other = hashlib.sha256(b"other").hexdigest()
    assert _all_files(tmp_path) == sorted(
        [
            ".gitattributes",
            f"objects/{DIGEST[:2]}/{DIGEST}",
            f"objects/{other[:2]}/{other}",
            "entries/pkg/a.json",
            "entries/pkg/b.json",
        ]
    )


def test_failed_write_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a write interrupted at the rename removes its temp file."""
    snap = _record(tmp_path)

    def broken_replace(self: Path, target: Path) -> Path:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(Path, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        _put(snap)
    assert _all_files(tmp_path) == []


def test_unserialisable_request_writes_nothing(tmp_path: Path) -> None:
    """This function checks that a request JSON cannot encode fails before any file is written."""
    snap = _record(tmp_path)
    with pytest.raises(TypeError):
        _put(snap, request={"when": object()})
    assert _all_files(tmp_path) == []


def test_replay_mode_never_writes(tmp_path: Path) -> None:
    """This function checks that put in replay mode raises and writes nothing."""
    snap = Snapshot(tmp_path, "replay")
    with pytest.raises(RuntimeError, match="replay mode, which never writes"):
        _put(snap)
    assert _all_files(tmp_path) == []


def test_modes_and_properties(tmp_path: Path) -> None:
    """This function checks the mode attributes, the properties and the repr."""
    rec = _record(tmp_path / "new" / "deep")
    assert rec.directory == tmp_path / "new" / "deep"
    assert rec.directory.is_dir()
    assert rec.mode == "record"
    assert rec.recording
    assert not rec.replaying
    rep = Snapshot(str(tmp_path / "new" / "deep"))
    assert rep.mode == "replay"
    assert rep.replaying
    assert not rep.recording
    assert repr(rep) == f"Snapshot({str(tmp_path / 'new' / 'deep')!r}, mode='replay')"


def test_unknown_mode_is_refused(tmp_path: Path) -> None:
    """This function checks that a mode other than record or replay raises ValueError."""
    bad_mode: Any = "write"
    with pytest.raises(ValueError, match="'record' or 'replay'; got 'write'"):
        Snapshot(tmp_path, bad_mode)


def test_replay_needs_an_existing_folder(tmp_path: Path) -> None:
    """This function checks that replay mode refuses a missing folder and names it and the variable."""
    missing = tmp_path / "nowhere"
    with pytest.raises(FileNotFoundError) as info:
        Snapshot(missing, "replay")
    assert str(missing) in str(info.value) or repr(str(missing)) in str(info.value)
    assert snapshot.ENV_DIR in str(info.value)
    assert not missing.exists()


def test_require_returns_the_answer(tmp_path: Path) -> None:
    """This function checks that require returns what get returns."""
    snap = _record(tmp_path)
    stored = _put(snap)
    assert snap.require("pkg", "k1", "GET /data") == stored


def test_require_miss_message(tmp_path: Path) -> None:
    """This function checks that a miss raises SnapshotMiss naming the namespace, key and label."""
    snap = Snapshot(tmp_path)
    with pytest.raises(SnapshotMiss) as info:
        snap.require("pkg", "abc123", "GET https://api.example.org/data?series=B")
    text = str(info.value)
    assert "'pkg'" in text
    assert "'abc123'" in text
    assert "GET https://api.example.org/data?series=B" in text
    assert "no request was sent" in text
    assert isinstance(info.value, LookupError)


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, None),
        ({"WRAPKIT_SNAPSHOT": ""}, None),
        ({"WRAPKIT_SNAPSHOT": "  "}, None),
        ({"WRAPKIT_SNAPSHOT": "off"}, None),
        ({"WRAPKIT_SNAPSHOT": "OFF", "WRAPKIT_SNAPSHOT_DIR": "x"}, None),
        ({"WRAPKIT_SNAPSHOT": "record"}, "record"),
        ({"WRAPKIT_SNAPSHOT": "Record"}, "record"),
        ({"WRAPKIT_SNAPSHOT": "REPLAY"}, "replay"),
        ({"WRAPKIT_SNAPSHOT": " replay "}, "replay"),
    ],
)
def test_from_env(
    tmp_path: Path, environ: dict[str, str], expected: str | None
) -> None:
    """This function checks which environments open a snapshot, and in which mode."""
    env = dict(environ)
    if expected is not None:
        env["WRAPKIT_SNAPSHOT_DIR"] = str(tmp_path)
    snap = Snapshot.from_env(env)
    if expected is None:
        assert snap is None
    else:
        assert snap is not None
        assert snap.mode == expected
        assert snap.directory == tmp_path


def test_from_env_reads_os_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that from_env reads the process environment by default."""
    monkeypatch.delenv("WRAPKIT_SNAPSHOT", raising=False)
    assert Snapshot.from_env() is None
    monkeypatch.setenv("WRAPKIT_SNAPSHOT", "record")
    monkeypatch.setenv("WRAPKIT_SNAPSHOT_DIR", str(tmp_path / "s"))
    snap = Snapshot.from_env()
    assert snap is not None
    assert snap.recording
    assert (tmp_path / "s").is_dir()


def test_from_env_errors(tmp_path: Path) -> None:
    """This function checks the errors for a bad mode, a missing folder variable and a missing folder."""
    with pytest.raises(ValueError, match=r"'record', 'replay' or 'off'.*got 'yes'"):
        Snapshot.from_env(
            {"WRAPKIT_SNAPSHOT": "yes", "WRAPKIT_SNAPSHOT_DIR": str(tmp_path)}
        )
    with pytest.raises(ValueError, match="WRAPKIT_SNAPSHOT_DIR does not name"):
        Snapshot.from_env({"WRAPKIT_SNAPSHOT": "replay"})
    with pytest.raises(ValueError, match="WRAPKIT_SNAPSHOT_DIR does not name"):
        Snapshot.from_env({"WRAPKIT_SNAPSHOT": "record", "WRAPKIT_SNAPSHOT_DIR": " "})
    with pytest.raises(FileNotFoundError, match="WRAPKIT_SNAPSHOT_DIR"):
        Snapshot.from_env(
            {
                "WRAPKIT_SNAPSHOT": "replay",
                "WRAPKIT_SNAPSHOT_DIR": str(tmp_path / "missing"),
            }
        )


@pytest.mark.parametrize(
    "name",
    ["", ".hidden", "../up", "a/b", "a\\b", "with space", "é", "x" * 201, ".."],
)
def test_unsafe_names_are_refused(tmp_path: Path, name: str) -> None:
    """This function checks that unsafe namespaces and keys raise ValueError in get, require and put."""
    snap = _record(tmp_path)
    with pytest.raises(ValueError, match="snapshot namespace"):
        snap.get(name, "k")
    with pytest.raises(ValueError, match="snapshot key"):
        snap.get("pkg", name)
    with pytest.raises(ValueError, match="snapshot key"):
        snap.require("pkg", name, "label")
    with pytest.raises(ValueError, match="snapshot namespace"):
        _put(snap, namespace=name)
    with pytest.raises(ValueError, match="snapshot key"):
        _put(snap, key=name)
    assert _all_files(tmp_path) == []


def test_windows_device_names_are_refused(tmp_path: Path) -> None:
    """This function checks that a device name is refused for what it is, not for its characters."""
    with pytest.raises(
        ValueError, match="A snapshot namespace cannot be a Windows device name"
    ):
        _put(_record(tmp_path), namespace="CON")
    with pytest.raises(
        ValueError, match="A snapshot key cannot be a Windows device name"
    ):
        _record(tmp_path).get("pkg", "nul.x")


def test_a_namespace_cannot_end_with_a_dot(tmp_path: Path) -> None:
    """This function checks that put refuses a name Windows would shorten to another; reading still allows it."""
    snap = _record(tmp_path)
    with pytest.raises(ValueError, match=r"cannot end with a dot; got 'pkg\.'"):
        _put(snap, namespace="pkg.")
    assert _all_files(tmp_path) == []
    assert snap.get("pkg.", "k1") is None
    _put(snap, key="k.")
    assert snap.get("pkg", "k.") is not None


@pytest.mark.parametrize(
    "value",
    [
        "2026-12-19 10:15:30Z",
        "2026-12-19T10:15:30",
        "2026-12-19T10:15:30+00:00",
        "2026-12-19T10:15:30.5Z",
        "2026-1-19T10:15:30Z",
        "2026-13-19T10:15:30Z",
        "2026-02-30T10:15:30Z",
        "2026-12-19T25:15:30Z",
        "",
    ],
)
def test_retrieved_at_is_validated(tmp_path: Path, value: str) -> None:
    """This function checks that put refuses a retrieval time that is not ISO 8601 UTC."""
    snap = _record(tmp_path)
    with pytest.raises(ValueError, match="retrieved_at must be an ISO 8601 UTC time"):
        _put(snap, retrieved_at=value)
    assert _all_files(tmp_path) == []


def test_missing_object_raises(tmp_path: Path) -> None:
    """This function checks that an entry whose object is gone raises ValueError naming it."""
    snap = _record(tmp_path)
    _put(snap)
    _object(tmp_path).unlink()
    with pytest.raises(ValueError, match=r"pkg/k1 .*missing"):
        snap.get("pkg", "k1")
    with pytest.raises(ValueError, match="pkg/k1"):
        snap.require("pkg", "k1", "label")


def test_corrupted_object_raises(tmp_path: Path) -> None:
    """This function checks that an object whose bytes do not match the entry raises ValueError."""
    snap = _record(tmp_path)
    _put(snap)
    _object(tmp_path).write_bytes(b"tampered")
    with pytest.raises(ValueError, match=r"pkg/k1 .*damaged"):
        snap.get("pkg", "k1")


def test_size_mismatch_raises(tmp_path: Path) -> None:
    """This function checks that an entry whose size disagrees with its object raises ValueError."""
    snap = _record(tmp_path)
    _put(snap)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    data = json.loads(entry.read_text("utf-8"))
    data["size"] += 1
    entry.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        snap.get("pkg", "k1")


def test_other_schema_raises(tmp_path: Path) -> None:
    """This function checks that an entry in another format version raises ValueError."""
    snap = _record(tmp_path)
    _put(snap)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    data = json.loads(entry.read_text("utf-8"))
    data["schema"] = 2
    entry.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="format version 2"):
        snap.get("pkg", "k1")


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{not json",
        b"\xff\xfe",
        b"[1, 2]",
        b'{"schema": 1}',
        b'{"schema": true}',
    ],
)
def test_undecodable_entry_is_absent(tmp_path: Path, raw: bytes) -> None:
    """This function checks that an entry file that cannot be decoded counts as no entry."""
    snap = _record(tmp_path)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    entry.parent.mkdir(parents=True)
    entry.write_bytes(raw)
    assert snap.get("pkg", "k1") is None
    with pytest.raises(SnapshotMiss):
        snap.require("pkg", "k1", "label")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "200"),
        ("status", True),
        ("url", None),
        ("headers", ["a"]),
        ("headers", {"a": 1}),
        ("content_sha256", "../../../etc/passwd"),
        ("content_sha256", DIGEST.upper()),
        ("size", 1.5),
        ("retrieved_at", 0),
    ],
)
def test_malformed_field_is_absent(tmp_path: Path, field: str, value: object) -> None:
    """This function checks that an entry with a missing or mistyped field counts as no entry."""
    snap = _record(tmp_path)
    _put(snap)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    data = json.loads(entry.read_text("utf-8"))
    data[field] = value
    entry.write_text(json.dumps(data), encoding="utf-8")
    assert snap.get("pkg", "k1") is None


def test_entry_nested_too_deeply_is_absent(tmp_path: Path) -> None:
    """This function checks that an entry JSON cannot read for its depth is unreadable, not a RecursionError."""
    snap = _record(tmp_path)
    _put(snap)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    entry.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    assert snap.get("pkg", "k1") is None
    (problem,) = snap.verify()
    assert problem.startswith("Unreadable entry pkg/k1")


def test_symlinked_entry_is_ignored(tmp_path: Path) -> None:
    """This function checks that a symlink at the entry name is not followed, and put replaces the link."""
    snap = _record(tmp_path / "snap")
    _put(snap, key="real")
    target = tmp_path / "snap" / "entries" / "pkg" / "real.json"
    link = tmp_path / "snap" / "entries" / "pkg" / "k1.json"
    _link_or_skip(link, target)
    assert snap.get("pkg", "k1") is None
    assert [key for _, key, _ in snap.entries()] == ["real"]
    problems = snap.verify()
    assert len(problems) == 1
    assert "Unreadable entry pkg/k1" in problems[0]
    _put(snap, key="k1", status=201)
    assert not link.is_symlink()
    answer = snap.get("pkg", "k1")
    assert answer is not None
    assert answer.status == 201
    real = snap.get("pkg", "real")
    assert real is not None
    assert real.status == 200


def test_symlinked_object_raises(tmp_path: Path) -> None:
    """This function checks that an object that is a symlink is treated as missing."""
    snap = _record(tmp_path / "snap")
    _put(snap)
    outside = tmp_path / "outside"
    outside.write_bytes(BODY)
    obj = _object(tmp_path / "snap")
    obj.unlink()
    _link_or_skip(obj, outside)
    with pytest.raises(ValueError, match="missing"):
        snap.get("pkg", "k1")
    assert any("not a regular file" in p for p in snap.verify())


def test_directory_at_entry_name_is_ignored(tmp_path: Path) -> None:
    """This function checks that a directory at the entry name counts as no entry."""
    snap = _record(tmp_path)
    (tmp_path / "entries" / "pkg" / "k1.json").mkdir(parents=True)
    assert snap.get("pkg", "k1") is None


def test_fifo_entry_is_never_opened(tmp_path: Path) -> None:
    """This function checks that a FIFO at the entry name is a miss, decided without opening it."""
    if sys.platform == "win32":
        pytest.skip("FIFOs are POSIX only")
    snap = _record(tmp_path)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    entry.parent.mkdir(parents=True)
    os.mkfifo(entry)
    assert snap.get("pkg", "k1") is None


def test_entries_are_sorted(tmp_path: Path) -> None:
    """This function checks that entries come sorted by namespace, then key, and skip stray files."""
    snap = _record(tmp_path)
    for namespace, key in [
        ("zeta", "a"),
        ("alpha", "b"),
        ("alpha", "a-b"),
        ("alpha", "a"),
        ("mid", "x"),
    ]:
        _put(snap, namespace=namespace, key=key, content=f"{namespace}/{key}".encode())
    folder = tmp_path / "entries" / "alpha"
    (folder / "notes.txt").write_text("not an entry", encoding="utf-8")
    (folder / "a.json.123.tmp").write_text("{}", encoding="utf-8")
    (folder / ".hidden.json").write_text("{}", encoding="utf-8")
    (tmp_path / "entries" / ".git").mkdir()
    (tmp_path / "entries" / "stray.json").write_text("{}", encoding="utf-8")
    listed = [(ns, key, answer.content) for ns, key, answer in snap.entries()]
    assert listed == [
        ("alpha", "a", b"alpha/a"),
        ("alpha", "a-b", b"alpha/a-b"),
        ("alpha", "b", b"alpha/b"),
        ("mid", "x", b"mid/x"),
        ("zeta", "a", b"zeta/a"),
    ]


def test_entries_of_an_empty_snapshot(tmp_path: Path) -> None:
    """This function checks that a new snapshot has no entries and verifies clean."""
    snap = _record(tmp_path)
    assert list(snap.entries()) == []
    assert snap.verify() == []


def test_entries_raise_on_damage(tmp_path: Path) -> None:
    """This function checks that listing a damaged snapshot raises rather than skipping the entry."""
    snap = _record(tmp_path)
    _put(snap)
    _object(tmp_path).unlink()
    with pytest.raises(ValueError, match="missing"):
        list(snap.entries())


def test_verify_findings(tmp_path: Path) -> None:
    """This function checks that verify reports each kind of problem, in a stable order."""
    snap = _record(tmp_path)
    _put(snap, key="gone", content=b"gone")
    _put(snap, key="bad", content=b"bad")
    _put(snap, key="good", content=b"good")
    gone = hashlib.sha256(b"gone").hexdigest()
    bad = hashlib.sha256(b"bad").hexdigest()
    _object(tmp_path, gone).unlink()
    _object(tmp_path, bad).write_bytes(b"BAD")
    (tmp_path / "entries" / "pkg" / "junk.json").write_text("{", encoding="utf-8")
    other = hashlib.sha256(b"misplaced").hexdigest()
    wrong_folder = tmp_path / "objects" / ("00" if other[:2] != "00" else "01")
    wrong_folder.mkdir()
    (wrong_folder / other).write_bytes(b"misplaced")
    (wrong_folder / "leftover.tmp").write_bytes(b"ignored")
    problems = snap.verify()
    assert len(problems) == 5
    assert "pkg/bad" in problems[0]
    assert "damaged" in problems[0]
    assert "pkg/gone" in problems[1]
    assert "missing" in problems[1]
    assert problems[2].startswith("Unreadable entry pkg/junk")
    object_lines = problems[3:]
    assert any(bad in line and "differs from its name" in line for line in object_lines)
    assert any(other in line and "not in folder" in line for line in object_lines)
    assert snap.verify() == problems


def test_verify_reports_other_schema(tmp_path: Path) -> None:
    """This function checks that verify reports an entry in another format version."""
    snap = _record(tmp_path)
    _put(snap)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    data = json.loads(entry.read_text("utf-8"))
    data["schema"] = 0
    entry.write_text(json.dumps(data), encoding="utf-8")
    problems = snap.verify()
    assert len(problems) == 1
    assert "format version 0" in problems[0]


def test_cli_list(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that list prints one tab-separated line per entry."""
    snap = _record(tmp_path)
    _put(snap, namespace="b", key="k", content=b"12345")
    _put(snap, namespace="a", key="k", status=404, url="https://x.test/a")
    assert snapshot.main(["list", str(tmp_path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [
        f"a\tk\t404\t{len(BODY)}\t{WHEN}\thttps://x.test/a",
        f"b\tk\t200\t5\t{WHEN}\thttps://api.example.org/data?series=A",
    ]


def test_cli_list_damaged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that list exits 1 with a message when an entry is damaged."""
    snap = _record(tmp_path)
    _put(snap)
    _object(tmp_path).unlink()
    assert snapshot.main(["list", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert captured.err.startswith("error: ")
    assert "missing" in captured.err


def test_cli_verify_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that verify prints OK and the entry count on a sound snapshot."""
    snap = _record(tmp_path)
    _put(snap, key="a")
    _put(snap, key="b")
    assert snapshot.main(["verify", str(tmp_path)]) == 0
    digest = snap.digest()
    assert capsys.readouterr().out == f"OK: 2 entries\nDigest: {digest}\n"
    assert snapshot.main(["verify", str(tmp_path), "--digest", digest.upper()]) == 0
    capsys.readouterr()
    assert snapshot.main(["verify", str(tmp_path), "--digest", "0" * 64]) == 1
    assert capsys.readouterr().out == (
        f"Digest {digest} differs from the expected {'0' * 64}.\n"
    )


def test_cli_verify_problems(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that verify prints each problem and exits 1."""
    snap = _record(tmp_path)
    _put(snap)
    _object(tmp_path).write_bytes(b"x")
    assert snapshot.main(["verify", str(tmp_path)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2
    assert "pkg/k1" in out[0]


@pytest.mark.parametrize("command", ["list", "verify"])
def test_cli_folder_that_is_not_a_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """This function checks that both commands exit 1 for an empty folder and for the one above a snapshot."""
    folder = tmp_path / "package"
    folder.mkdir()
    assert snapshot.main([command, str(folder)]) == 1
    _put(_record(folder / "snapshot"))
    capsys.readouterr()
    assert snapshot.main([command, str(folder)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "holds no snapshot entry" in captured.err
    assert "the folder that holds 'entries' and 'objects'" in captured.err
    assert snapshot.main([command, str(folder / "snapshot")]) == 0


@pytest.mark.parametrize("command", ["list", "verify"])
def test_cli_output_with_other_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """This function checks that an output limited to one code page gets other letters escaped, not an error."""
    folder = tmp_path / "zażółć"
    _put(_record(folder), url="https://x.test/zażółć")
    if command == "verify":
        _object(folder).unlink()
    output = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", output)
    assert snapshot.main([command, str(folder)]) == (command == "verify")
    output.seek(0)
    assert "za\\u017có\\u0142\\u0107" in output.read()


def test_cli_missing_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that both commands exit 1 for a folder that does not exist."""
    for command in ("list", "verify"):
        assert snapshot.main([command, str(tmp_path / "none")]) == 1
        assert "does not exist" in capsys.readouterr().err
    assert not (tmp_path / "none").exists()


def test_cli_usage_errors(capsys: pytest.CaptureFixture[str]) -> None:
    """This function checks that a missing or unknown command is a usage error (exit 2)."""
    for argv in ([], ["delete", "x"], ["list"]):
        with pytest.raises(SystemExit) as info:
            snapshot.main(argv)
        assert info.value.code == 2
    assert "usage: python -m wrapkit.snapshot" in capsys.readouterr().err


def test_public_names() -> None:
    """This function checks the module's constants and exports."""
    assert snapshot.SCHEMA == 1
    assert snapshot.ENV_DIR == "WRAPKIT_SNAPSHOT_DIR"
    assert snapshot.ENV_MODE == "WRAPKIT_SNAPSHOT"
    assert snapshot.ENV_DIGEST == "WRAPKIT_SNAPSHOT_DIGEST"
    assert set(snapshot.__all__) == {
        "ENV_DIGEST",
        "ENV_DIR",
        "ENV_MODE",
        "SCHEMA",
        "Mode",
        "Snapshot",
        "SnapshotMiss",
        "StoredAnswer",
        "main",
    }


def test_verify_reports_an_object_that_is_not_a_file(tmp_path: Path) -> None:
    """This function checks that a directory at an object name is reported, not opened."""
    snap = _record(tmp_path)
    _object(tmp_path).mkdir(parents=True)
    problems = snap.verify()
    assert problems == [f"Object {_object(tmp_path)} is not a regular file."]


def test_digest_is_fixed_and_covers_every_replayed_field(tmp_path: Path) -> None:
    """This function checks the digest's canonical form, and that each field an edit could touch changes it."""
    snap = _record(tmp_path)
    _put(snap, key="b")
    _put(snap, key="a", content=b"other")
    lines = b"".join(
        json.dumps(
            [
                "pkg",
                key,
                200,
                answer.url,
                sorted(answer.headers.items()),
                WHEN,
                answer.content_sha256,
            ],
            separators=(",", ":"),
        ).encode()
        + b"\n"
        for key, answer in (("a", snap.get("pkg", "a")), ("b", snap.get("pkg", "b")))
        if answer is not None
    )
    digest = snap.digest()
    assert digest == hashlib.sha256(lines).hexdigest()
    assert Snapshot(tmp_path).digest() == digest
    assert Snapshot(tmp_path, digest=digest.upper()).replaying
    assert (
        Snapshot(tmp_path / "x", "record").digest() == hashlib.sha256(b"").hexdigest()
    )
    for change in (
        {"status": 404},
        {"url": "https://api.example.org/data?series=B"},
        {"headers": {"Content-Type": "text/csv"}},
        {"retrieved_at": "2026-12-19T10:15:31Z"},
    ):
        entry = tmp_path / "entries" / "pkg" / "b.json"
        kept = entry.read_bytes()
        data = json.loads(kept)
        data.update(change)
        entry.write_text(json.dumps(data), encoding="utf-8")
        assert snap.digest() != digest, change
        entry.write_bytes(kept)
    assert snap.digest() == digest


def test_digest_does_not_depend_on_the_operating_system(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks the digest with capitals in a namespace, and that 0.11.8's on Windows still holds."""
    snap = _record(tmp_path)
    for namespace in ("alpha", "Zeta"):
        snap.put(
            namespace,
            "k",
            status=200,
            headers={},
            url="https://x/",
            content=namespace.encode(),
            retrieved_at="2026-12-25T00:00:00Z",
        )
    assert [namespace for namespace, _, _ in snap.entries()] == ["Zeta", "alpha"]
    # What wrapkit 0.11.8 gave on Linux, and on Windows.
    everywhere = "1ece214b70759fdbe39ed9d0678d1a34fca41301d0cfdb7572e84dfc0d8324ff"
    on_windows = "e158ed742fcd874546524ebe5730cae11ea241ac1ab27794d61040df0966a389"
    assert snap.digest() == everywhere
    for published in (everywhere, on_windows, on_windows.upper()):
        assert Snapshot(tmp_path, digest=published).replaying
        assert snapshot.main(["verify", str(tmp_path), "--digest", published]) == 0
        assert published.lower() in capsys.readouterr().out
    with pytest.raises(ValueError, match=f"has digest {everywhere}"):
        Snapshot(tmp_path, digest="0" * 64)


def test_request_description_is_returned_and_left_out_of_the_digest(
    tmp_path: Path,
) -> None:
    """This function checks that get returns the stored request, or an empty mapping, and that the digest ignores it."""
    snap = _record(tmp_path)
    plain = _put(snap)
    assert plain.request == {}
    digest = snap.digest()
    described = _put(
        snap, request={"method": "GET", "params": [("a", "1")], "accept_headers": {}}
    )
    assert described.request["params"] == [["a", "1"]]  # lists, as get returns them
    assert snap.get("pkg", "k1") == described
    assert snap.digest() == digest
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    data = json.loads(entry.read_text("utf-8"))
    for odd in ({"request": None}, {"request": ["GET"]}, {}):
        kept = {k: v for k, v in data.items() if k != "request"}
        entry.write_text(json.dumps({**kept, **odd}), encoding="utf-8")
        answer = snap.get("pkg", "k1")
        assert answer is not None
        assert answer.request == {}
        assert snap.digest() == digest
        assert snap.verify() == []


def test_a_consistent_edit_passes_verify_but_not_the_digest(tmp_path: Path) -> None:
    """This function checks that an object edited with its entry is caught by the published digest only."""
    snap = _record(tmp_path)
    _put(snap)
    published = snap.digest()
    forged = b'{"value": [9, 9, 9]}'
    _put(
        snap, content=forged
    )  # the object and the entry's digest and size, both updated
    assert snap.verify() == []
    with pytest.raises(ValueError, match="not the expected") as raised:
        Snapshot(tmp_path, digest=published)
    assert snap.digest() in str(raised.value)
    env = {
        "WRAPKIT_SNAPSHOT": "replay",
        "WRAPKIT_SNAPSHOT_DIR": str(tmp_path),
        "WRAPKIT_SNAPSHOT_DIGEST": f" {published} ",
    }
    with pytest.raises(ValueError, match="not the expected"):
        Snapshot.from_env(env)
    env["WRAPKIT_SNAPSHOT_DIGEST"] = snap.digest()
    replay = Snapshot.from_env(env)
    assert replay is not None
    assert replay.require("pkg", "k1", "x").content == forged
    env["WRAPKIT_SNAPSHOT"] = "record"  # the digest is for replay only
    assert Snapshot.from_env(env) is not None


def test_digest_option_errors(tmp_path: Path) -> None:
    """This function checks that a digest is refused in record mode or when it is not 64 hex digits."""
    with pytest.raises(ValueError, match="record mode"):
        Snapshot(tmp_path, "record", digest="0" * 64)
    with pytest.raises(ValueError, match="64 hex digits"):
        Snapshot(tmp_path, digest="abc")
    _put(_record(tmp_path))
    _object(tmp_path).write_bytes(b"x")
    with pytest.raises(ValueError, match="damaged"):
        Snapshot(tmp_path, digest="0" * 64)


def test_record_never_writes_through_a_symlinked_folder(tmp_path: Path) -> None:
    """This function checks that put refuses a namespace or object folder that is a symlink, and writes nothing outside."""
    folder = tmp_path / "snap"
    snap = _record(folder)
    (folder / "objects").write_bytes(b"not a folder")
    with pytest.raises(ValueError, match="symlink or not a folder"):
        _put(snap)
    (folder / "objects").unlink()
    outside = tmp_path / "outside"
    outside.mkdir()
    (folder / "entries").mkdir()
    _link_or_skip(folder / "entries" / "pkg", outside)
    with pytest.raises(ValueError, match="symlink or not a folder"):
        _put(snap)
    assert list(outside.iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="junctions exist on Windows only")
@pytest.mark.parametrize("place", ["entries", "entries/pkg", "objects"])
def test_record_never_writes_through_a_junction(tmp_path: Path, place: str) -> None:
    """This function checks that put refuses a folder that is a Windows junction, and writes nothing outside."""
    snap = _record(tmp_path / "snap")
    outside = tmp_path / "outside"
    outside.mkdir()
    junction = tmp_path / "snap" / place
    junction.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed arguments
        ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],  # ruff: ignore[start-process-with-partial-path]
        check=True,
        capture_output=True,
    )
    with pytest.raises(ValueError, match="which is a junction"):
        _put(snap)
    assert list(outside.iterdir()) == []


def test_cli_list_escapes_control_characters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that list shows control characters in a stored URL escaped, not raw."""
    _put(_record(tmp_path), url="https://x.test/\x1b[2J\tdata\x9b")
    assert snapshot.main(["list", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert out.rstrip("\n").endswith("https://x.test/\\x1b[2J\\x09data\\x9b")
    assert out.count("\t") == 5


# --------------------------------------------------------------------------- #
# Files Windows refuses for a moment, because another thread or program uses them
# --------------------------------------------------------------------------- #


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """
    This function records the waits instead of sleeping, with the Windows behaviour switched on.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patches after the test.

    Returns:
        list[float]: The waits asked for so far, in seconds.
    """
    seen: list[float] = []
    monkeypatch.setattr("wrapkit._files._WINDOWS", True)
    monkeypatch.setattr("wrapkit._files.time.sleep", seen.append)
    return seen


def _refuse(
    monkeypatch: pytest.MonkeyPatch, method: str, name: str, times: int = 1_000
) -> None:
    """
    This function makes a ``Path`` method fail for one file, as Windows does while the file is in use.

    Args:
        monkeypatch (pytest.MonkeyPatch): Undoes the patch after the test.
        method (str): ``"replace"`` (``name`` is then the file replaced) or
            ``"read_bytes"``.
        name (str): The file's name.
        times (int): How many calls fail before the file is free.
    """
    real = getattr(Path, method)
    left = [times]

    def _method(self: Path, *args: Any) -> Any:
        """This function refuses the named file until the failures are used up."""
        path = args[0] if args else self
        if path.name == name and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Access is denied", str(path))
        return real(self, *args)

    monkeypatch.setattr(Path, method, _method)


@pytest.mark.parametrize("name", [DIGEST, "k1.json"])
def test_put_waits_for_a_file_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float], name: str
) -> None:
    """This function checks that put tries again while Windows refuses to replace an object or an entry."""
    snap = _record(tmp_path)
    _refuse(monkeypatch, "replace", name, times=3)
    stored = _put(snap)
    assert len(waits) == 3
    assert snap.get("pkg", "k1") == stored
    assert snap.verify() == []
    assert [f for f in _all_files(tmp_path) if f.endswith(".tmp")] == []


def test_put_interrupted_with_the_temp_file_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that a cleanup that fails does not hide the Ctrl+C that stopped the recording."""
    snap = _record(tmp_path)

    def _interrupted(*_a: object, **_k: object) -> None:
        """This function simulates Ctrl+C during the swap."""
        raise KeyboardInterrupt

    def _in_use(*_a: object, **_k: object) -> None:
        """This function simulates another program holding the temp file open."""
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr("wrapkit._files.time.sleep", lambda _: None)
    monkeypatch.setattr("pathlib.Path.replace", _interrupted)
    monkeypatch.setattr("pathlib.Path.unlink", _in_use)
    with pytest.raises(KeyboardInterrupt):
        _put(snap)


def test_put_accepts_an_object_another_thread_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    """This function checks that an object that cannot be replaced is accepted when it already holds the bytes."""
    snap = _record(tmp_path)
    real_replace = Path.replace

    def _replace(self: Path, target: Path) -> Path:
        """This function stores the object as another thread would, and then refuses to replace it."""
        if target.name == DIGEST:
            target.write_bytes(BODY)
            raise PermissionError(13, "Access is denied", str(target))
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", _replace)
    stored = _put(snap)
    assert waits
    assert snap.get("pkg", "k1") == stored
    assert _all_files(tmp_path) == [
        ".gitattributes",
        "entries/pkg/k1.json",
        f"objects/{DIGEST[:2]}/{DIGEST}",
    ]


@pytest.mark.parametrize("name", [DIGEST, "k1.json"])
def test_put_raises_when_a_file_stays_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float], name: str
) -> None:
    """This function checks that a recording never loses an answer silently, and that no temp file stays."""
    snap = _record(tmp_path)
    earlier = _put(snap, content=b"earlier")
    _object(tmp_path).parent.mkdir(exist_ok=True)
    _object(tmp_path).write_bytes(b"damaged")
    _refuse(monkeypatch, "replace", name)
    with pytest.raises(PermissionError):
        _put(snap)
    assert 0 < sum(waits) <= 1.0
    assert snap.get("pkg", "k1") == earlier
    assert [f for f in _all_files(tmp_path) if f.endswith(".tmp")] == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_put_while_a_reader_holds_the_entry_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks a real reader: put waits until it closes the entry, or raises and changes nothing."""
    snap = _record(tmp_path)
    earlier = _put(snap)
    entry = tmp_path / "entries" / "pkg" / "k1.json"
    files = _all_files(tmp_path)
    monkeypatch.setattr("wrapkit._files.time.sleep", lambda _: None)
    with entry.open("rb"):
        with pytest.raises(PermissionError):
            _put(snap, status=203)
        assert snap.get("pkg", "k1") == earlier
        assert _all_files(tmp_path) == files
    with entry.open("rb") as reader:
        # The reader closes the entry while put waits for the first time.
        monkeypatch.setattr("wrapkit._files.time.sleep", lambda _: reader.close())
        later = _put(snap, status=203)
    assert snap.get("pkg", "k1") == later
    assert _all_files(tmp_path) == files


@pytest.mark.parametrize("name", [DIGEST, "k1.json"])
def test_replay_waits_for_a_file_being_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float], name: str
) -> None:
    """This function checks that a file Windows refuses to open for a moment is no miss and no damage."""
    stored = _put(_record(tmp_path))
    snap = Snapshot(tmp_path, "replay")
    _refuse(monkeypatch, "read_bytes", name, times=3)
    assert snap.require("pkg", "k1", "GET /data") == stored
    assert len(waits) == 3
    _refuse(monkeypatch, "read_bytes", name, times=3)
    assert snap.verify() == []


def test_replay_of_a_file_that_stays_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    """This function checks that an entry that cannot be read at all is still a miss, and an object still an error."""
    _put(_record(tmp_path))
    snap = Snapshot(tmp_path, "replay")
    with monkeypatch.context() as patch:
        _refuse(patch, "read_bytes", "k1.json")
        with pytest.raises(SnapshotMiss):
            snap.require("pkg", "k1", "GET /data")
    _refuse(monkeypatch, "read_bytes", DIGEST)
    with pytest.raises(ValueError, match="missing"):
        snap.require("pkg", "k1", "GET /data")
    assert waits


# --------------------------------------------------------------------------- #
# Snapshots committed to git
# --------------------------------------------------------------------------- #

RULES = b"/entries/** -text\n/objects/** -text\n"

GIT = shutil.which("git")

needs_git = pytest.mark.skipif(GIT is None, reason="git is not installed")

#: Answers as APIs send them: with Unix, Windows and mixed line endings, and binary.
ANSWERS = {
    "unix": b"date,value\n2026,1\n",
    "windows": b"date,value\r\n2026,1\r\n",
    "mixed": b"date,value\r\n2026,1\n2027,2\r\n",
    "json": b'{\n  "value": 1\n}\n',
    "binary": b"\x00\r\n\x01\n",
}


def _git(folder: Path, *args: str) -> str:
    """
    This function runs git in a folder, with none of the user's or the computer's settings.

    Args:
        folder (Path): The working directory.
        *args (str): The git arguments.

    Returns:
        str: What git printed.
    """
    assert GIT is not None
    # GIT_* variables point git at another repository when a hook runs the
    # tests; the home folder can hold settings and attributes of its own.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env |= {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ATTR_NOSYSTEM": "1",
        "HOME": str(Path.home()),
        "XDG_CONFIG_HOME": str(Path.home()),
    }
    author = ("-c", "user.name=a", "-c", "user.email=a@example.org")
    command = [GIT, *author, *args]
    done = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - git, no shell
        command, cwd=folder, env=env, check=True, capture_output=True, text=True
    )
    return done.stdout


def _repository(folder: Path, autocrlf: str | None, rules: str = "") -> Path:
    """
    This function makes a git repository with a snapshot of :data:`ANSWERS`, not yet committed.

    Args:
        folder (Path): The repository, created here.
        autocrlf (str | None): Its ``core.autocrlf``; unset when ``None``.
        rules (str): What the repository's own ``.gitattributes`` holds.

    Returns:
        Path: The snapshot folder.
    """
    folder.mkdir()
    _git(folder, "init", "-q")
    if autocrlf is not None:
        _git(folder, "config", "core.autocrlf", autocrlf)
    if rules:
        (folder / ".gitattributes").write_text(rules, encoding="utf-8", newline="\n")
    snap = _record(folder / "snapshot")
    for key, content in ANSWERS.items():
        _put(snap, key=key, content=content)
    return folder / "snapshot"


def _commit_all(folder: Path) -> None:
    """
    This function commits everything in a repository.

    Args:
        folder (Path): The repository.
    """
    _git(folder, "add", "-A")
    _git(folder, "commit", "-q", "-m", "snapshot")


def _clone(folder: Path, autocrlf: str | None) -> Path:
    """
    This function clones a repository.

    Args:
        folder (Path): The repository.
        autocrlf (str | None): ``core.autocrlf`` of the clone; unset when
            ``None``.

    Returns:
        Path: The clone's snapshot folder.
    """
    clone = folder.with_name(folder.name + "-clone")
    options = () if autocrlf is None else ("-c", f"core.autocrlf={autocrlf}")
    _git(folder.parent, "clone", "-q", *options, folder.name, clone.name)
    return clone / "snapshot"


def _contents(folder: Path) -> dict[str, bytes]:
    """
    This function reads every file under a folder.

    Args:
        folder (Path): The folder.

    Returns:
        dict[str, bytes]: The files' bytes by relative path.
    """
    return {name: (folder / name).read_bytes() for name in _all_files(folder)}


def _damaged(folder: Path) -> set[str]:
    """
    This function names the answers of :data:`ANSWERS` whose stored bytes have changed.

    Args:
        folder (Path): The snapshot folder.

    Returns:
        set[str]: Their keys.
    """
    return {
        key
        for key, content in ANSWERS.items()
        if _object(folder, hashlib.sha256(content).hexdigest()).read_bytes() != content
    }


def test_recording_switches_off_line_ending_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This function checks that the first put, and only that one, writes .gitattributes, before the answer."""
    written: list[str] = []
    real_write = _files.write_atomic

    def _write(path: Path, data: bytes) -> None:
        """This function notes the files written, in order."""
        written.append(path.name)
        real_write(path, data)

    monkeypatch.setattr(snapshot, "write_atomic", _write)
    snap = _record(tmp_path)
    assert _all_files(tmp_path) == []
    _put(snap)
    _put(snap, key="k2")
    assert written == [".gitattributes", DIGEST, "k1.json", "k2.json"]
    text = (tmp_path / ".gitattributes").read_bytes()
    assert text.startswith(b"# ")
    assert text.endswith(b"\n/.gitattributes -text\n" + RULES)


@needs_git
def test_the_git_rules_leave_other_files_alone(tmp_path: Path) -> None:
    """This function checks that a project recorded into its own root folder keeps its other files under git's rules."""
    _put(_record(tmp_path))
    _git(tmp_path, "init", "-q")
    shown = _git(
        tmp_path,
        "check-attr",
        "text",
        "data.csv",
        "sub/objects/a",
        "objects/ab/c",
        "entries/pkg/k.json",
    )
    assert [line.rpartition(" ")[2] for line in shown.splitlines()] == [
        "unspecified",
        "unspecified",
        "unset",
        "unset",
    ]


@pytest.mark.parametrize("rules", [b"", b"* text=auto\r\n"])
def test_an_existing_gitattributes_is_left_alone(tmp_path: Path, rules: bytes) -> None:
    """This function checks that a .gitattributes already in the folder keeps its content, even an empty one."""
    (tmp_path / ".gitattributes").write_bytes(rules)
    _put(_record(tmp_path))
    assert (tmp_path / ".gitattributes").read_bytes() == rules


@pytest.mark.parametrize(
    ("rules", "warnings"),
    [(b"* text=auto\n", 1), (b"", 1), (b"* -text\n", 0), (b"objects/** binary\n", 0)],
)
def test_a_gitattributes_that_protects_nothing_is_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, rules: bytes, warnings: int
) -> None:
    """This function checks that one warning says when the file already there lets git convert line endings."""
    (tmp_path / ".gitattributes").write_bytes(rules)
    snap = _record(tmp_path)
    _put(snap)
    _put(snap, key="k2")
    assert len(caplog.records) == warnings
    assert all("does not switch off" in text for text in caplog.messages)


def test_a_linked_gitattributes_is_left_alone(tmp_path: Path) -> None:
    """This function checks that nothing is written through a .gitattributes that is a dangling symlink."""
    folder = tmp_path / "snap"
    snap = _record(folder)
    _link_or_skip(folder / ".gitattributes", tmp_path / "outside")
    _put(snap)
    assert (folder / ".gitattributes").is_symlink()
    assert not (tmp_path / "outside").exists()


def test_a_gitattributes_that_cannot_be_written_is_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """This function checks that recording goes on without .gitattributes, with one warning that says so."""

    def _write(path: Path, data: bytes) -> None:
        """This function fails for .gitattributes only."""
        if path.name == ".gitattributes":
            raise PermissionError(13, "Permission denied", str(path))
        path.write_bytes(data)

    monkeypatch.setattr(snapshot, "write_atomic", _write)
    snap = _record(tmp_path)
    with caplog.at_level(logging.WARNING, logger="wrapkit.snapshot"):
        _put(snap)
        _put(snap, key="k2")
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert ".gitattributes" in message
    assert "'/entries/** -text' and '/objects/** -text'" in message
    assert len(list(snap.entries())) == 2


def test_a_snapshot_without_gitattributes_keeps_its_digest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This function checks that .gitattributes counts for nothing in a snapshot, and that replay never adds it."""
    snap = _record(tmp_path)
    _put(snap)
    (tmp_path / ".gitattributes").unlink()  # as wrapkit 0.11.8 and older left it
    replay = Snapshot(tmp_path, "replay")
    digest = replay.digest()
    before = list(replay.entries())
    assert snapshot.main(["list", str(tmp_path)]) == 0
    listed = capsys.readouterr().out
    assert _all_files(tmp_path) == [
        "entries/pkg/k1.json",
        f"objects/{DIGEST[:2]}/{DIGEST}",
    ]
    _put(_record(tmp_path))  # the same answer again, with this version
    assert ".gitattributes" in _all_files(tmp_path)
    assert replay.digest() == digest
    assert list(replay.entries()) == before
    assert replay.verify() == []
    assert snapshot.main(["list", str(tmp_path)]) == 0
    assert capsys.readouterr().out == listed


@needs_git
@pytest.mark.parametrize(
    ("author", "reader", "rules"),
    [
        ("true", None, ""),
        (None, "true", ""),
        (None, None, "* text=auto\n*.csv text eol=crlf\n*.json text eol=crlf\n"),
        ("true", "true", "* text eol=crlf\n"),
    ],
)
def test_a_committed_snapshot_survives_git(
    tmp_path: Path, author: str | None, reader: str | None, rules: str
) -> None:
    """This function checks that a clone holds every file of the snapshot byte for byte, however git is set up."""
    original = _repository(tmp_path / "repo", author, rules)
    before = _contents(original)
    _commit_all(tmp_path / "repo")
    clone = _clone(tmp_path / "repo", reader)
    assert _contents(clone) == before
    assert Snapshot(clone).verify() == []
    assert Snapshot(clone).digest() == Snapshot(original).digest()
    assert not _git(clone, "status", "--porcelain")


@needs_git
def test_repair_from_the_original_folder(tmp_path: Path) -> None:
    """This function runs the documented commands where the folder that recorded the snapshot is still sound."""
    original = _repository(tmp_path / "repo", "true")
    (original / ".gitattributes").unlink()  # as wrapkit 0.11.8 and older left it
    before = _contents(original)
    _commit_all(tmp_path / "repo")
    assert Snapshot(original).verify() == []
    (original / ".gitattributes").write_bytes(RULES)
    _git(tmp_path / "repo", "add", "snapshot/.gitattributes")
    _git(tmp_path / "repo", "add", "--renormalize", "snapshot")
    _git(tmp_path / "repo", "commit", "-q", "-m", "Store the snapshot byte for byte")
    clone = _clone(tmp_path / "repo", "true")
    assert _contents(clone) | {".gitattributes": RULES} == {
        **before,
        ".gitattributes": RULES,
    }
    assert Snapshot(clone).verify() == []


@needs_git
@pytest.mark.parametrize(
    ("author", "lost"), [(None, set()), ("true", {"windows", "mixed"})]
)
def test_repair_from_the_repository(
    tmp_path: Path, author: str | None, lost: set[str]
) -> None:
    """This function runs the documented commands in a clone: an answer converted when it was committed stays lost."""
    original = _repository(tmp_path / "repo", author)
    (original / ".gitattributes").unlink()  # as wrapkit 0.11.8 and older left it
    _commit_all(tmp_path / "repo")
    clone = _clone(tmp_path / "repo", "true")
    assert "unix" in _damaged(clone)
    (clone / ".gitattributes").write_bytes(RULES)
    repo = clone.parent
    _git(repo, "add", "snapshot/.gitattributes")
    _git(repo, "commit", "-q", "-m", "Store the snapshot byte for byte")
    _git(repo, "rm", "-r", "-f", "-q", "snapshot")
    _git(repo, "checkout", "HEAD", "--", "snapshot")
    assert _damaged(clone) == lost
    assert bool(Snapshot(clone).verify()) == bool(lost)
    assert not _git(repo, "status", "--porcelain")
