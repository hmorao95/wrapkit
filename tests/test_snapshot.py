"""This module tests :mod:`wrapkit.snapshot`."""

from __future__ import annotations  # For postponed evaluation of annotations

import hashlib  # For the expected object digests
import json  # For reading and damaging entry files
import os  # For mkfifo and the OS name
import sys  # For skipping the FIFO test on Windows
from pathlib import Path  # For the snapshot folder and its files
from typing import TYPE_CHECKING, Any  # For type hints and a bad mode

import pytest  # For fixtures, parametrize, skips and raises

from wrapkit import snapshot  # For the module under test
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
