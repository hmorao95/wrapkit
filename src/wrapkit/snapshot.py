"""
This module keeps a permanent archive of raw API answers, so a data build can be replayed offline.

A paper's numbers come from a data build that calls the providers' APIs. Run
again a year later, the same code may get different numbers (the provider
revised a series), no numbers at all (the series or the whole API is gone),
or need an API key the replicator does not have. A snapshot fixes the inputs:

- In **record** mode the client answers every request from the network as
  usual and also stores the raw answer in the snapshot folder.
- In **replay** mode the client answers every request from the snapshot
  folder: no network, no API key. A request the folder does not hold fails
  with :class:`SnapshotMiss` (no request is sent), so a replication never
  mixes archived answers with fresh ones without saying so.

The snapshot folder, shipped with the code, makes a replication package that
runs without network access or API keys and keeps working after the provider
revises or deletes the data. Unlike :mod:`wrapkit.cache`, whose entries expire
after a freshness window, a snapshot entry never expires.

Two environment variables switch it on for any wrapper, with no code change
(see :meth:`Snapshot.from_env`):

- ``WRAPKIT_SNAPSHOT`` (:data:`ENV_MODE`): ``record``, ``replay``, or ``off``
  (the same as unset).
- ``WRAPKIT_SNAPSHOT_DIR`` (:data:`ENV_DIR`): the snapshot folder.

The folder is laid out so that it can be committed to git or zipped into a
replication package, and so that a new recording diffs cleanly against the
last one:

- ``objects/<first 2 hex digits>/<sha256>``: the raw bytes of each answer,
  named by their SHA-256 digest, so identical answers are stored once.
- ``entries/<namespace>/<key>.json``: one small JSON file per request (its
  status, URL, headers, the digest of its bytes and when it was retrieved),
  with sorted keys and Unix (LF) line endings on every operating system.
- ``.gitattributes``: rules that stop git from converting line endings in
  ``objects`` and ``entries``. A converted answer no longer matches its
  digest. The file is written before the first answer, unless the folder
  already has one.

Namespace and key are chosen by the caller (typically the wrapper's package
name and the request's cache key). Keys that differ only in letter case
collide on file systems that ignore case (Windows and macOS by default).

A snapshot keeps one answer per request, the latest. A client that records two
different answers to one request in one Python process warns on the
``wrapkit.snapshot`` logger, because a replay gives the kept one both times,
and it never replaces a good answer by an error answer (status 400 or above)
that the same process gets later. To record twice in one process, in a notebook
say, start the second time with an empty folder.

The snapshot stores what it is given: the URL and request description must
already have any API key or token removed. And some providers' terms of use
forbid redistributing their data: check them before shipping a snapshot
folder publicly.

Each entry is checked against the digest its own entry file records, which
catches damage but not a deliberate edit of both files. :meth:`Snapshot.digest`
is one SHA-256 over every entry (names, status, URL, headers, retrieval time
and the digest of the answer's bytes); an author publishes it with the paper,
and a replicator who sets ``WRAPKIT_SNAPSHOT_DIGEST`` (:data:`ENV_DIGEST`) to
it gets an error, before any answer is used, if the folder no longer matches.

A snapshot recorded with wrapkit 0.11.8 or earlier has no ``.gitattributes``.
If it was committed to git, answers may have been converted, and
:meth:`Snapshot.verify` reports them as damaged. To repair it, write these
lines to ``.gitattributes`` in the snapshot folder::

    /entries/** -text
    /objects/** -text

Where the folder that recorded the snapshot is still sound, commit its bytes
again::

    git add snapshot/.gitattributes
    git add --renormalize snapshot
    git commit -m "Store the snapshot byte for byte"

Where only the repository is left, commit that file alone and check the folder
out again, which discards uncommitted changes in it::

    git add snapshot/.gitattributes
    git commit -m "Store the snapshot byte for byte"
    git rm -r -f -q snapshot
    git checkout HEAD -- snapshot

An answer that is still damaged was converted when it was committed, so the
repository never held its bytes. If every line of it ended in CRLF, replacing
each LF in the object file by CRLF restores them. Otherwise it has to be
recorded again.

``python -m wrapkit.snapshot list DIR`` lists a snapshot's entries and
``python -m wrapkit.snapshot verify DIR`` checks it and prints its digest
(see :func:`main`).
"""

from __future__ import annotations  # For postponed evaluation of annotations

import argparse  # For the list and verify command line
import dataclasses  # For the frozen StoredAnswer record
import hashlib  # For the SHA-256 digest that names an object
import json  # For the entry files
import logging  # For the warning when .gitattributes cannot be written
import os  # For the environment variables
import re  # For the patterns of digests and retrieval times
import stat  # For telling a regular file from a link, FIFO or directory
import sys  # For printing CLI errors to stderr
import threading  # For the lock around the comparison of two answers
from datetime import datetime  # For checking that a retrieval time is a real date
from pathlib import Path  # For the snapshot folder and its files
from typing import TYPE_CHECKING, Any, Literal, TextIO  # For type hints and Mode

from wrapkit._files import (
    retry_while_in_use,  # For a file another thread or program is replacing
    write_atomic,  # For writing a file in full or not at all
)
from wrapkit.cache import _checked_key  # For the safe-file-name rule of names

if TYPE_CHECKING:
    from collections.abc import (  # For parameter and return type hints
        Iterator,
        Mapping,
        Sequence,
    )

__all__ = [
    "ENV_DIGEST",
    "ENV_DIR",
    "ENV_MODE",
    "SCHEMA",
    "Mode",
    "Snapshot",
    "SnapshotMiss",
    "StoredAnswer",
    "main",
]

#: Version of the entry-file format, stored in every entry as ``"schema"``.
SCHEMA: int = 1

#: What a snapshot does: store every answer, or answer every request.
Mode = Literal["record", "replay"]

#: Environment variable naming the snapshot folder.
ENV_DIR: str = "WRAPKIT_SNAPSHOT_DIR"

#: Environment variable choosing the mode: ``record``, ``replay`` or ``off``.
ENV_MODE: str = "WRAPKIT_SNAPSHOT"

#: Environment variable holding the :meth:`Snapshot.digest` a replayed
#: snapshot must have, such as the one published with a paper.
ENV_DIGEST: str = "WRAPKIT_SNAPSHOT_DIGEST"

_LOGGER = logging.getLogger("wrapkit.snapshot")

# What a recording writes to .gitattributes in the snapshot folder. Git reads
# the file closest to an answer first, and "-text" overrides any "eol" rule, so
# it holds against core.autocrlf and the "text" and "eol" rules of the
# repository around it. The rules name what wrapkit writes, not "*": the
# snapshot folder may hold other files, a whole project even. The first keeps
# this file itself unchanged.
_GIT_ATTRIBUTES = (
    b"# These answers are checked against their SHA-256: git must not convert"
    b" their line endings.\n"
    b"/.gitattributes -text\n"
    b"/entries/** -text\n"
    b"/objects/** -text\n"
)

# The answers this process stored, as (status, SHA-256 of the bytes) under
# (snapshot folder, namespace, key). Shared by every Snapshot, because each
# client opens its own when the environment variables ask for one.
_RECORDED: dict[tuple[Path, str, str], tuple[int, str]] = {}

# Held by a client from the look at the answer stored before until its own is
# stored, so that another thread cannot store one in between.
_RECORDING = threading.Lock()

# A SHA-256 digest as it names an object file.
_DIGEST = re.compile(r"[0-9a-f]{64}")

# A retrieval time: ISO 8601, UTC, whole seconds.
_RETRIEVED_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


class SnapshotMiss(LookupError):  # ruff: ignore[exception-class-without-error-suffix] - names a replay miss, the public name the client relies on
    """This class is the error raised when replay finds no archived answer for a request."""


class _UnreadableEntryError(Exception):
    """This class marks an entry file that is absent, not a regular file or cannot be decoded."""


@dataclasses.dataclass(frozen=True)
class StoredAnswer:
    """
    This class is one archived answer, as :meth:`Snapshot.get` returns it.

    Attributes:
        status (int): The HTTP status code.
        headers (dict[str, str]): The answer headers the caller stored, sorted
            by name.
        url (str): The URL that was requested, as the caller gave it.
        content (bytes): The raw answer body.
        retrieved_at (str): When the answer was retrieved, ISO 8601 in UTC
            (``"2026-12-19T10:15:30Z"``).
        content_sha256 (str): The SHA-256 digest of ``content``, in hex.
        request (dict[str, Any]): The description of the request stored with
            the answer; empty when there is none.
    """

    status: int
    headers: dict[str, str]
    url: str
    content: bytes
    retrieved_at: str
    content_sha256: str
    request: dict[str, Any] = dataclasses.field(default_factory=dict)


def _checked_name(value: str, what: str) -> str:
    """
    This function returns a namespace or key once it is known to be a safe file name.

    Args:
        value (str): The namespace or key.
        what (str): ``"namespace"`` or ``"key"``, for the error message.

    Returns:
        str: The same value.

    Raises:
        ValueError: If the value is empty, longer than 200 characters, starts
            with a dot or holds anything but ASCII letters, digits, ``.``,
            ``_`` and ``-``; or if it is a Windows device name such as ``CON``.
    """
    try:
        return _checked_key(value)
    except ValueError as exc:
        msg = str(exc).replace("A cache key", f"A snapshot {what}", 1)
        raise ValueError(msg) from None


def _checked_mode(value: str) -> Mode:
    """
    This function returns a mode once it is known to be ``"record"`` or ``"replay"``.

    Args:
        value (str): The mode.

    Returns:
        Mode: The same mode.

    Raises:
        ValueError: For any other value.
    """
    if value == "record":
        return "record"
    if value == "replay":
        return "replay"
    msg = f"A snapshot mode must be 'record' or 'replay'; got {value!r}."
    raise ValueError(msg)


def _checked_retrieved_at(value: str) -> str:
    """
    This function returns a retrieval time once it is known to be ISO 8601 in UTC.

    Args:
        value (str): The time, such as ``"2026-12-19T10:15:30Z"``.

    Returns:
        str: The same time.

    Raises:
        ValueError: If it is not ``YYYY-MM-DDTHH:MM:SSZ`` or not a real time.
    """
    try:
        valid = bool(_RETRIEVED_AT.fullmatch(value)) and bool(
            datetime.fromisoformat(value)
        )
    except ValueError:
        valid = False
    if not valid:
        msg = (
            "retrieved_at must be an ISO 8601 UTC time such as"
            f" '2026-12-19T10:15:30Z'; got {value!r}."
        )
        raise ValueError(msg)
    return value


def _read_regular(path: Path) -> bytes | None:
    """
    This function reads a file, unless it is missing or not a regular file.

    A symlink, FIFO or directory at ``path`` is never followed or opened.
    Windows refuses to open a file at the moment it is replaced; the read is
    then tried again for up to a second, so that an answer another program is
    storing does not count as missing.

    Args:
        path (Path): The file.

    Returns:
        bytes | None: Its content, or ``None`` if it is missing, not a
        regular file or cannot be read.
    """
    try:
        # Every attempt looks at the file again before it opens it.
        return retry_while_in_use(
            lambda: path.read_bytes() if stat.S_ISREG(path.lstat().st_mode) else None
        )
    except OSError:
        return None


def _field[T](data: dict[str, object], name: str, kind: type[T]) -> T:
    """
    This function returns a field of a decoded entry once it is known to have the right type.

    Args:
        data (dict[str, object]): The decoded entry.
        name (str): The field.
        kind (type[T]): Its type.

    Returns:
        T: The field's value.

    Raises:
        _UnreadableEntryError: If the field is missing or of another type
            (a JSON ``true`` or ``false`` is never accepted).
    """
    value = data.get(name)
    if isinstance(value, bool) or not isinstance(value, kind):
        msg = f"field {name!r} is missing or not a {kind.__name__}"
        raise _UnreadableEntryError(msg)
    return value


def _headers(data: dict[str, object]) -> dict[str, str]:
    """
    This function returns the headers of a decoded entry once they are known to be text.

    Args:
        data (dict[str, object]): The decoded entry.

    Returns:
        dict[str, str]: The headers, sorted by name.

    Raises:
        _UnreadableEntryError: If they are missing or not a mapping of text
            to text.
    """
    headers = _field(data, "headers", dict)
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()):
        msg = "field 'headers' is not a mapping of text to text"
        raise _UnreadableEntryError(msg)
    return {str(k): str(v) for k, v in sorted(headers.items())}


class Snapshot:
    """
    This class is a snapshot folder: a permanent archive of raw API answers.

    Answers are stored under a namespace and a key, both safe file names
    chosen by the caller. In record mode :meth:`put` stores answers; in
    replay mode the snapshot is read only, and :meth:`require` raises
    :class:`SnapshotMiss` for a request it does not hold. Either mode reads
    with :meth:`get`.

    Attributes:
        directory (Path): The snapshot folder.
        mode (Mode): ``"record"`` or ``"replay"``.
    """

    def __init__(
        self, directory: str | Path, mode: Mode = "replay", *, digest: str | None = None
    ) -> None:
        """
        This method opens a snapshot folder, creating it in record mode.

        Args:
            directory (str | Path): The snapshot folder.
            mode (Mode): ``"record"`` to store answers (the folder is created
                if needed) or ``"replay"`` to answer from it (it must exist).
            digest (str | None): In replay mode, the :meth:`digest` the
                folder must have, such as the one published with a paper.
                Every entry and object is read to check it.

        Raises:
            ValueError: If ``mode`` is neither ``"record"`` nor ``"replay"``;
                if ``digest`` is given in record mode or is not a SHA-256
                digest; or if the folder's digest differs from it, or an
                entry is damaged (see :meth:`get`).
            FileNotFoundError: In replay mode, if the folder does not exist.
        """  # ruff: ignore[extraneous-docstring-exception] - _checked_mode and _check_digest raise ValueError
        self.mode: Mode = _checked_mode(mode)
        self.directory = Path(directory)
        self._git_rules_done = False
        if self.mode == "record":
            self.directory.mkdir(parents=True, exist_ok=True)
        elif not self.directory.is_dir():
            msg = (
                f"The snapshot folder {str(self.directory)!r} does not exist, so"
                " there is nothing to replay. Point the snapshot (or the"
                f" {ENV_DIR} environment variable) at the folder of a recorded"
                " snapshot."
            )
            raise FileNotFoundError(msg)
        if digest is not None:
            self._check_digest(digest)

    def _check_digest(self, expected: str) -> None:
        """
        This method checks the folder against the digest it must have.

        Args:
            expected (str): The digest, 64 hex digits in either letter case.

        Raises:
            ValueError: In record mode (a snapshot being recorded has no
                fixed digest yet); if ``expected`` is not a SHA-256 digest;
                or if the folder's digest differs from it.
        """
        if self.recording:
            msg = "A snapshot digest checks a snapshot being replayed; it cannot be given in record mode."
            raise ValueError(msg)
        wanted = expected.strip().lower()
        if not _DIGEST.fullmatch(wanted):
            msg = f"The snapshot digest must be 64 hex digits; got {expected!r}."
            raise ValueError(msg)
        digests = _digests(self)
        if wanted not in digests:
            msg = (
                f"The snapshot at {str(self.directory)!r} has digest {digests[0]},"
                f" not the expected {wanted}: its answers differ from the ones"
                " the digest was published for. Get the snapshot folder again"
                " from the replication package."
            )
            raise ValueError(msg)

    def __repr__(self) -> str:
        """
        This method shows the folder and the mode.

        Returns:
            str: Such as ``Snapshot('data/snapshot', mode='replay')``.
        """
        return f"Snapshot({str(self.directory)!r}, mode={self.mode!r})"

    @property
    def replaying(self) -> bool:
        """
        This method tells whether the snapshot answers requests (replay mode).

        Returns:
            bool: ``True`` in replay mode.
        """
        return self.mode == "replay"

    @property
    def recording(self) -> bool:
        """
        This method tells whether the snapshot stores answers (record mode).

        Returns:
            bool: ``True`` in record mode.
        """
        return self.mode == "record"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Snapshot | None:
        """
        This method opens the snapshot the environment variables ask for, if any.

        ``WRAPKIT_SNAPSHOT`` (:data:`ENV_MODE`) is ``record``, ``replay`` or
        ``off``, in any letter case; ``WRAPKIT_SNAPSHOT_DIR``
        (:data:`ENV_DIR`) names the folder. In replay mode, a non-empty
        ``WRAPKIT_SNAPSHOT_DIGEST`` (:data:`ENV_DIGEST`) is the digest the
        folder must have (see :meth:`digest`).

        Args:
            environ (Mapping[str, str] | None): The environment; ``os.environ``
                when ``None``.

        Returns:
            Snapshot | None: The snapshot, or ``None`` when ``WRAPKIT_SNAPSHOT``
            is unset, empty or ``off``.

        Raises:
            ValueError: If ``WRAPKIT_SNAPSHOT`` holds anything else, or names a
                mode while ``WRAPKIT_SNAPSHOT_DIR`` is unset or empty; or if
                the replayed folder does not have ``WRAPKIT_SNAPSHOT_DIGEST``.
            FileNotFoundError: In replay mode, if the folder does not exist.
        """  # ruff: ignore[extraneous-docstring-exception] - the constructor raises FileNotFoundError
        env = os.environ if environ is None else environ
        value = env.get(ENV_MODE, "").strip().lower()
        if value in {"", "off"}:
            return None
        if value not in {"record", "replay"}:
            msg = (
                f"{ENV_MODE} must be 'record', 'replay' or 'off' (or unset);"
                f" got {env[ENV_MODE]!r}."
            )
            raise ValueError(msg)
        directory = env.get(ENV_DIR, "").strip()
        if not directory:
            msg = f"{ENV_MODE} is {value!r}, but {ENV_DIR} does not name the snapshot folder."
            raise ValueError(msg)
        mode = _checked_mode(value)
        digest = env.get(ENV_DIGEST, "").strip() if mode == "replay" else ""
        return cls(directory, mode, digest=digest or None)

    def get(self, namespace: str, key: str) -> StoredAnswer | None:
        """
        This method looks up an archived answer.

        Args:
            namespace (str): The namespace, a safe file name.
            key (str): The key, a safe file name.

        Returns:
            StoredAnswer | None: The answer, or ``None`` if there is none. An
            entry file that is not a regular file (a symlink, FIFO or
            directory, never followed or opened) or cannot be decoded counts
            as none.

        Raises:
            ValueError: If ``namespace`` or ``key`` is not a safe file name
                (ASCII letters, digits, ``.``, ``_`` and ``-``, not starting
                with a dot, at most 200 characters); or if the entry exists but
                its object is missing or does not match its digest, or the
                entry was written in another format version. A damaged
                snapshot is never silently treated as a miss, which would let
                a fresh download replace the archived answer.
        """  # ruff: ignore[extraneous-docstring-exception] - _checked_name and _load raise ValueError
        path = self._entry_path(namespace, key)
        try:
            return self._load(namespace, key, path)
        except _UnreadableEntryError:
            return None

    def require(self, namespace: str, key: str, label: str) -> StoredAnswer:
        """
        This method returns an archived answer, or fails if there is none.

        Args:
            namespace (str): The namespace, a safe file name.
            key (str): The key, a safe file name.
            label (str): A secret-free description of the request, such as
                its URL with the API key removed, for the error message.

        Returns:
            StoredAnswer: The answer.

        Raises:
            SnapshotMiss: If the snapshot holds no answer for the request.
        """
        answer = self.get(namespace, key)
        if answer is None:
            msg = (
                f"The snapshot at {str(self.directory)!r} holds no answer for"
                f" {label} (namespace {namespace!r}, key {key!r}), so no request"
                " was sent. Record the snapshot again"
                f" ({ENV_MODE}=record) or check that the code asks for the same"
                " data as when it was recorded."
            )
            raise SnapshotMiss(msg)
        return answer

    def put(
        self,
        namespace: str,
        key: str,
        *,
        status: int,
        headers: Mapping[str, str],
        url: str,
        content: bytes,
        retrieved_at: str,
        request: Mapping[str, Any] | None = None,
    ) -> StoredAnswer:
        """
        This method archives an answer (record mode only).

        The bytes go to an object named by their SHA-256 digest, written once
        (an existing object with the same bytes is left alone); the entry file
        that points at it replaces any earlier entry for the same namespace
        and key, so the latest answer wins and the old object stays. Both are
        written through an exclusive temp file, so an interrupted put leaves
        the earlier entry, or none, never half of one.

        The first put also writes a ``.gitattributes`` that stops git from
        converting line endings in what is stored here. One that is already
        there is left alone. If it switches no conversion off, or if the file
        cannot be written, a warning on the ``wrapkit.snapshot`` logger says
        so and the answer is stored all the same.

        Args:
            namespace (str): The namespace, a safe file name (see :meth:`get`).
            key (str): The key, a safe file name.
            status (int): The HTTP status code.
            headers (Mapping[str, str]): The answer headers worth keeping.
            url (str): The URL requested, with any API key or token removed.
            content (bytes): The raw answer body.
            retrieved_at (str): When the answer was retrieved, ISO 8601 in
                UTC, such as ``"2026-12-19T10:15:30Z"``.
            request (Mapping[str, Any] | None): A JSON-serialisable,
                secret-free description of the request (method, parameters,
                body, ``Accept`` headers), stored with the entry.

        Returns:
            StoredAnswer: The answer as :meth:`get` will return it.

        Raises:
            RuntimeError: In replay mode, which never writes.
            ValueError: If ``namespace`` or ``key`` is not a safe file name,
                ``namespace`` ends with a dot (Windows leaves it out of a
                folder's name, so ``"pkg."`` would share the folder of
                ``"pkg"``) or ``retrieved_at`` is not an ISO 8601 UTC time;
                or if a folder inside the snapshot that the answer goes in is
                a symlink, a Windows junction or not a folder (a write there
                could land outside the snapshot).
            TypeError: If ``request`` is not JSON-serialisable (nothing is
                written then).
            OSError: If a file cannot be written, or stays in use for a second
                on Windows. An object in use that already holds the answer's
                bytes is not an error.
        """  # ruff: ignore[extraneous-docstring-exception] - the helpers and json.dumps raise them
        if self.replaying:
            msg = (
                f"The snapshot at {str(self.directory)!r} is open in replay"
                " mode, which never writes; open it in record mode to store"
                " answers."
            )
            raise RuntimeError(msg)
        entry_path = self._entry_path(namespace, key)
        if namespace.endswith("."):
            msg = f"A snapshot namespace cannot end with a dot; got {namespace!r}."
            raise ValueError(msg)
        answer = StoredAnswer(
            status=status,
            headers={str(k): str(v) for k, v in sorted(headers.items())},
            url=url,
            content=bytes(content),
            retrieved_at=_checked_retrieved_at(retrieved_at),
            content_sha256=hashlib.sha256(content).hexdigest(),
            # As it reads back: JSON has lists where Python may have tuples. A
            # request JSON cannot encode raises here, before any file exists.
            request=json.loads(json.dumps(dict(request or {}))),
        )
        record = {
            "schema": SCHEMA,
            "status": answer.status,
            "url": answer.url,
            "headers": answer.headers,
            "content_sha256": answer.content_sha256,
            "size": len(answer.content),
            "retrieved_at": answer.retrieved_at,
            "request": answer.request,
        }
        text = json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False)
        data = (text + "\n").encode("utf-8")
        self._write_git_rules()
        obj = self._object_path(answer.content_sha256)
        if _read_regular(obj) != answer.content:
            _make_folders(self.directory, obj.parent)
            try:
                write_atomic(obj, answer.content)
            except OSError:
                # Another thread or program with the same answer (an empty
                # list, say) may have stored the object in the meantime.
                if _read_regular(obj) != answer.content:
                    raise
        _make_folders(self.directory, entry_path.parent)
        write_atomic(entry_path, data)
        name = (self.directory.resolve(), namespace, key)
        _RECORDED[name] = (answer.status, answer.content_sha256)
        return answer

    def recorded_in_this_run(self, namespace: str, key: str) -> tuple[int, str] | None:
        """
        This method tells which answer this process has already stored for a request.

        Args:
            namespace (str): The namespace.
            key (str): The key.

        Returns:
            tuple[int, str] | None: The status and the SHA-256 digest of the
            bytes that the last :meth:`put` of this process stored under the
            two names in this folder, through any ``Snapshot``; ``None`` if it
            stored none or the entry has been deleted since.
        """
        stored = _RECORDED.get((self.directory.resolve(), namespace, key))
        if stored is None or not self._entry_path(namespace, key).is_file():
            return None
        return stored

    def entries(self) -> Iterator[tuple[str, str, StoredAnswer]]:
        """
        This method yields every archived answer, sorted by namespace and then key.

        Entry files that :meth:`get` would ignore (not regular files, or not
        decodable) are skipped; :meth:`verify` reports them.

        Yields:
            tuple[str, str, StoredAnswer]: ``(namespace, key, answer)``.

        Raises:
            ValueError: If an entry's object is missing or does not match its
                digest (see :meth:`get`).
        """  # ruff: ignore[extraneous-docstring-exception] - get raises ValueError
        for namespace, key, _ in self._entry_files():
            answer = self.get(namespace, key)
            if answer is not None:
                yield namespace, key, answer

    def digest(self) -> str:
        """
        This method returns one SHA-256 digest over every entry, for an author to publish.

        Each entry gives one line, in :meth:`entries` order: the JSON array
        of its namespace, key, status, URL, headers (sorted by name),
        retrieval time and the SHA-256 of its answer's bytes, ASCII-only
        with no spaces, ending in a line feed. The digest covers every byte
        the snapshot replays, and is the same on every operating system and
        after a git checkout that changes the entry files' line endings.
        Entry files :meth:`get` would ignore are left out, so they change
        the digest too.

        On Windows, wrapkit up to 0.11.9 sorted the namespaces without regard
        to letter case. Where that is another order (``Zeta`` after
        ``alpha``), it gave another digest. Every check against a published
        digest accepts that one too.

        Returns:
            str: 64 lower-case hex digits.

        Raises:
            ValueError: If an entry's object is missing or does not match its
                digest (see :meth:`get`).
        """  # ruff: ignore[extraneous-docstring-exception] - entries raises ValueError
        return _digests(self)[0]

    def verify(self) -> list[str]:
        """
        This method checks the whole snapshot and describes what is wrong with it.

        It reports entry files that cannot be read (not regular files, not
        decodable, another format version), entries whose object is missing
        or does not match its digest, and object files whose SHA-256 differs
        from their name.

        Returns:
            list[str]: One human-readable line per problem, in a stable order;
            empty when the snapshot is sound.
        """
        problems: list[str] = []
        for namespace, key, path in self._entry_files():
            try:
                self._load(namespace, key, path)
            except _UnreadableEntryError as exc:
                problems.append(f"Unreadable entry {namespace}/{key} ({path}): {exc}.")
            except ValueError as exc:
                problems.append(str(exc))
        problems.extend(self._object_problems())
        return problems

    def _write_git_rules(self) -> None:
        """
        This method writes ``.gitattributes``, once per snapshot object and only where there is none.

        A symlink at that name counts as one, so nothing is written through
        it. A failure is a warning, and so is a file that does not mention
        ``-text`` or ``binary``, git's two ways to switch the conversion off:
        only a snapshot committed to git needs the rules.
        """
        if self._git_rules_done:
            return
        self._git_rules_done = True
        path = self.directory / ".gitattributes"
        problem = "does not switch off git's conversion of line endings"
        try:
            if not path.exists(follow_symlinks=False):
                write_atomic(path, _GIT_ATTRIBUTES)
        except OSError as exc:
            problem = f"could not be written ({exc})"
        rules = _read_regular(path) or b""
        if b"-text" in rules or b"binary" in rules:
            return
        _LOGGER.warning(
            "%s %s. The answers are recorded, but git may damage them: before"
            " committing the snapshot, put the lines '/entries/** -text' and"
            " '/objects/** -text' in that file.",
            path,
            problem,
        )

    def _entry_path(self, namespace: str, key: str) -> Path:
        """
        This method returns the entry file of a namespace and key.

        Args:
            namespace (str): The namespace.
            key (str): The key.

        Returns:
            Path: ``<directory>/entries/<namespace>/<key>.json``.

        Raises:
            ValueError: If either is not a safe file name.
        """  # ruff: ignore[extraneous-docstring-exception] - _checked_name raises ValueError
        folder = _checked_name(namespace, "namespace")
        name = _checked_name(key, "key")
        return self.directory / "entries" / folder / f"{name}.json"

    def _object_path(self, digest: str) -> Path:
        """
        This method returns the object file of a SHA-256 digest.

        Args:
            digest (str): The digest, 64 lower-case hex digits.

        Returns:
            Path: ``<directory>/objects/<first 2 digits>/<digest>``.
        """
        return self.directory / "objects" / digest[:2] / digest

    def _entry_files(self) -> Iterator[tuple[str, str, Path]]:
        """
        This method yields every entry file, sorted by namespace and then key.

        Namespace folders that are not real directories (a symlink, say) and
        files whose names are not ``<safe name>.json`` (such as a leftover
        temp file) are passed over.

        Yields:
            tuple[str, str, Path]: ``(namespace, key, entry file)``.
        """
        for folder in _subdirectories(self.directory / "entries"):
            keys = sorted(
                p.name.removesuffix(".json")
                for p in folder.iterdir()
                if p.name.endswith(".json") and _is_safe(p.name.removesuffix(".json"))
            )
            for key in keys:
                yield folder.name, key, folder / f"{key}.json"

    def _load(self, namespace: str, key: str, path: Path) -> StoredAnswer:
        """
        This method reads an entry file and its object.

        Args:
            namespace (str): The entry's namespace, for messages.
            key (str): The entry's key, for messages.
            path (Path): The entry file.

        Returns:
            StoredAnswer: The answer.

        Raises:
            _UnreadableEntryError: If the entry file is absent, not a regular
                file or cannot be decoded.
            ValueError: If the entry has another format version, or its object
                is missing or does not match the entry.
        """
        raw = _read_regular(path)
        if raw is None:
            msg = "missing, not a regular file or unreadable"
            raise _UnreadableEntryError(msg)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            msg = f"not UTF-8 JSON ({exc})"
            raise _UnreadableEntryError(msg) from None
        if not isinstance(data, dict):
            msg = "not a JSON object"
            raise _UnreadableEntryError(msg)
        name = f"{namespace}/{key}"
        schema = _field(data, "schema", int)
        if schema != SCHEMA:
            msg = (
                f"Snapshot entry {name} ({path}) has format version {schema};"
                f" this wrapkit reads version {SCHEMA} only."
            )
            raise ValueError(msg)
        digest = _field(data, "content_sha256", str)
        if not _DIGEST.fullmatch(digest):
            msg = "field 'content_sha256' is not a SHA-256 digest"
            raise _UnreadableEntryError(msg)
        size = _field(data, "size", int)
        request = data.get("request")
        answer = StoredAnswer(
            status=_field(data, "status", int),
            headers=_headers(data),
            url=_field(data, "url", str),
            content=b"",
            retrieved_at=_field(data, "retrieved_at", str),
            content_sha256=digest,
            request=request if isinstance(request, dict) else {},
        )
        content = _read_regular(self._object_path(digest))
        if content is None:
            msg = (
                f"Snapshot entry {name} ({path}) points at object {digest},"
                f" which is missing from {str(self.directory)!r} (or is not a"
                " regular file)."
            )
            raise ValueError(msg)
        actual = hashlib.sha256(content).hexdigest()
        if actual != digest or len(content) != size:
            msg = (
                f"Snapshot entry {name} ({path}) points at object {digest}, but"
                f" that file holds {len(content)} bytes with SHA-256 {actual}"
                f" (expected {size} bytes): the snapshot is damaged."
            )
            raise ValueError(msg)
        return dataclasses.replace(answer, content=content)

    def _object_problems(self) -> list[str]:
        """
        This method checks every object file against its name.

        Files whose names are not SHA-256 digests (a leftover temp file, say)
        are passed over.

        Returns:
            list[str]: One line per object file that is not a regular file,
            sits in the wrong folder or whose SHA-256 differs from its name.
        """
        problems: list[str] = []
        for folder in _subdirectories(self.directory / "objects"):
            for path in sorted(folder.iterdir()):
                if not _DIGEST.fullmatch(path.name):
                    continue
                content = _read_regular(path)
                if content is None:
                    problems.append(f"Object {path} is not a regular file.")
                elif (actual := hashlib.sha256(content).hexdigest()) != path.name:
                    problems.append(
                        f"Object {path} has SHA-256 {actual}, which differs from its name."
                    )
                elif folder.name != path.name[:2]:
                    problems.append(
                        f"Object {path} is not in folder {path.name[:2]}, where it belongs."
                    )
        return problems


def _digests(snapshot: Snapshot) -> tuple[str, str]:
    """
    This function returns a snapshot's digest and the one wrapkit up to 0.11.9 gave on Windows.

    Args:
        snapshot (Snapshot): The snapshot.

    Returns:
        tuple[str, str]: The two digests (see :meth:`Snapshot.digest`), equal
        unless letter case changes the order of the namespaces.

    Raises:
        ValueError: If an entry's object is missing or does not match its
            digest (see :meth:`Snapshot.get`).
    """  # ruff: ignore[extraneous-docstring-exception] - entries raises ValueError
    lines: list[tuple[str, bytes]] = []
    for namespace, key, answer in snapshot.entries():
        fields = [
            namespace,
            key,
            answer.status,
            answer.url,
            sorted(answer.headers.items()),
            answer.retrieved_at,
            answer.content_sha256,
        ]
        line = json.dumps(fields, ensure_ascii=True, separators=(",", ":"))
        lines.append((namespace, line.encode("ascii") + b"\n"))
    on_windows = sorted(lines, key=lambda item: item[0].lower())
    current, older = (
        hashlib.sha256(b"".join(line for _, line in order)).hexdigest()
        for order in (lines, on_windows)
    )
    return current, older


def _make_folders(top: Path, folder: Path) -> None:
    """
    This function creates the folders from ``top`` down to ``folder``, refusing any that is a link.

    Args:
        top (Path): The snapshot folder, trusted as it is.
        folder (Path): A folder inside it.

    Raises:
        ValueError: If a folder between them exists as a symlink, as a
            Windows junction or as something other than a folder.
    """
    current = top
    for part in folder.relative_to(top).parts:
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            current.mkdir(exist_ok=True)
            continue
        if not stat.S_ISDIR(mode) or current.is_junction():
            msg = (
                f"The snapshot at {str(top)!r} holds {str(current)!r}, which is a"
                " junction, a symlink or not a folder; nothing is written through"
                " it."
            )
            raise ValueError(msg)


# C0 and C1 control characters and DEL, shown escaped by the list command so
# that a URL cannot move the cursor, recolour the terminal or break the line.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _printable(text: str) -> str:
    """
    This function escapes control characters, for printing a stored value.

    Args:
        text (str): The value.

    Returns:
        str: The value with each control character as a backslash, ``x`` and
        two hex digits.
    """
    return _CONTROL.sub(lambda m: f"\\x{ord(m.group()):02x}", text)


def _is_safe(name: str) -> bool:
    """
    This function tells whether a name is a safe namespace or key.

    Args:
        name (str): The name.

    Returns:
        bool: ``True`` if :func:`wrapkit.cache._checked_key` accepts it.
    """
    try:
        _checked_key(name)
    except ValueError:
        return False
    return True


def _subdirectories(directory: Path) -> list[Path]:
    """
    This function lists the real subdirectories of a directory, sorted by name.

    The order is that of the characters, capitals before small letters. Paths
    themselves are ordered differently on Windows, which ignores letter case.

    Args:
        directory (Path): The directory; it may be missing.

    Returns:
        list[Path]: Its subdirectories with safe names, symlinks to
        directories excluded; empty if it is missing.
    """
    try:
        children = list(directory.iterdir())
    except OSError:
        return []
    return sorted(
        (p for p in children if _is_safe(p.name) and stat.S_ISDIR(p.lstat().st_mode)),
        key=lambda p: p.name,
    )


def _print(text: str, stream: TextIO | None = None) -> None:
    """
    This function prints a line, escaping what the stream cannot show.

    On Windows a redirected output takes the characters of one code page only,
    and printing any other raises an error.

    Args:
        text (str): The line.
        stream (TextIO | None): Where to print it; ``sys.stdout`` when
            ``None``.
    """
    out = sys.stdout if stream is None else stream
    encoding = getattr(out, "encoding", None) or "utf-8"
    print(text.encode(encoding, "backslashreplace").decode(encoding), file=out)


def _print_no_entries(snapshot: Snapshot) -> None:
    """
    This function prints that a folder is not a snapshot, or an empty one.

    Args:
        snapshot (Snapshot): The folder.
    """
    _print(
        f"error: {str(snapshot.directory)!r} holds no snapshot entry that can be"
        " read. Give the folder that holds 'entries' and 'objects'; if this is"
        " it, nothing was recorded in it.",
        sys.stderr,
    )


def _list(snapshot: Snapshot) -> int:
    """
    This function prints one tab-separated line per entry of a snapshot.

    Args:
        snapshot (Snapshot): The snapshot.

    Returns:
        int: ``0``, or ``1`` if an entry is damaged or there is none.
    """
    count = 0
    try:
        for namespace, key, answer in snapshot.entries():
            count += 1
            fields = (
                namespace,
                key,
                str(answer.status),
                str(len(answer.content)),
                _printable(answer.retrieved_at),
                _printable(answer.url),
            )
            _print("\t".join(fields))
    except ValueError as exc:
        _print(f"error: {exc}", sys.stderr)
        return 1
    if not count:
        _print_no_entries(snapshot)
        return 1
    return 0


def _verify(snapshot: Snapshot, expected: str | None = None) -> int:
    """
    This function prints a snapshot's problems, or ``OK``, its entry count and its digest.

    Args:
        snapshot (Snapshot): The snapshot.
        expected (str | None): The digest it must have, if any.

    Returns:
        int: ``1`` if there are problems, no entry or another digest, else
        ``0``.
    """
    problems = snapshot.verify()
    for problem in problems:
        _print(problem)
    if problems:
        return 1
    count = sum(1 for _ in snapshot.entries())
    if not count:
        _print_no_entries(snapshot)
        return 1
    digests = _digests(snapshot)
    wanted = digests[0] if expected is None else expected.strip()
    if wanted.lower() not in digests:
        _print(f"Digest {digests[0]} differs from the expected {wanted}.")
        return 1
    _print(f"OK: {count} entries")
    _print(f"Digest: {wanted.lower()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """
    This function runs the command line: ``list`` or ``verify`` a snapshot folder.

    ``python -m wrapkit.snapshot list DIR`` prints one tab-separated line per
    entry: namespace, key, status, size in bytes, retrieval time and URL.
    ``python -m wrapkit.snapshot verify DIR`` prints each problem
    :meth:`Snapshot.verify` finds, or ``OK: N entries`` and then
    ``Digest: <hex>`` (:meth:`Snapshot.digest`), the value to publish.
    ``verify DIR --digest HEX`` also fails when the digest differs from
    ``HEX``. Both fail for a folder without entries, such as the folder above
    a snapshot.

    Args:
        argv (Sequence[str] | None): The arguments after the program name;
            ``sys.argv[1:]`` when ``None``.

    Returns:
        int: The exit code: ``0`` on success, ``1`` if the folder is missing,
        holds no entry or is damaged.
    """
    parser = argparse.ArgumentParser(
        prog="python -m wrapkit.snapshot",
        description="List or verify a wrapkit snapshot folder.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("list", "print one line per archived answer"),
        ("verify", "check every entry and object; exit 1 on a problem"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("directory", help="the snapshot folder")
        if name == "verify":
            command.add_argument(
                "--digest",
                help="the digest the snapshot must have; exit 1 if it differs",
            )
    args = parser.parse_args(argv)
    try:
        snapshot = Snapshot(args.directory, "replay")
    except FileNotFoundError as exc:
        _print(f"error: {exc}", sys.stderr)
        return 1
    if args.command == "list":
        return _list(snapshot)
    return _verify(snapshot, args.digest)


if __name__ == "__main__":
    raise SystemExit(main())
