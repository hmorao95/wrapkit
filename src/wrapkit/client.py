"""
This module provides the base classes for a wrapper's client: the plumbing every client repeats.

A wrapper's client subclasses :class:`BaseClient` (``requests``) or
:class:`AsyncBaseClient` (``httpx``), declares what is specific to its API as
class attributes (distribution name, project URL, :class:`~wrapkit.http.RateLimit`,
:class:`~wrapkit.http.RetryPolicy`, logger, error class, key environment
variables, key parameter names or key header) and sends every request
through ``_send``, which takes care of:

* the base URL, the timeout (with an optional separate connect timeout) and a
  browser-like User-Agent naming the distribution and its installed version
  (also set on a session the client creates, with ``session_user_agent``);
* the throttle (shared by every client of the host, or chosen per request)
  and the retries;
* the API key: read from ``api_key`` or the environment, sent in a header
  if the class names one, registered with a
  :class:`~wrapkit.log.RedactFilter` on the package logger, left out of log
  lines, of ``repr`` and of the message of a transport error (other secrets,
  such as a client ID, are added with ``_register_secret``, and ``_mask``
  masks them all in any text); a transport error is raised without its
  cause, or, with ``chain_transport_cause``, from a masked copy of its
  causes (:class:`TransportCause`);
* an optional on-disk cache of answers (of any method), off unless the
  caller passes a ``cache_dir``;
* a provenance record of every answer not raised as an error
  (:mod:`wrapkit.provenance`; of a streamed one, only with a snapshot), kept
  in the client's ``recorder`` and in the process-wide
  :func:`~wrapkit.provenance.session_recorder`;
* a snapshot (:mod:`wrapkit.snapshot`, chosen with the ``snapshot`` option
  or the ``WRAPKIT_SNAPSHOT`` and ``WRAPKIT_SNAPSHOT_DIR`` environment
  variables) that archives every answer, or replays them all without the
  network or an API key;
* turning an error status into the wrapper's own error class (``_check``,
  which a subclass overrides for its API's quirks).

Where a wrapper differs, it overrides a documented hook rather than
``_send``: ``_check``, ``_decode_json``, ``_cacheable``, ``_cache_key``,
``_announce``, ``_repr_fields``, ``_rate_limit``, ``_rate_limits``,
``_throttle_key``, ``_throttle_for``, ``_resolve_key``, ``_retry_policy``,
``_retry_answer``, ``_retry_error``, ``_on_retry``, ``_on_give_up``,
``_on_answer``, ``_describe_answer``, ``_no_attempts``, ``_attempt_guard``,
``_transport_error``, ``_key_header_for``, ``_user_agent`` and
``_adapter_throttle`` (see :class:`BaseClient`). It may call the helpers
``_mask``, ``_register_secret`` and ``_endpoint_throttle``, and read (never
assign) these attributes, which keep their names and types across minor
releases:

* ``_policy``: the :class:`~wrapkit.http.RetryPolicy` the client retries
  with (what ``_retry_policy`` returned, with the ``max_retries`` and
  ``retries`` options applied);
* ``_throttle``: the client's default throttle, a
  :class:`~wrapkit.http.Throttle` (:class:`~wrapkit.http.AsyncThrottle` on
  :class:`AsyncBaseClient`);
* ``_cache``: the :class:`~wrapkit.cache.DiskCache`, or ``None`` when
  caching is off.

A wrapper that offers public ``retry``, ``throttle`` or ``cache`` attributes
defines them as read-only properties over these; the base classes do not
claim those names.

:func:`error_text` and :func:`is_challenge` read an error answer and work
without the classes.

A subclass inherits the settings attributes, and Sphinx lists them on its API
page. To leave them out, add this to the subclass's ``autoclass`` (the line
is built from :data:`SETTINGS_ATTRIBUTES`, which ``python -m wrapkit.layout``
checks the docs against)::

    {exclude_members}

Per-endpoint limits are declared in ``rate_limits``, a table of
:class:`~wrapkit.http.EndpointLimit` (or bare
:class:`~wrapkit.http.RateLimit`) by URL prefix, path or name; the default
``_throttle_for`` picks the longest entry that matches a request, and
``_send(throttle="name")`` picks one by name::

    rate_limits = {
        "https://files.example.org": RateLimit(per_minute=10),
        "datasets/abc": EndpointLimit(RateLimit(per_minute=6), within=True),
        "cube": EndpointLimit(RateLimit(requests_per_second=1), match=False),
    }

Example:
    >>> class ExampleClient(BaseClient):
    ...     distribution = "example-client"
    ...     project_url = "https://github.com/example/example-client"
    ...     default_base_url = "https://api.example.org/v1"
    ...     key_env = "EXAMPLE_API_KEY"
    ...     key_params = ("api_key",)
    ...
    ...     def series(self, code: str) -> object:
    ...         params = [("code", code), ("api_key", self._require_key())]
    ...         resp = self._send("GET", "series", params=params, label=code)
    ...         return self._decode_json(resp, code)
"""

from __future__ import annotations  # For postponed evaluation of annotations

import base64  # For storing cached answer bodies as text
import contextlib  # For the no-op guard held around each attempt
import contextvars  # For telling the redirect guard whether redirects are followed
import dataclasses  # For the frozen records and copies of a retry policy
import datetime as dt  # For the time of a cache entry written before 0.10
import functools  # For caching version and redaction-filter lookups
import hashlib  # For the SHA-256 digests in cache keys
import io  # For the raw stream of an answer rebuilt from the cache
import json  # For the canonical JSON in body signatures and cache keys
import os  # For environment variables (the API key)
import re  # For finding the key's field in a request body
import textwrap  # For wrapping the docstring's exclude-members line
from collections.abc import Mapping, Sequence  # For Params and mapping checks
from importlib import metadata  # For the installed version in the User-Agent
from itertools import pairwise  # For linking the masked causes into a chain
from types import MappingProxyType  # For read-only class-level mappings
from typing import (
    TYPE_CHECKING,  # For the type-only imports below
    Any,  # For type hints
    ClassVar,  # For the settings attributes
    Literal,  # For the RetryMode type
    Self,  # For the return type of __enter__ and __aenter__
    TypedDict,  # For the constructor options
    Unpack,  # For typing the constructors' keyword options
)
from urllib.parse import (
    parse_qsl,  # For reading a URL's query parameters
    unquote,  # For decoding a password in the base URL
    urlencode,  # For writing a URL's query back
    urljoin,  # For resolving a redirect's Location
    urlsplit,  # For taking URLs apart
    urlunsplit,  # For putting URLs back together
)

import httpx  # For the async client, its answers and its errors
import requests  # For the sync session, its answers and its errors
from requests.adapters import Retry  # For urllib3's default retry methods
from requests.structures import CaseInsensitiveDict  # For cached answer headers

from wrapkit._secrets import (
    holds_secret,  # For finding a key in a header or a request body
    mask_bytes,  # For masking the key in an answer to archive
)
from wrapkit._urls import (
    leaves_origin,  # For keeping the key on the origin it belongs to
    without_user_info,  # For leaving a password out of recorded URLs
)
from wrapkit.cache import (
    DiskCache,  # For the on-disk answer cache
    cache_key,  # For the default cache key of a request
    resolve_cache_dir,  # For turning cache_dir into a directory
)
from wrapkit.http import (
    AsyncThrottle,  # For the async client's throttles
    EndpointLimit,  # For the per-endpoint limits in rate_limits
    RetryPolicy,  # For the retry rules
    Throttle,  # For the sync client's throttles
    ThrottledRetry,  # For the urllib3 retry of retries="adapter"
    adapter_session,  # For mounting the throttled urllib3 adapter
    arequest_with_retries,  # For the async retry loop
    gate_session,  # For gating a caller's session with the throttle
    request_with_retries,  # For the sync retry loop
    user_agent,  # For building the User-Agent header
)
from wrapkit.log import (
    RedactFilter,  # For masking the key in logs and errors
    loggable,  # For logging request parameters without the key
    package_logger,  # For the default logger of the package
)
from wrapkit.provenance import (
    Recorder,  # For the client's own log of answers
    retrieval,  # For the provenance record of an answer
    session_recorder,  # For the process-wide log every client also writes to
    utc_now,  # For the time an answer arrived
)
from wrapkit.snapshot import Snapshot  # For recording and replaying answers

if TYPE_CHECKING:
    import logging  # For the logger type hints
    from collections.abc import Callable, Generator, Iterable  # For type hints
    from types import TracebackType  # For the __exit__ and __aexit__ type hints

    from wrapkit.cache import CacheDir  # For the cache_dir option's type
    from wrapkit.http import (
        AnswerRetry,  # For the return type of the _retry_answer hook
        GiveUpEvent,  # For the give-up hook's event type
        RateLimit,  # For the client's published limit
        RetryEvent,  # For the retry hook's event type
        RetryKind,  # For the retry kinds a retry is announced for
    )
    from wrapkit.provenance import (
        Retrieval,  # For the provenance record type
        Source,  # For where an answer came from
    )
    from wrapkit.snapshot import StoredAnswer  # For an answer replayed from a snapshot

__all__ = [
    "REPLAY_KEY",
    "SETTINGS_ATTRIBUTES",
    "AsyncBaseClient",
    "AsyncClientOptions",
    "BaseClient",
    "ClientOptions",
    "Params",
    "TransportCause",
    "error_text",
    "is_challenge",
]

#: Query parameters as a mapping or as (name, value) pairs.
type Params = Mapping[str, Any] | Sequence[tuple[str, Any]]

#: What ``_require_key`` returns to a client replaying a snapshot without a
#: key. Replayed requests reach no server, so it is never sent.
REPLAY_KEY = "wrapkit-replay-no-key"

#: How a client retries: wrapkit's loop, or the session's own (one request),
#: or (``BaseClient`` only) a throttled urllib3 adapter the client mounts.
type RetryMode = Literal["wrapkit", "session", "adapter"]

#: The public settings attributes of :class:`BaseClient` and
#: :class:`AsyncBaseClient`, in the order of the recommended
#: ``:exclude-members:`` line in this module's docstring.
SETTINGS_ATTRIBUTES: tuple[str, ...] = (
    "distribution",
    "project_url",
    "default_base_url",
    "default_timeout",
    "rate_limit",
    "default_rate",
    "throttle_key",
    "retry_policy",
    "logger",
    "error_class",
    "key_env",
    "key_params",
    "key_header",
    "key_required",
    "missing_key_message",
    "response_encoding",
    "default_cache_ttl",
    "force_user_agent",
    "announce_each_attempt",
    "default_connect_timeout",
    "rate_limits",
    "session_headers",
    "adapter_retry_args",
    "retry_methods",
    "adapter_raise_on_status",
    "retry_class",
    "refused_statuses",
    "throttle_redirects",
    "caller_session",
    "key_repr_name",
    "chain_transport_cause",
    "session_user_agent",
    "live_retry_policy",
    "give_up_on_last",
    "announce_retry_kinds",
)


def _exclude_members_line() -> str:
    """
    This function returns the recommended ``:exclude-members:`` line, wrapped as in the docs.

    Returns:
        str: The option and every name of :data:`SETTINGS_ATTRIBUTES`, on
        lines of at most 79 characters indented for a literal block.
    """
    return textwrap.fill(
        ":exclude-members: " + ", ".join(SETTINGS_ATTRIBUTES),
        width=79,
        initial_indent="    ",
        subsequent_indent="        ",
        break_long_words=False,
        break_on_hyphens=False,
    ).lstrip()


if __doc__:  # pragma: no branch - absent only under ``python -OO``
    __doc__ = __doc__.replace("{exclude_members}", _exclude_members_line())

#: Words that mark an HTML answer as a bot challenge rather than an error page.
CHALLENGE_MARKERS = (
    "captcha",
    "challenge",
    "just a moment",
    "cf-chl",
    "verify you are human",
    "are you a robot",
)

# The first HTTP status that is an error.
_FIRST_ERROR_STATUS = 400

# Characters of an HTML answer searched for challenge words.
_CHALLENGE_SCAN = 20_000

# Response headers never cached (lower case): a cookie belongs to one session.
_UNCACHED_HEADERS = frozenset({"set-cookie", "set-cookie2"})

# Response headers that describe the bytes as they were sent (lower case). A
# stored body is kept decompressed and in one piece, so they do not describe it.
_TRANSFER_HEADERS = frozenset(
    {"content-encoding", "transfer-encoding", "content-length"}
)

# Request headers that choose the format or the language of an answer (lower
# case); a request's own are part of the key its answer is stored under.
_ACCEPT_HEADERS = frozenset({"accept", "accept-language"})

# Causes of a transport error kept with chain_transport_cause.
_CAUSE_DEPTH = 5


def _squash(text: str, limit: int) -> str:
    """
    This function collapses whitespace and cuts ``text`` to ``limit`` characters.

    Args:
        text (str): Any text.
        limit (int): Most characters kept.

    Returns:
        str: The text on one line.
    """
    return " ".join(text.split())[:limit]


def _message(body: object, keys: Sequence[str]) -> str | None:
    """
    This function finds an error message in a decoded JSON answer.

    Args:
        body (object): The decoded answer.
        keys (Sequence[str]): Fields to look in, in order. A field holding an
            object is looked into for its ``message``.

    Returns:
        str | None: The first non-empty message, or ``None``.
    """
    if not isinstance(body, dict):
        return None
    for key in keys:
        value = body.get(key)
        if isinstance(value, dict):
            value = value.get("message")
        if isinstance(value, (str, int, float)) and str(value).strip():
            return str(value)
    return None


def error_text(
    resp: requests.Response | httpx.Response,
    *,
    keys: Sequence[str] = ("message", "detail", "title", "error", "errorCode"),
    limit: int = 300,
    redact: Callable[[str], str] | None = None,
) -> str:
    """
    This function returns a short message for an error answer, for an exception.

    The message is the first of ``keys`` found in a JSON object answer (an
    object under a key, such as ``{"error": {"message": ...}}``, gives its
    ``message``), else the answer's text, else its reason phrase, else
    ``"no details"``; whitespace is collapsed and the result cut to
    ``limit`` characters. An answer may quote the key: pass ``redact`` (a
    client's ``_redact.redact``) to mask it before the text is cut, since a
    key cut in two no longer matches and its first part would show.

    Args:
        resp (requests.Response | httpx.Response): The answer.
        keys (Sequence[str]): JSON fields that may hold the message, in order.
        limit (int): Most characters returned.
        redact (Callable[[str], str] | None): Masks secrets in the message
            before it is cut.

    Returns:
        str: The message.
    """
    clean = redact or (lambda text: text)
    try:
        found = _message(resp.json(), keys)
    except (ValueError, RecursionError):  # not JSON, or nested too deeply to parse
        found = None
    if found is not None:
        return _squash(clean(found), limit)
    text = _squash(clean(resp.text), limit)
    if text:
        return text
    reason = getattr(resp, "reason", None) or getattr(resp, "reason_phrase", None)
    return str(reason) if reason else "no details"


def is_challenge(
    resp: requests.Response | httpx.Response,
    *,
    markers: Sequence[str] = CHALLENGE_MARKERS,
    statuses: frozenset[int] = frozenset({403, 429, 503}),
) -> bool:
    """
    This function tells whether an answer is a bot challenge (a CAPTCHA or JavaScript check).

    Such an answer is not the API's error: retrying will not help and its
    HTML is no message to show. An answer counts when it carries
    Cloudflare's ``cf-mitigated`` header, or when its status is one of
    ``statuses`` and it is HTML containing one of ``markers``
    (case-insensitive).

    Args:
        resp (requests.Response | httpx.Response): The answer.
        markers (Sequence[str]): Lower-case words that mark a challenge page.
        statuses (frozenset[int]): Statuses a challenge page comes with.

    Returns:
        bool: True for a challenge.
    """
    if resp.headers.get("cf-mitigated"):
        return True
    if resp.status_code not in statuses:
        return False
    text = resp.text[:_CHALLENGE_SCAN]
    html = "html" in resp.headers.get("Content-Type", "").lower()
    if not html and not text.lstrip().startswith("<"):
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


@functools.cache
def _dist_version(distribution: str) -> str:
    """
    This function returns the installed version of a distribution.

    Args:
        distribution (str): The distribution name.

    Returns:
        str: Its version, or ``"0"`` when it is not installed.
    """
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "0"


@functools.cache
def _redact_filter(logger_name: str, params: tuple[str, ...]) -> RedactFilter:
    """
    This function returns the redaction filter of a logger and key parameters, installed once.

    Args:
        logger_name (str): The package logger.
        params (tuple[str, ...]): Query parameters that carry a key.

    Returns:
        RedactFilter: The filter, installed on the HTTP loggers and the
        package logger.
    """
    return RedactFilter(params).install(logger_name)


def _pairs(params: Params | None) -> list[tuple[str, Any]]:
    """
    This function turns request parameters into (name, value) pairs.

    Args:
        params (Params | None): A mapping, pairs, or ``None``.

    Returns:
        list[tuple[str, Any]]: The pairs.
    """
    if params is None:
        return []
    items = params.items() if isinstance(params, Mapping) else params
    return [(str(k), v) for k, v in items]


def _body_signature(body: object, hidden: Iterable[str]) -> list[str] | None:
    """
    This function describes a request body for a cache key.

    Args:
        body (object): The JSON body, else the ``data`` body, else ``None``.
        hidden (Iterable[str]): Key parameter names, left out of a mapping
            body so a key never influences the cache file name.

    Returns:
        list[str] | None: ``None`` for no body, ``["bytes", <sha256>]`` for
        bytes, ``["text", <text>]`` for a str, otherwise ``["json", <JSON
        with sorted keys>]``.

    Raises:
        ValueError: If the body is none of those and cannot be encoded as
            JSON (a file object or a generator, for example).
    """
    if body is None:
        return None
    if isinstance(body, (bytes, bytearray)):
        return ["bytes", hashlib.sha256(body).hexdigest()]
    if isinstance(body, str):
        return ["text", body]
    if isinstance(body, Mapping):
        skip = set(hidden)
        body = {k: v for k, v in body.items() if k not in skip}
    try:
        text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        msg = (
            "cache=True needs a body that is bytes, str or JSON-serialisable, "
            f"got {type(body).__name__}."
        )
        raise ValueError(msg) from exc
    return ["json", text]


def _is_stored_answer(payload: Mapping[str, Any]) -> bool:
    """
    This function tells whether a cache entry is an answer as ``_accept`` stores one.

    Args:
        payload (Mapping[str, Any]): A JSON object read from the cache.

    Returns:
        bool: ``True`` when it has an integer ``status``, a ``headers``
        object of strings, a ``url`` string and base64 ``content``; an entry
        written in another format under the same key is not.
    """
    status, headers = payload.get("status"), payload.get("headers")
    content, url = payload.get("content"), payload.get("url")
    if type(status) is not int or not isinstance(url, str):
        return False
    if not isinstance(headers, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
    ):
        return False
    if not isinstance(content, str):
        return False
    try:
        base64.b64decode(content, validate=True)
    except ValueError:  # binascii.Error
        return False
    return True


def _kept_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """
    This function returns the headers of an answer that may be cached.

    Args:
        headers (Iterable[tuple[str, str]]): The answer's (name, value) pairs.

    Returns:
        dict[str, str]: The headers without ``Set-Cookie`` and
        ``Set-Cookie2`` (any case), which belong to one session only.
    """
    return {k: v for k, v in headers if k.lower() not in _UNCACHED_HEADERS}


def _accept_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """
    This function returns the headers of a request that choose the format or the language of its answer.

    Args:
        headers (Mapping[str, str] | None): The request's own headers.

    Returns:
        dict[str, str]: ``Accept`` and ``Accept-Language`` (any case), under
        their lower-case names; empty when the request gives neither.
    """
    given = dict(headers or {})
    return {k.lower(): str(v) for k, v in given.items() if k.lower() in _ACCEPT_HEADERS}


def _key_with_accept(key: str, accept: Mapping[str, str]) -> str:
    """
    This function adds a request's ``Accept`` headers to its cache key.

    Args:
        key (str): What ``_cache_key`` returned.
        accept (Mapping[str, str]): What :func:`_accept_headers` returned.

    Returns:
        str: ``key`` itself when ``accept`` is empty, so the entries of such
        requests keep their names; otherwise a SHA-256 digest, in hex, of the
        key and the headers.
    """
    if not accept:
        return key
    blob = json.dumps([key, sorted(accept.items())], separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


_GUARD_ATTRIBUTE = "_wrapkit_key_guard"

# The session classes the guard knows, kept from import time: a test may later
# replace requests.Session or httpx.AsyncClient with a function that builds a
# stand-in, which isinstance() refuses.
_SESSION = requests.Session
_ASYNC_SESSION = httpx.AsyncClient

# Whether the request being sent follows redirects. The guard's hooks see every
# answer but not that option; without it they would refuse a redirect the
# caller asked to be handed instead.
_FOLLOWS_REDIRECTS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "wrapkit_follows_redirects", default=True
)

# Redirects that repeat the request with its body, whatever the method.
_REPEATING_STATUSES = frozenset({307, 308})
_MOVED_PERMANENTLY = 301


@contextlib.contextmanager
def _following(*, follows: bool) -> Generator[None]:
    """
    This function tells the redirect guard whether the requests sent inside the block follow redirects.

    Args:
        follows (bool): Whether they do.

    Yields:
        None: Nothing.
    """
    token = _FOLLOWS_REDIRECTS.set(follows)
    try:
        yield
    finally:
        _FOLLOWS_REDIRECTS.reset(token)


class _KeyGuard:
    """
    This class keeps a session's credentials from following a redirect to another origin.

    ``requests`` and ``httpx`` drop only ``Authorization`` when a redirect
    leaves the host; a key sent under another header (``X-API-Key``, say)
    would go along. One guard is attached to each session, whatever number
    of clients send through it: on a redirect that leaves the origin (see
    :func:`wrapkit._urls.leaves_origin`) it removes, from the request just
    sent and so from the one the library builds next, every header that is
    one of the clients' key headers or whose value holds one of their
    registered secrets.

    A 307 or 308 redirect repeats the request's body too. One that leaves the
    origin is refused with an error when the body holds a registered secret
    or a field named like a key parameter: sending the request without its
    body would ask for something else. A body that is a file or an iterator
    cannot be read here and is not checked.
    """

    def __init__(self, logger: logging.Logger) -> None:
        """
        This method creates an empty guard.

        Args:
            logger (logging.Logger): Where a removed header is reported.
        """
        self.logger = logger
        self.filters: list[RedactFilter] = []
        self.names: set[str] = set()
        self.fields: set[str] = set()

    def add(
        self, redact: RedactFilter, name: str | None, fields: Iterable[str] = ()
    ) -> None:
        """
        This method makes the guard protect one more client's secrets.

        Args:
            redact (RedactFilter): The client's filter, whose registered
                secrets (the key among them) are looked for in header values.
            name (str | None): The client's key header, removed whatever its
                value.
            fields (Iterable[str]): The client's key parameters, looked for
                as field names in a request body.
        """
        if not any(f is redact for f in self.filters):
            self.filters.append(redact)
        if name:
            self.names.add(name.lower())
        self.fields.update(fields)

    def _secrets(self) -> list[str]:
        """
        This method returns the secrets of every client the guard protects.

        Returns:
            list[str]: The registered secrets.
        """
        return [secret for f in self.filters for secret in f.secrets]

    def _holds_key(self, body: object) -> bool:
        """
        This method tells whether a request body carries a key.

        Args:
            body (object): The body as sent: ``bytes``, ``str``, ``None`` or
                something that cannot be read without using it up.

        Returns:
            bool: ``True`` if a text or bytes body holds a registered secret
            or a field named like a key parameter.
        """
        if isinstance(body, str):
            body = body.encode("utf-8", "surrogatepass")
        if not isinstance(body, bytes | bytearray):
            return False
        data = bytes(body)
        if holds_secret(data, self._secrets()):
            return True
        names = b"|".join(re.escape(name.encode("utf-8")) for name in self.fields)
        return (
            bool(names)
            and re.search(rb"\b(?:" + names + rb")\b[\"']?\s*[=:]", data) is not None
        )

    def refusal(self, body: object, status: int, old: str, new: str) -> str | None:
        """
        This method tells why a redirect that repeats the request's body is not followed.

        Args:
            body (object): The request's body.
            status (int): The status of the redirect.
            old (str): The URL that answered with the redirect.
            new (str): The URL the redirect points at.

        Returns:
            str | None: The error message, or ``None`` when the redirect may
            be followed (or is not followed anyway).
        """
        if (
            not _FOLLOWS_REDIRECTS.get()
            or not leaves_origin(old, new)
            or not self._holds_key(body)
        ):
            return None
        return (
            f"The {status} redirect from {_host(old)} to {_host(new)} was not "
            "followed: it leaves the origin, and the request's body holds the key."
        )

    def strip(self, headers: Any, old: str, new: str) -> None:  # ruff: ignore[any-type] - requests' and httpx's header mappings
        """
        This method removes the credential headers of a request about to be redirected elsewhere.

        Args:
            headers (Any): The request's headers (``requests`` or ``httpx``).
            old (str): The URL that answered with the redirect.
            new (str): The URL the redirect points at.
        """
        if not leaves_origin(old, new):
            return
        secrets = self._secrets()
        dropped = [
            name
            for name, value in list(headers.items())
            if name.lower() in self.names
            or holds_secret(
                value
                if isinstance(value, bytes)
                else value.encode("utf-8", "surrogatepass"),
                secrets,
            )
        ]
        for name in dropped:
            del headers[name]
        if dropped:
            self.logger.info(
                "Not sending %s to %s: the redirect from %s leaves its origin",
                ", ".join(sorted(dropped)),
                _host(new),
                _host(old),
            )

    def requests_hook(self, resp: requests.Response, *args: Any, **kwargs: Any) -> None:
        """
        This method is the ``requests`` response hook that applies the guard to a redirect.

        Args:
            resp (requests.Response): An answer, one hop of a redirect or not.
            *args (Any): Ignored hook arguments.
            **kwargs (Any): Ignored hook arguments.

        Raises:
            requests.RequestException: If following the redirect would send
                a body that holds the key to another origin.
        """
        del args, kwargs
        location = resp.headers.get("location") if resp.is_redirect else None
        if not location:
            return
        new = urljoin(resp.url, location)
        if resp.status_code in _REPEATING_STATUSES:
            refused = self.refusal(resp.request.body, resp.status_code, resp.url, new)
            if refused is not None:
                resp.close()
                raise requests.RequestException(refused, request=resp.request)
        self.strip(resp.request.headers, resp.url, new)

    async def httpx_hook(self, resp: httpx.Response) -> None:
        """
        This method is the ``httpx`` response event hook that applies the guard to a redirect.

        Args:
            resp (httpx.Response): An answer, one hop of a redirect or not.

        Raises:
            httpx.RequestError: If following the redirect would send a body
                that holds the key to another origin.
        """
        if not resp.has_redirect_location:
            return
        request = resp.request
        old = str(request.url)
        new = str(request.url.join(resp.headers["location"]))
        # Unlike requests, httpx also repeats the body of a PUT, PATCH or
        # DELETE on a 301.
        if resp.status_code in _REPEATING_STATUSES or (
            resp.status_code == _MOVED_PERMANENTLY and request.method != "POST"
        ):
            stream = request.stream
            body = b"".join(stream) if isinstance(stream, httpx.ByteStream) else None
            refused = self.refusal(body, resp.status_code, old, new)
            if refused is not None:
                raise httpx.RequestError(refused, request=request)
        self.strip(request.headers, old, new)


def _host(url: str) -> str:
    """
    This function returns a URL's host and port, for a message.

    Args:
        url (str): The URL.

    Returns:
        str: The host and port, without user info.
    """
    return urlsplit(without_user_info(url)).netloc


def _guard(session: object, logger: logging.Logger) -> _KeyGuard | None:
    """
    This function returns the redirect guard of a session, attaching one first if it has none.

    Only real ``requests`` sessions and ``httpx`` clients get one; a test
    double, which follows no redirects, is left as it is.

    Args:
        session (object): The session a client sends through.
        logger (logging.Logger): Where the guard reports, if it is new.

    Returns:
        _KeyGuard | None: The guard, or ``None`` for another kind of object.
    """
    guard = getattr(session, _GUARD_ATTRIBUTE, None)
    if isinstance(guard, _KeyGuard):
        return guard
    if isinstance(session, _SESSION):
        guard = _KeyGuard(logger)
        session.hooks["response"].append(guard.requests_hook)
    elif isinstance(session, _ASYNC_SESSION):
        guard = _KeyGuard(logger)
        hooks = session.event_hooks
        session.event_hooks = {
            **hooks,
            "response": [*hooks["response"], guard.httpx_hook],
        }
    else:
        return None
    setattr(session, _GUARD_ATTRIBUTE, guard)
    return guard


def _without_params(url: str, names: Iterable[str]) -> str:
    """
    This function returns ``url`` without the query parameters in ``names`` and without user info.

    Args:
        url (str): The URL of an answer.
        names (Iterable[str]): Query parameters to drop (the key parameters).

    Returns:
        str: The URL, unchanged when it has none of them.
    """
    url = without_user_info(url)
    drop = set(names)
    parts = urlsplit(url)
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    if not drop or not any(name in drop for name, _ in pairs):
        return url
    kept = urlencode([(k, v) for k, v in pairs if k not in drop])
    return urlunsplit(parts._replace(query=kept))


class TransportCause(Exception):  # ruff: ignore[exception-class-without-error-suffix] - names a cause, not an error of its own
    """
    This class is a masked copy of one cause of a transport error.

    With ``chain_transport_cause`` set, ``_send`` raises a transport error
    from a chain of these, one per cause of the original error (urllib3's
    ``MaxRetryError``, then its ``NewConnectionError``, say), so a traceback
    still tells what went wrong. Each holds only the original's class name
    and its message with the secrets masked: no reference to the original
    error, its traceback, request or answer. It is never raised by itself.

    Attributes:
        type_name (str): The original's class, with its module unless it is
            a built-in, such as ``urllib3.exceptions.NewConnectionError``.
        message (str): The original's message, secrets masked.
    """

    def __init__(self, type_name: str, message: str) -> None:
        """
        This method keeps the class name and the masked message.

        Args:
            type_name (str): The original's class name.
            message (str): The original's message, already masked.
        """
        super().__init__(f"{type_name}: {message}")
        self.type_name = type_name
        self.message = message

    def __reduce__(self) -> tuple[type[TransportCause], tuple[str, str]]:
        """
        This method pickles by the class name and the message.

        Returns:
            tuple[type[TransportCause], tuple[str, str]]: How to rebuild it.
        """
        return type(self), (self.type_name, self.message)


def _next_cause(exc: BaseException) -> BaseException | None:
    """
    This function returns the error an error was raised from, as a traceback shows it.

    Args:
        exc (BaseException): An error.

    Returns:
        BaseException | None: Its ``__cause__``; else its ``__context__``
        unless that is suppressed; else ``None``.
    """
    if exc.__cause__ is not None:
        return exc.__cause__
    return None if exc.__suppress_context__ else exc.__context__


def _type_name(exc: BaseException) -> str:
    """
    This function names an error's class as a traceback does.

    Args:
        exc (BaseException): An error.

    Returns:
        str: ``module.QualifiedName``, or the bare name of a built-in.
    """
    cls = type(exc)
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _masked_causes(exc: BaseException, mask: Callable[[str], str]) -> TransportCause:
    """
    This function copies the causes of a transport error as a chain of :class:`TransportCause`.

    Args:
        exc (BaseException): The error the HTTP library raised.
        mask (Callable[[str], str]): Masks the secrets in a message.

    Returns:
        TransportCause: The first copy; each links to the next through
        ``__cause__``. The causes of ``exc`` are followed (see
        :func:`_next_cause`) at most ``_CAUSE_DEPTH`` deep; an error with
        no cause is copied itself.
    """
    found: list[BaseException] = []
    seen = {id(exc)}
    err = _next_cause(exc)
    while err is not None and id(err) not in seen and len(found) < _CAUSE_DEPTH:
        seen.add(id(err))
        found.append(err)
        err = _next_cause(err)
    chain = [TransportCause(_type_name(err), mask(str(err))) for err in found or [exc]]
    for link, cause in pairwise(chain):
        link.__cause__ = cause
    return chain[0]


class _CommonOptions(TypedDict, total=False):
    """This class holds the constructor options shared by both client classes (see their docs)."""

    base_url: str
    timeout: float
    connect_timeout: float | None
    requests_per_second: float | None
    max_retries: int
    api_key: str | None
    cache_dir: CacheDir
    cache_ttl: float
    retries: RetryMode
    recorder: Recorder | None
    snapshot: Snapshot | None


class ClientOptions(_CommonOptions, total=False):
    """This class holds the keyword-only options of :class:`BaseClient` (documented there)."""

    session: requests.Session | None
    throttle: Throttle | None


class AsyncClientOptions(_CommonOptions, total=False):
    """This class holds the keyword-only options of :class:`AsyncBaseClient` (documented there)."""

    session: httpx.AsyncClient | None
    throttle: AsyncThrottle | None


@dataclasses.dataclass(frozen=True)
class _Prepared:
    """
    This class holds what ``_send`` works out before it sends a request.

    Attributes:
        verb (str): The HTTP method, upper case.
        url (str): The URL, without parameters.
        name (str): Secret-free name of the request, for retry and answer
            log lines and for errors.
        pairs (list[tuple[str, Any]]): The query parameters.
        key (str | None): The cache key, or ``None`` when the request does
            not use the cache.
        log_name (str): Secret-free name for the request line.
        body (object): The JSON body, else the ``data`` body, else ``None``.
        accept (Mapping[str, str]): The request's own ``Accept`` and
            ``Accept-Language`` headers, under lower-case names.
    """

    verb: str
    url: str
    name: str
    pairs: list[tuple[str, Any]]
    key: str | None
    log_name: str = ""
    body: object = None
    accept: Mapping[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class _Endpoint:
    """
    This class is an entry of a client's ``rate_limits``, resolved at construction.

    Attributes:
        entry (EndpointLimit): The entry as declared.
        key (str | None): The throttle key its budget is shared under.
        prefix (str | None): The lower-case URL (or path) it matches, in the
            form :func:`_match_form` gives; ``None`` when it is chosen by
            name only.
    """

    entry: EndpointLimit
    key: str | None
    prefix: str | None


def _is_absolute(path_or_url: str) -> bool:
    """
    This function tells whether a path or URL is a full ``http`` or ``https`` URL.

    Args:
        path_or_url (str): A path or a URL.

    Returns:
        bool: ``True`` for a full URL, which ``_url`` keeps as it is; the
        scheme may be in any case.
    """
    return path_or_url[:8].lower().startswith(("http://", "https://"))


def _match_form(url: str) -> str:
    """
    This function returns a URL in the form ``rate_limits`` entries are compared in.

    Args:
        url (str): A URL (or a path, when the client has no base URL).

    Returns:
        str: The URL without its query and fragment, lower case, without
        leading or trailing slashes.
    """
    parts = urlsplit(url)
    bare = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    return bare.lower().strip("/")


def _limit_key(name: str, stem: str | None) -> str | None:
    """
    This function derives the throttle key of a ``rate_limits`` entry from its name.

    Args:
        name (str): The entry's name: a full URL, or a path or free name.
        stem (str | None): The client's default throttle key.

    Returns:
        str | None: For a full URL, its host, followed by ``/`` and its path
        when it has one; otherwise ``"<stem>/<name>"``, or ``None`` (a
        budget of this client alone) when the client has no throttle key.
    """
    if _is_absolute(name):
        parts = urlsplit(name)
        host = parts.hostname or ""
        path = parts.path.strip("/").lower()
        return f"{host}/{path}" if path else host
    if stem is None:
        return None
    return f"{stem}/{name.strip('/').lower()}"


class _Reannouncer:
    """This class logs the request line again before the retries of some kinds only."""

    def __init__(
        self,
        kinds: frozenset[RetryKind],
        report: Callable[[RetryEvent], None],
        prepared: _Prepared,
        announce: Callable[[_Prepared], None],
    ) -> None:
        """
        This method keeps what to watch for and what to call.

        Args:
            kinds (frozenset[RetryKind]): Retries followed by a request line.
            report (Callable[[RetryEvent], None]): The client's ``_on_retry``.
            prepared (_Prepared): The request.
            announce (Callable[[_Prepared], None]): Logs its request line.
        """
        self.kinds = kinds
        self.report = report
        self.prepared = prepared
        self.announce = announce
        self.due = False

    def on_retry(self, event: RetryEvent) -> None:
        """
        This method notes whether the coming attempt is announced, then reports the retry.

        Args:
            event (RetryEvent): The retry.
        """
        self.due = event.kind in self.kinds
        self.report(event)

    def before_attempt(self, attempt: int) -> None:
        """
        This method logs the request line if the retry that led here asks for it.

        Args:
            attempt (int): The attempt about to be sent.
        """
        del attempt  # the retry's kind decides, not the number
        if self.due:
            self.announce(self.prepared)
        self.due = False


class _ClientCore[RespT: (requests.Response, httpx.Response)]:
    """
    This class holds what both client classes share: settings, the key, logging and the cache.

    Generic over the answer type, so the hooks of :class:`BaseClient` take a
    ``requests.Response`` and those of :class:`AsyncBaseClient` an
    ``httpx.Response``. The class attributes are documented one by one
    below; a subclass sets the ones its API needs.
    """

    #: Distribution name, for the installed version and the User-Agent
    #: product token.
    distribution: ClassVar[str] = "wrapkit"
    #: The project's URL, in the User-Agent.
    project_url: ClassVar[str] = ""
    #: Root that relative paths are joined to (the ``base_url`` option wins).
    default_base_url: ClassVar[str] = ""
    #: Per-request timeout in seconds (the ``timeout`` option wins).
    default_timeout: ClassVar[float] = 30.0
    #: Seconds allowed to connect, when that differs from ``timeout`` (the
    #: ``connect_timeout`` option wins); ``None`` applies ``timeout`` to the
    #: connection too.
    default_connect_timeout: ClassVar[float | None] = None
    #: The provider's published limit; never exceeded. A subclass sets it on
    #: the class, or on the instance before calling ``super().__init__``, or
    #: overrides ``_rate_limit``.
    rate_limit: RateLimit | None = None
    #: Requests a second when the caller gives none (``None``: as fast as
    #: ``rate_limit`` allows, or no throttle).
    default_rate: ClassVar[float | None] = None
    #: Key shared by every throttle of the provider; the base URL's host when
    #: ``None``. Override ``_throttle_key`` to choose one per instance.
    throttle_key: ClassVar[str | None] = None
    #: Limits of single endpoints, each with a budget of its own, by name: a
    #: URL prefix (``"https://files.example.org/"``), a path below the base
    #: URL (``"datasets/abc"``) or, for an
    #: :class:`~wrapkit.http.EndpointLimit` with ``match=False``, any name
    #: (chosen with ``_send(throttle="name")``). A bare ``RateLimit`` means
    #: ``EndpointLimit(limit)``. Requests matching no entry wait on the
    #: default throttle. With ``retries="session"`` (or ``"adapter"``) the
    #: urllib3 retries wait on the one throttle given to the adapter, so the
    #: entries pace first attempts only. Override ``_rate_limits`` to choose
    #: them per instance.
    rate_limits: ClassVar[Mapping[str, RateLimit | EndpointLimit]] = MappingProxyType(
        {}
    )
    #: Retry rules; the ``max_retries`` option overrides their count.
    #: Override ``_retry_policy`` to choose them per instance.
    retry_policy: ClassVar[RetryPolicy] = RetryPolicy()
    #: The package logger: request lines, retries, cache hits.
    logger: ClassVar[logging.Logger] = package_logger(__name__)
    #: Raised for error answers and a missing key; called with one message.
    error_class: ClassVar[type[Exception]] = RuntimeError
    #: Environment variable(s) read for the key; the first non-empty one wins.
    key_env: ClassVar[str | tuple[str, ...]] = ()
    #: Query parameters that carry the key: masked in logs and left out of
    #: cache keys.
    key_params: ClassVar[tuple[str, ...]] = ()
    #: Header that carries the key (``"X-ClientId"``, say), added to every
    #: request to the origin of ``base_url`` when there is a key; ``None``
    #: sends no key header. Override ``_key_header_for`` to send it to other
    #: hosts.
    key_header: ClassVar[str | None] = None
    #: Raise ``error_class`` at construction when there is no key.
    key_required: ClassVar[bool] = False
    #: Message of the missing-key error; a generic one naming ``key_env``
    #: when empty.
    missing_key_message: ClassVar[str] = ""
    #: Encoding set on every answer before it is read; ``None`` leaves the
    #: HTTP library's choice.
    response_encoding: ClassVar[str | None] = "utf-8"
    #: Seconds a cached answer stays fresh (the ``cache_ttl`` option wins).
    default_cache_ttl: ClassVar[float] = 86400.0
    #: Send the client's User-Agent on every request, even through a session
    #: that has its own (``False``: such a session keeps its own).
    force_user_agent: ClassVar[bool] = False
    #: Log the request line (``_announce``) before every attempt, after the
    #: throttle wait, rather than once before the first; a cache hit is
    #: announced once, before it is returned. ``False``: once per ``_send``,
    #: plus again before the retries of ``announce_retry_kinds``.
    announce_each_attempt: ClassVar[bool] = False
    #: Retry kinds (:data:`~wrapkit.http.RetryKind`), such as
    #: ``frozenset({"answer"})``, before whose retries the request line is
    #: logged again, after the throttle wait; it is logged once before the
    #: first attempt as usual. Unused when ``announce_each_attempt`` is set.
    announce_retry_kinds: ClassVar[frozenset[RetryKind]] = frozenset()
    #: Name under which ``repr`` shows whether a key is set, for a wrapper
    #: whose public parameter has another name (``token``, say).
    key_repr_name: ClassVar[str] = "api_key"
    #: Raise a transport error from a masked copy of its causes (a chain of
    #: :class:`TransportCause`) rather than ``from None``, to tell what went
    #: wrong under it (a refused connection, a failed name lookup).
    chain_transport_cause: ClassVar[bool] = False
    #: Put the client's User-Agent in the headers of a session the client
    #: creates, so code that uses ``session`` directly sends it too. A
    #: caller's session is never changed.
    session_user_agent: ClassVar[bool] = False
    #: Build the retry rules for each request with ``_retry_policy`` (the
    #: ``max_retries`` and ``retries`` options applied), so a change to the
    #: attributes it reads applies to the next request; ``_policy`` keeps
    #: the rules built at construction. A ``retry_policy`` given to
    #: ``_send`` still wins.
    live_retry_policy: ClassVar[bool] = False
    #: Also call ``_on_give_up`` (with ``event.last`` set) for a
    #: ``Retry-After`` too long to wait out on the last attempt, which is not
    #: retried anyway, so a client that words the give-up in ``_check`` hears
    #: of it there too. Off by default: a 0.8 override is called as before.
    give_up_on_last: ClassVar[bool] = False
    #: Headers set on a session the client creates (``Accept:
    #: application/json``, say), whatever ``retries`` is; a session passed in
    #: or assigned keeps its own.
    session_headers: ClassVar[Mapping[str, str]] = MappingProxyType({})

    # The values the ``retries`` option accepts.
    _retry_modes: ClassVar[tuple[str, ...]] = ("wrapkit", "session")

    # Masks the key in logs and messages: one per logger and key parameters.
    _redact: ClassVar[RedactFilter] = _redact_filter(logger.name, key_params)

    # User-Agent of the HTTP library itself, replaced on every request.
    _stock_agent: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        This method gives the subclass the redaction filter of its logger and key parameters.

        Args:
            **kwargs (Any): Passed on to ``object.__init_subclass__``.
        """
        super().__init_subclass__(**kwargs)
        cls._redact = _redact_filter(cls.logger.name, tuple(cls.key_params))

    def _configure(self, options: Mapping[str, Any], allowed: frozenset[str]) -> None:
        """
        This method applies the options both classes share; nothing touches the network.

        The key is resolved here, before the constructor builds the throttle,
        so ``_rate_limit``, ``_throttle_key`` and ``_retry_policy`` can look
        at ``self._api_key``.

        Args:
            options (Mapping[str, Any]): The constructor's keyword options.
            allowed (frozenset[str]): The option names the class accepts.

        Raises:
            TypeError: If an option is unknown.
            ValueError: If ``retries`` is not one of the class's modes
                (``"wrapkit"`` or ``"session"``, and on :class:`BaseClient`
                ``"adapter"``).
        """
        unknown = sorted(set(options) - allowed)
        if unknown:
            msg = (
                f"{type(self).__name__} got unexpected option(s): {', '.join(unknown)}."
            )
            raise TypeError(msg)
        retries = options.get("retries", "wrapkit")
        if retries not in self._retry_modes:
            *first, last = (repr(mode) for mode in self._retry_modes)
            msg = f"retries must be {', '.join(first)} or {last}, got {retries!r}."
            raise ValueError(msg)
        self.retries: RetryMode = retries
        self.base_url: str = options.get("base_url") or self.default_base_url
        self.timeout: float = options.get("timeout", self.default_timeout)
        connect = options.get("connect_timeout")
        self.connect_timeout: float | None = (
            self.default_connect_timeout if connect is None else connect
        )
        self._max_retries_option: int | None = options.get("max_retries")
        # Absent means "from the environment" (WRAPKIT_SNAPSHOT and
        # WRAPKIT_SNAPSHOT_DIR); None turns snapshots off. Resolved before the
        # key, because a replaying client needs none.
        self._snapshot: Snapshot | None = (
            options["snapshot"] if "snapshot" in options else Snapshot.from_env()
        )
        self._told_older_snapshot = False
        self._recorder: Recorder | None = (
            options["recorder"] if "recorder" in options else Recorder()
        )
        self._api_key = self._resolve_key(options.get("api_key"))
        self._redact.register(self._api_key)
        self._redact.register(unquote(urlsplit(self.base_url).password or ""))
        if self.key_required:
            self._require_key()
        # "adapter" mounts a urllib3 retry built from the policy as it is
        # before its retries are zeroed for _send; "session" zeroes them as
        # soon as _retry_options sees them, as in 0.8.
        self._sends_once = retries == "session"
        policy = self._retry_options(self._retry_policy())
        self._adapter_policy: RetryPolicy = policy
        self._sends_once = retries != "wrapkit"
        self._policy: RetryPolicy = self._retry_options(policy)
        directory = resolve_cache_dir(options.get("cache_dir"), self.logger.name)
        self._cache = (
            DiskCache(
                directory,
                options.get("cache_ttl", self.default_cache_ttl),
                hidden=self.key_params,
                logger=self.logger,
            )
            if directory is not None
            else None
        )
        self.user_agent: str = self._user_agent()

    def _user_agent(self) -> str:
        """
        This method returns the User-Agent the client sends.

        Called once by the constructor, which stores the result as
        ``self.user_agent``; every request sends that attribute. Override
        for a wrapper that sends a User-Agent of its own form.

        Returns:
            str: The browser-like string of :func:`~wrapkit.http.user_agent`,
            naming ``distribution``, its installed version and
            ``project_url``.
        """
        return user_agent(
            self.distribution, _dist_version(self.distribution), self.project_url
        )

    def _resolve_key(self, api_key: str | None) -> str | None:
        """
        This method returns the API key to use, stripped.

        ``None`` reads the ``key_env`` variables; any string given, ``""``
        included, is used as is and never falls back to the environment. An
        empty or blank key means "no key". Override to change that.

        Args:
            api_key (str | None): The ``api_key`` option.

        Returns:
            str | None: The key, or ``None`` for none.
        """
        if api_key is None:
            names = (self.key_env,) if isinstance(self.key_env, str) else self.key_env
            api_key = next(
                (
                    value
                    for name in names
                    if (value := os.environ.get(name, "").strip())
                ),
                "",
            )
        return api_key.strip() or None

    def _require_key(self) -> str:
        """
        This method returns the API key, or raises the error class when there is none.

        A client replaying a snapshot needs no key: without one it gets
        :data:`REPLAY_KEY`, which is never sent anywhere (replayed requests
        reach no server) and is left out of the snapshot key like any key.

        Returns:
            str: The key.

        Raises:
            Exception: ``error_class``, with ``missing_key_message``.
        """  # ruff: ignore[extraneous-docstring-exception] - raises the class's own `error_class`
        if self._api_key is None and self._replaying:
            return REPLAY_KEY
        if self._api_key is None:
            names = (self.key_env,) if isinstance(self.key_env, str) else self.key_env
            hint = f" or set {' or '.join(names)}" if names else ""
            msg = self.missing_key_message or f"No API key: pass api_key=...{hint}."
            raise self.error_class(msg)
        return self._api_key

    @property
    def recorder(self) -> Recorder | None:
        """
        This property is the log of the answers this client received.

        Every answer that passed ``_check`` (from the network, the cache or a
        snapshot) is logged here as a :class:`~wrapkit.provenance.Retrieval`,
        and also in :func:`~wrapkit.provenance.session_recorder`. A streamed
        answer is logged only when a snapshot records it, because only then
        is its body read. Set with the ``recorder`` option, which may be
        shared between clients; ``None`` keeps no client log.

        Returns:
            Recorder | None: The client's recorder.
        """
        return self._recorder

    @property
    def snapshot(self) -> Snapshot | None:
        """
        This property is the snapshot the client records answers to or replays them from.

        Returns:
            Snapshot | None: The ``snapshot`` option, or the one the
            ``WRAPKIT_SNAPSHOT`` and ``WRAPKIT_SNAPSHOT_DIR`` environment
            variables named when the client was built, or ``None``.
        """
        return self._snapshot

    @property
    def _replaying(self) -> bool:
        """
        This property tells whether every answer comes from a snapshot.

        Returns:
            bool: ``True`` when the snapshot is in replay mode.
        """
        return self._snapshot is not None and self._snapshot.replaying

    def _repr_fields(self) -> dict[str, object]:
        """
        This method returns what ``repr`` shows of the client.

        Override to add the settings that tell two clients apart (a language,
        a region), for example ``{**super()._repr_fields(), "lang": self.lang}``.
        Never return the key itself.

        Returns:
            dict[str, object]: ``api_key`` (``"set"`` or ``"unset"``; named
            ``key_repr_name``) when the class declares a key (``key_env``,
            ``key_params`` or ``key_header``), then ``timeout``, then
            ``connect_timeout`` when it is set.
        """
        fields: dict[str, object] = {}
        if self.key_env or self.key_params or self.key_header:
            fields[self.key_repr_name] = "set" if self._api_key else "unset"
        fields["timeout"] = self.timeout
        if self.connect_timeout is not None:
            fields["connect_timeout"] = self.connect_timeout
        return fields

    def _request_timeout(
        self, timeout: float | tuple[float, float] | None = None
    ) -> float | tuple[float, float]:
        """
        This method returns the timeout of a request, as ``requests`` takes it.

        Args:
            timeout (float | tuple[float, float] | None): The timeout given
                to ``_send``: a ``(connect, read)`` pair is used as it is, a
                number replaces ``timeout``; the client's own when ``None``.

        Returns:
            float | tuple[float, float]: The read timeout alone, or
            ``(connect_timeout, read)`` when ``connect_timeout`` is set.
        """
        if isinstance(timeout, tuple):
            return timeout
        read = self.timeout if timeout is None else timeout
        return read if self.connect_timeout is None else (self.connect_timeout, read)

    def __repr__(self) -> str:
        """
        This method describes the client without revealing the key.

        Returns:
            str: ``ClassName(name=value, ...)`` from :meth:`_repr_fields`,
            each value as its ``repr`` except the key marker (named
            ``key_repr_name``), for example
            ``ExampleClient(api_key=set, timeout=30.0)``.
        """
        shown = ", ".join(
            f"{name}={value}" if name == self.key_repr_name else f"{name}={value!r}"
            for name, value in self._repr_fields().items()
        )
        return f"{type(self).__name__}({shown})"

    def _url(self, path_or_url: str) -> str:
        """
        This method joins a path to the base URL; a full URL is kept as it is.

        Args:
            path_or_url (str): A path below ``base_url``, or a full URL.

        Returns:
            str: The URL to request.
        """
        if _is_absolute(path_or_url) or not self.base_url:
            return path_or_url
        if not path_or_url:
            return self.base_url
        return f"{self.base_url.rstrip('/')}/{path_or_url.lstrip('/')}"

    def _rate_limit(self) -> RateLimit | None:
        """
        This method returns the limit the client's throttle enforces.

        Called once by the constructor, after the key is resolved. Override
        when the limit depends on the instance, such as a higher limit for
        callers with a key (``self._api_key`` is set). The
        ``requests_per_second`` option is checked against the limit returned.

        Returns:
            RateLimit | None: ``rate_limit``.
        """
        return self.rate_limit

    def _throttle_key(self) -> str | None:
        """
        This method returns the key the default throttle shares its history under.

        Called once by the constructor, after the key is resolved. Override
        when clients of one host must not share a budget, such as callers
        with a key and callers without one.

        Returns:
            str | None: ``throttle_key``, else the base URL's host.
        """
        return self.throttle_key or urlsplit(self.base_url).hostname

    def _rate_limits(self) -> Mapping[str, RateLimit | EndpointLimit]:
        """
        This method returns the limits of single endpoints, by name.

        Called once by the constructor, after the key is resolved and the
        default throttle is built. Override when the table depends on the
        instance, such as higher limits for callers with a key
        (``self._api_key`` is set) or a route given to the wrapper's
        constructor (set the attribute before calling ``super().__init__``).

        Returns:
            Mapping[str, RateLimit | EndpointLimit]: ``rate_limits``.
        """
        return self.rate_limits

    def _configure_rate_limits(self, options: Mapping[str, Any]) -> None:
        """
        This method resolves the ``rate_limits`` entries; their throttles are built later.

        Entry names that are URLs or paths are joined to the base URL here,
        once. Nothing is built, and ``_throttle_key`` is not called again,
        when there is no entry.

        Args:
            options (Mapping[str, Any]): The constructor's keyword options,
                for the caller's ``requests_per_second``.

        Raises:
            ValueError: If two entries share a throttle key but state
                different limits.
        """
        self._endpoint_rate: float | None = (
            options.get("requests_per_second") or self.default_rate
        )
        self._endpoints: dict[str, _Endpoint] = {}
        self._endpoint_order: list[tuple[str, str]] = []
        self._endpoint_throttles: dict[str, Throttle] = {}
        table = self._rate_limits()
        if not table:
            return
        stem = self._throttle_key()
        seen: dict[str, tuple[str, RateLimit]] = {}
        for name, value in table.items():
            entry = value if isinstance(value, EndpointLimit) else EndpointLimit(value)
            key = entry.key if entry.key is not None else _limit_key(name, stem)
            if key is not None:
                other, limit = seen.setdefault(key, (name, entry.limit))
                if dataclasses.replace(limit, source="") != dataclasses.replace(
                    entry.limit, source=""
                ):
                    msg = (
                        f"rate_limits entries {other!r} and {name!r} share the "
                        f"throttle key {key!r} but state different limits."
                    )
                    raise ValueError(msg)
            prefix = _match_form(self._url(name)) if entry.match else None
            self._endpoints[name] = _Endpoint(entry, key, prefix)
            if prefix is not None:
                self._endpoint_order.append((prefix, name))
        # Longest first; on a tie the entry declared first wins.
        self._endpoint_order.sort(key=lambda item: -len(item[0]))

    def _endpoint_for(self, path_or_url: str) -> str | None:
        """
        This method returns the ``rate_limits`` entry a request's URL falls under.

        The URL is joined to the base URL and compared without its query
        and fragment, case-insensitively. The longest entry that is a prefix
        of it ending at a boundary (the end, ``/``, ``?`` or ``#``) wins, so
        ``"price"`` does not match ``"prices"`` and ``"datasets/abc"``
        matches ``"datasets/abc/stream"``.

        Args:
            path_or_url (str): The request's path or URL.

        Returns:
            str | None: The entry's name, or ``None`` when none matches.
        """
        if not self._endpoint_order:
            return None
        url = _match_form(self._url(path_or_url))
        for prefix, name in self._endpoint_order:
            if url.startswith(prefix) and (
                len(url) == len(prefix) or url[len(prefix)] in "/?#"
            ):
                return name
        return None

    def _endpoint_spec(self, name: str) -> tuple[_Endpoint, float | None]:
        """
        This method returns a ``rate_limits`` entry and the rate its throttle keeps.

        Args:
            name (str): The entry's name.

        Returns:
            tuple[_Endpoint, float | None]: The entry, and the client's
            rate (``requests_per_second``, else ``default_rate``) when it is
            no faster than the entry's limit (``None``, the limit's own
            rate, otherwise).

        Raises:
            KeyError: If there is no entry of that name; the message lists
                the names there are.
        """
        spec = self._endpoints.get(name)
        if spec is None:
            known = ", ".join(repr(n) for n in self._endpoints) or "none"
            msg = f"No rate_limits entry named {name!r}; the entries are: {known}."
            raise KeyError(msg)
        rate = self._endpoint_rate
        if rate and 1.0 / rate >= spec.entry.limit.interval - 1e-9:
            return spec, rate
        return spec, None

    def _retry_options(self, policy: RetryPolicy) -> RetryPolicy:
        """
        This method applies the ``max_retries`` and ``retries`` options to a policy.

        Args:
            policy (RetryPolicy): The policy to start from.

        Returns:
            RetryPolicy: ``policy`` with the ``max_retries`` option as its
            count, and no retries at all with ``retries="session"`` or
            ``"adapter"``.
        """
        if self._max_retries_option is not None:
            policy = dataclasses.replace(policy, max_retries=self._max_retries_option)
        if self._sends_once:
            policy = dataclasses.replace(policy, max_retries=0)
        return policy

    def _retry_policy(self) -> RetryPolicy:
        """
        This method returns the retry rules of this instance.

        Called once by the constructor, after the key is resolved (and
        again for every request with ``live_retry_policy``). Override when
        the rules depend on the instance, such as a backoff given to the
        wrapper's constructor (set the attribute before calling
        ``super().__init__``). The ``max_retries`` and ``retries`` options
        are applied to what it returns, so they still win.

        Returns:
            RetryPolicy: ``retry_policy``, with the ``max_retries`` and
            ``retries`` options applied.
        """
        return self._retry_options(self.retry_policy)

    def _retry_answer(self, resp: RespT, attempt: int) -> float | AnswerRetry | None:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method tells whether to retry an answer the status rules would return.

        Called by the retry loop with each answer while a retry is still
        allowed, before the status rules, with ``response_encoding`` set.
        Override for an API that reports throttling inside a 200 answer, for
        example. Return an :class:`~wrapkit.http.AnswerRetry` with
        ``restart=True`` to carry on after the wait as if ``_send`` were
        called again, and give the policy ``answer_retries`` to count these
        retries apart from ``max_retries``. With ``stream=True`` it must not
        read the body of an answer it lets through.

        Args:
            resp (RespT): The answer.
            attempt (int): The attempt that got it, starting at 1.

        Returns:
            float | AnswerRetry | None: Seconds to wait before retrying (or
            an :class:`~wrapkit.http.AnswerRetry`), or ``None`` (the
            default) to leave the answer to the status rules.
        """
        del resp, attempt  # no answer is retried beyond the policy's statuses
        return None

    def _retry_error(self, exc: BaseException, attempt: int) -> bool:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method tells whether to retry a transport error the policy's types would retry.

        Called by the retry loop once ``_policy``'s ``transport_errors`` and
        ``transport_exclude`` say "retry" and a retry is left. Override to
        decide by the error itself, or by the attempt. ``exc`` is the HTTP
        library's error, whose message may quote the URL and the key: mask
        it with :meth:`_mask` before logging it.

        Args:
            exc (BaseException): The transport error.
            attempt (int): The attempt that raised it, starting at 1.

        Returns:
            bool: ``True`` (the default) to retry; ``False`` to raise it at
            once (through ``_transport_error``).
        """
        del exc, attempt  # the policy's types decide by default
        return True

    def _on_retry(self, event: RetryEvent) -> None:
        """
        This method reports a retry before its wait.

        Override to log the retry in the wrapper's own words. The event's
        ``label`` and ``reason`` hold no secret; mask anything else taken
        from it (an error message may quote the URL) with :meth:`_mask`.

        Args:
            event (RetryEvent): The retry.
        """
        # The line request_with_retries logs when it has no on_retry.
        self.logger.warning(
            "Retrying %s %s in %.1fs (attempt %d/%d): %s",
            event.method,
            event.label,
            event.wait,
            event.attempt,
            event.attempts,
            event.reason,
        )

    def _on_give_up(self, event: GiveUpEvent) -> None:
        """
        This method reports a ``Retry-After`` too long to wait out.

        Called instead of retrying when the server asks for a longer wait
        than ``_policy.max_retry_after``; the answer then goes to ``_check``.
        With ``give_up_on_last`` set, also called with ``event.last`` set when
        such an answer comes on the last attempt (not retried anyway); the
        default logs nothing then. Override to word the warning differently
        (or to note the give-up for ``_check``).

        Args:
            event (GiveUpEvent): The header, the seconds read from it, the
                policy's limit and whether it was the last attempt.
        """
        if event.last:
            return  # no retry was left: request_with_retries is silent too
        # The line request_with_retries logs when it has no on_give_up.
        self.logger.warning(
            "%s: server asks to retry after %ss, longer than the retry policy "
            "allows; not retrying",
            event.label,
            event.retry_after,
        )

    def _on_answer(self, resp: RespT, attempt: int) -> None:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method sees every answer from the network, retried ones included.

        Called by the retry loop with each answer and the attempt that got
        it, before the retry decision, with ``response_encoding`` set. Not
        called for a cache hit or a transport error. Override to meter
        usage on every attempt, say. With ``stream=True`` it must not read
        the body.

        Args:
            resp (RespT): The answer.
            attempt (int): The attempt that got it, starting at 1.
        """
        del resp, attempt  # nothing to do by default

    def _describe_answer(self, resp: RespT, label: str, seconds: float) -> str | None:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method returns the DEBUG line logged for an answer from the network.

        Called by the retry loop with each answer, retried ones included,
        before ``_on_answer``, with ``response_encoding`` set; not for a
        cache hit or a transport error. Override to say more about the
        answer (its size in bytes, say) or return ``None`` to log no line.
        With ``stream=True`` it must not read the body.

        Args:
            resp (RespT): The answer.
            label (str): Secret-free name of the request.
            seconds (float): Seconds the attempt took.

        Returns:
            str | None: ``HTTP <status> for <label> in <seconds>s``, the
            seconds to two decimals, by default.
        """
        return f"HTTP {resp.status_code} for {label} in {seconds:.2f}s"

    def _no_attempts(self, label: str) -> Exception | None:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method returns the error to raise when the policy allows no attempt at all.

        ``_send`` calls it for every request whose policy (``_policy``, or
        the ``retry_policy`` given to ``_send``) has a negative
        ``max_retries``, before any throttle wait, cache read or request,
        and raises the error returned. Override for a wrapper that treats a
        negative retry count as "do not send".

        Args:
            label (str): Secret-free name of the request.

        Returns:
            Exception | None: The error to raise, or ``None`` (the default)
            to send the request once, without retries.
        """
        del label  # a negative count means one attempt by default
        return None

    def _policy_for(self, retry_policy: RetryPolicy | None, label: str) -> RetryPolicy:
        """
        This method returns the retry rules of one request, refusing it if they allow no attempt.

        Args:
            retry_policy (RetryPolicy | None): The request's own rules, to
                which the ``max_retries`` and ``retries`` options are
                applied; when ``None``, what ``_retry_policy`` returns now
                if ``live_retry_policy`` is set, else ``_policy``.
            label (str): Secret-free name of the request.

        Returns:
            RetryPolicy: The rules to retry with.

        Raises:
            Exception: The error ``_no_attempts`` returns, when the rules'
                ``max_retries`` is negative.
        """  # ruff: ignore[extraneous-docstring-exception] - raises what the hook returns
        if retry_policy is not None:
            policy = self._retry_options(retry_policy)
        elif self.live_retry_policy:
            policy = self._retry_options(self._retry_policy())
        else:
            policy = self._policy
        if policy.max_retries < 0:
            refused = self._no_attempts(label)
            if refused is not None:
                raise refused
        return policy

    def _mask(self, text: str) -> str:
        """
        This method returns ``text`` with every registered secret masked.

        The key, any value given to :meth:`_register_secret`, and the values
        of the ``key_params`` query parameters are replaced by ``***``, as in
        the client's log lines and errors. Use it on messages the wrapper
        builds itself.

        Args:
            text (str): Any text.

        Returns:
            str: The masked text.
        """
        return self._redact.redact(text)

    def _cause_chain(self, exc: BaseException) -> TransportCause | None:
        """
        This method returns what ``_send`` raises a transport error from.

        Args:
            exc (BaseException): The error the HTTP library raised.

        Returns:
            TransportCause | None: The masked copy of its causes when
            ``chain_transport_cause`` is set, else ``None``.
        """
        if not self.chain_transport_cause:
            return None
        return _masked_causes(exc, self._mask)

    def _register_secret(self, value: str | None) -> None:
        """
        This method masks another secret in the client's logs and errors, like the key.

        For a second credential, such as a client ID sent in a header next
        to the key. ``None`` and ``""`` are ignored; like the key, a value
        shorter than eight characters is not masked (see
        :meth:`~wrapkit.log.RedactFilter.register`).

        Args:
            value (str | None): The secret.
        """
        if value:
            self._redact.register(value)

    def _guard_session(self, session: object) -> None:
        """
        This method keeps the client's key and secrets on the origin when ``session`` follows a redirect.

        Args:
            session (object): The session the client sends through.
        """
        guard = _guard(session, self.logger)
        if guard is not None:
            guard.add(self._redact, self.key_header, self.key_params)

    def _secret_free(
        self, content: bytes, headers: Mapping[str, str]
    ) -> tuple[bytes, dict[str, str], bool]:
        """
        This method masks the client's secrets in an answer about to be stored in a snapshot.

        A snapshot is meant to be published with a replication package, so an
        answer that quotes the key (an error message, or an API that echoes
        its request) is stored with each registered secret, as sent,
        percent-encoded or JSON-escaped, replaced by ``***``.

        Args:
            content (bytes): The answer's body.
            headers (Mapping[str, str]): The headers to store.

        Returns:
            tuple[bytes, dict[str, str], bool]: The body, the headers and
            whether anything was masked.
        """
        masked = mask_bytes(content, self._redact.secrets)
        kept = {name: self._mask(value) for name, value in headers.items()}
        changed = masked != content or kept != dict(headers)
        return masked, kept, changed

    def _key_header_for(self, path_or_url: str) -> str | None:
        """
        This method returns the header that carries the key on a request.

        Called by ``_send`` for every request sent (not for cache hits). By
        default the key goes only to the origin of ``base_url`` (its host and
        port, never from ``https`` down to ``http``), so a full URL on another
        host is requested without it; a client without a ``base_url`` sends
        it to every URL. Override to send the key only to some routes, under
        different header names on different routes, or to other hosts. An
        override decides alone: return ``super()._key_header_for(path_or_url)``
        to keep the origin check. The key is masked in logs and errors
        whatever header carries it.

        Args:
            path_or_url (str): The request's path or URL, as given to
                ``_send``.

        Returns:
            str | None: ``key_header``, or ``None`` (no key header) for a URL
            outside the origin of ``base_url``.
        """
        if self.key_header is None or not self.base_url:
            return self.key_header
        url = self._url(path_or_url)
        if not leaves_origin(self.base_url, url):
            return self.key_header
        if self._api_key is not None:
            self.logger.info(
                "Not sending %s to %s: it is not the origin of the base URL",
                self.key_header,
                _host(url),
            )
        return None

    def _headers(
        self,
        headers: Mapping[str, str] | None,
        current: str | bytes | None,
        path_or_url: str | None = None,
    ) -> dict[str, str] | None:
        """
        This method adds the client's own headers to a request's headers.

        The User-Agent is added unless the session has its own (and
        ``force_user_agent`` is false); the key is added under the header
        ``_key_header_for`` names (``key_header`` when ``path_or_url`` is
        ``None``) when both are set. A header of the request's own, in any
        case, wins over either.

        Args:
            headers (Mapping[str, str] | None): The request's own headers,
                which win.
            current (str | bytes | None): The session's ``User-Agent``.
            path_or_url (str | None): The request's path or URL.

        Returns:
            dict[str, str] | None: The headers to send, or ``None`` for none.
        """
        if isinstance(current, bytes):
            current = current.decode("latin-1")
        ours: dict[str, str] = {}
        if (
            self.force_user_agent
            or current is None
            or current.startswith(self._stock_agent)
        ):
            ours["User-Agent"] = self.user_agent
        name = (
            self.key_header
            if path_or_url is None
            else self._key_header_for(path_or_url)
        )
        if name and self._api_key is not None:
            ours[name] = self._api_key
        if not ours:
            return dict(headers) if headers is not None else None
        given = dict(headers or {})
        taken = {name.lower() for name in given}
        return {
            **{k: v for k, v in ours.items() if k.lower() not in taken},
            **given,
        }

    def _request_kwargs(
        self,
        params: Params | None,
        json_body: object,
        data: object,
        headers: Mapping[str, str] | None,
        current: str | bytes | None,
        path_or_url: str | None = None,
    ) -> dict[str, Any]:
        """
        This method returns the keyword arguments of a request; absent ones are left out.

        Args:
            params (Params | None): Query parameters.
            json_body (object): A JSON body.
            data (object): A form or raw body.
            headers (Mapping[str, str] | None): The request's own headers.
            current (str | bytes | None): The session's ``User-Agent``.
            path_or_url (str | None): The request's path or URL, which
                picks the key header.

        Returns:
            dict[str, Any]: ``params``, ``json``, ``data`` and ``headers``,
            those that are not ``None``.
        """
        kwargs = {
            k: v
            for k, v in (("params", params), ("json", json_body), ("data", data))
            if v is not None
        }
        sent = self._headers(headers, current, path_or_url)
        if sent is not None:
            kwargs["headers"] = sent
        return kwargs

    def _announce(
        self,
        method: str,
        label: str,
        pairs: list[tuple[str, Any]],
        body: object = None,
    ) -> None:
        """
        This method logs a request at DEBUG, without the key parameters.

        Called by ``_send`` before every request, cache hits included.
        Override to change the request line, for example to name the
        JSON-RPC method a body calls. Keep the key out of what you log.

        Args:
            method (str): The HTTP method, upper case.
            label (str): Secret-free name of the request (``log_label``,
                else ``label``, else the path).
            pairs (list[tuple[str, Any]]): Its query parameters.
            body (object): The JSON body, else the ``data`` body, else
                ``None``; not logged by default.
        """
        del body  # a body may be large or hold personal data
        shown = loggable([(k, str(v)) for k, v in pairs], self.key_params)
        self.logger.debug("%s %s %s", method, label, shown)

    def _cache_key(
        self,
        method: str,
        url: str,
        pairs: list[tuple[str, Any]],
        body: object,
    ) -> str:
        """
        This method returns the cache key of a request; it names the cache file and the snapshot entry.

        Called only when ``_send`` is asked to cache and the client has a
        cache, or when the client has a snapshot. Override to leave out what
        does not change the answer (a request id in the body, say). Return a
        safe file name (ASCII letters, digits, ``.``, ``_`` and ``-``), such
        as a SHA-256 hex digest, computed without the key.

        The headers are not passed. A request given its own ``Accept`` or
        ``Accept-Language`` (in the ``headers`` argument of ``_send``) is
        stored under a SHA-256 digest of what this method returns and those
        two headers, so the same request in two formats or languages has two
        entries. The headers of the session, the same for every request, are
        not part of any key.

        Args:
            method (str): The HTTP method, upper case.
            url (str): The URL, without parameters.
            pairs (list[tuple[str, Any]]): The query parameters.
            body (object): The JSON body, else the ``data`` body, else
                ``None``.

        Returns:
            str: For a GET, the key wrapkit 0.6 used (the URL and the
            parameters, see :func:`~wrapkit.cache.cache_key`; any body is
            ignored), so existing cache entries still hit. For any other
            method, a SHA-256 digest of the method, the URL, the sorted
            parameters and the body (bytes, text, or JSON with sorted keys;
            the key parameters are left out of the parameters and of a
            mapping body).

        Raises:
            ValueError: If the body is not bytes, str or JSON-serialisable.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by _body_signature
        if method == "GET":
            return cache_key(url, pairs, hidden=self.key_params)
        skip = set(self.key_params)
        signature = sorted((str(k), str(v)) for k, v in pairs if k not in skip)
        blob = json.dumps(
            [method, url, signature, _body_signature(body, skip)],
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cacheable(self, resp: RespT) -> bool:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method tells whether an answer may be cached.

        Called after ``_check`` passed, for requests that use the cache.
        Override to keep answers out of the cache that should be asked again
        next time, such as an empty or ``null`` result.

        Args:
            resp (RespT): The answer.

        Returns:
            bool: ``True``: every answer that passed ``_check`` is cached.
        """
        del resp  # every answer that passed _check is worth keeping
        return True

    def _prepare(
        self,
        method: str,
        path_or_url: str,
        params: Params | None,
        body: object,
        *,
        headers: Mapping[str, str] | None = None,
        label: str | None,
        log_label: str | None,
        cache: bool,
    ) -> _Prepared:
        """
        This method works out a request's URL, names and cache key, and logs it.

        The request line is left to the retry loop when
        ``announce_each_attempt`` is set.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters.
            body (object): The JSON body, else the ``data`` body.
            headers (Mapping[str, str] | None): The request's own headers.
            label (str | None): Name for retry and answer lines and errors.
            log_label (str | None): Name for the request line.
            cache (bool): Whether the request uses the cache.

        Returns:
            _Prepared: The request's particulars.
        """
        verb = method.upper()
        url = self._url(path_or_url)
        name = path_or_url if label is None else label
        pairs = _pairs(params)
        log_name = name if log_label is None else log_label
        if not self.announce_each_attempt:
            self._announce(verb, log_name, pairs, body)
        accept = _accept_headers(headers)
        key = (
            _key_with_accept(self._cache_key(verb, url, pairs, body), accept)
            if cache and self._cache is not None
            else None
        )
        return _Prepared(verb, url, name, pairs, key, log_name, body, accept)

    def _attempt_callbacks(
        self, prepared: _Prepared
    ) -> tuple[Callable[[RetryEvent], None], Callable[[int], None] | None]:
        """
        This method returns what the retry loop calls before each retry and each attempt.

        Args:
            prepared (_Prepared): The request.

        Returns:
            tuple[Callable[[RetryEvent], None], Callable[[int], None] | None]:
            ``on_retry``, which is ``_on_retry``, and ``before_attempt``: a
            call to ``_announce`` when ``announce_each_attempt`` is true,
            one after the retries of the ``announce_retry_kinds``, else
            ``None``.
        """
        if self.announce_each_attempt:
            return self._on_retry, lambda _: self._announce_prepared(prepared)
        kinds = self.announce_retry_kinds
        if not kinds:
            return self._on_retry, None
        again = _Reannouncer(kinds, self._on_retry, prepared, self._announce_prepared)
        return again.on_retry, again.before_attempt

    def _announce_prepared(self, prepared: _Prepared) -> None:
        """
        This method logs the request line of a prepared request.

        Args:
            prepared (_Prepared): The request.
        """
        self._announce(prepared.verb, prepared.log_name, prepared.pairs, prepared.body)

    def _cached(self, prepared: _Prepared) -> dict[str, Any] | None:
        """
        This method returns a fresh cached answer, if there is one.

        Args:
            prepared (_Prepared): The request.

        Returns:
            dict[str, Any] | None: The stored answer, or ``None``. An entry
            that is not an answer as ``_accept`` stores it (one a wrapper
            wrote in its own format under the same key, say) is a miss,
            logged at DEBUG; the next answer stored replaces it.
        """
        if self._cache is None or prepared.key is None:
            return None
        if self._snapshot is not None and self._snapshot.recording:
            # A recorded snapshot holds answers fetched in this run, with the
            # time they were fetched, not older cached ones.
            return None
        hit, payload = self._cache.get(prepared.url, prepared.pairs, key=prepared.key)
        if not hit or not isinstance(payload, dict):
            return None
        if not _is_stored_answer(payload):
            self.logger.debug(
                "Cache entry for %s is not a stored answer; treated as a miss",
                prepared.name,
            )
            return None
        if self.announce_each_attempt:
            self._announce_prepared(prepared)
        return payload

    def _accept(
        self, prepared: _Prepared, resp: RespT, *, streamed: bool = False
    ) -> None:
        """
        This method archives, checks, records and caches an answer from the network.

        A recording snapshot stores the answer before ``_check``, so a replay
        meets the same error answers and raises the same errors. An answer
        that cannot be written to the cache is returned all the same, with a
        warning.

        Args:
            prepared (_Prepared): The request.
            resp (RespT): The answer, with ``response_encoding`` set.
            streamed (bool): The body is still unread (``stream=True``). It is
                read only to archive it; otherwise such an answer is not
                recorded.
        """
        retrieved_at = utc_now()
        archived = self._snapshot is not None and self._snapshot.recording
        if archived:
            url = _without_params(str(resp.url), self.key_params)
            self._archive(prepared, resp, url, retrieved_at)
        self._check(resp, prepared.name)
        if archived or not streamed:
            parts = _answer_parts(resp)
            if parts is None:
                # A wrapper's test double may carry a status and nothing
                # else; it is answered as before, only not recorded.
                self.logger.debug("Answer for %s not recorded: no body", prepared.name)
            else:
                self._record(
                    prepared, resp.status_code, *parts, "network", retrieved_at
                )
        if self._cache is None or prepared.key is None or not self._cacheable(resp):
            return
        payload = {
            "status": resp.status_code,
            "headers": _kept_headers(resp.headers.items()),
            "content": base64.b64encode(resp.content).decode("ascii"),
            # The answer's URL can carry the key as a query parameter.
            "url": _without_params(str(resp.url), self.key_params),
            "retrieved_at": retrieved_at,
        }
        try:
            self._cache.put(prepared.url, prepared.pairs, payload, key=prepared.key)
        except OSError as exc:
            self.logger.warning(
                "The answer for %s could not be stored in the cache: %s",
                self._mask(prepared.name),
                self._masked_text(exc),
            )

    def _snapshot_key(self, prepared: _Prepared) -> str:
        """
        This method returns the key a request is archived under in a snapshot.

        Args:
            prepared (_Prepared): The request.

        Returns:
            str: The cache key, from ``_cache_key`` (without the API key) and
            the request's own ``Accept`` and ``Accept-Language``, so a
            request is archived under the name it is cached under.
        """
        if prepared.key is not None:
            return prepared.key
        return _key_with_accept(self._plain_key(prepared), prepared.accept)

    def _plain_key(self, prepared: _Prepared) -> str:
        """
        This method returns the key of a request without its ``Accept`` headers.

        Args:
            prepared (_Prepared): The request.

        Returns:
            str: What ``_cache_key`` returns, the name wrapkit up to 0.11.8
            stored every answer under.
        """
        return self._cache_key(
            prepared.verb, prepared.url, prepared.pairs, prepared.body
        )

    def _archive(
        self, prepared: _Prepared, resp: RespT, url: str, retrieved_at: str
    ) -> None:
        """
        This method stores an answer in the recording snapshot.

        Args:
            prepared (_Prepared): The request.
            resp (RespT): The answer; its body is read.
            url (str): The answer's URL without the key parameters.
            retrieved_at (str): When it arrived.
        """
        assert self._snapshot is not None  # ruff: ignore[assert] - only called while recording
        content, headers, masked = self._secret_free(
            resp.content, _kept_headers(resp.headers.items())
        )
        if masked:
            self.logger.warning(
                "The answer for %s quotes the API key or another secret: it is"
                " stored in the snapshot with the secret replaced by ***",
                self._mask(prepared.name),
            )
        request = self._retrieval(
            prepared,
            resp.status_code,
            resp.headers.items(),
            resp.content,
            "network",
            retrieved_at,
        )
        self._snapshot.put(
            self.distribution,
            self._snapshot_key(prepared),
            status=resp.status_code,
            headers=headers,
            url=self._mask(url),
            content=content,
            retrieved_at=retrieved_at,
            request={
                "method": request.method,
                "url": request.url,
                "params": [list(pair) for pair in request.params],
                "body_sha256": request.body_sha256,
                "label": self._mask(prepared.name),
                # Always there, empty for a request without them: an entry
                # that lacks it is from wrapkit 0.11.8 or earlier, which
                # _older_answer needs to know.
                "accept_headers": {
                    name: self._mask(value) for name, value in prepared.accept.items()
                },
            },
        )

    def _replayed(self, prepared: _Prepared) -> dict[str, Any] | None:
        """
        This method returns the archived answer to a request, when replaying a snapshot.

        Args:
            prepared (_Prepared): The request.

        Returns:
            dict[str, Any] | None: The answer in the form the cache stores,
            or ``None`` when the client is not replaying.

        Raises:
            SnapshotMiss: If the snapshot holds no answer to the request;
                nothing is sent.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by Snapshot.require
        if self._snapshot is None or not self._snapshot.replaying:
            return None
        key = self._snapshot_key(prepared)
        answer = None
        if prepared.accept:
            answer = self._snapshot.get(self.distribution, key)
            if answer is None:
                answer = self._older_answer(self._snapshot, prepared)
        if answer is None:
            answer = self._snapshot.require(self.distribution, key, prepared.name)
        if self.announce_each_attempt:
            self._announce_prepared(prepared)
        self.logger.debug("Replayed from snapshot: %s", prepared.name)
        return _stored_form(answer)

    def _older_answer(
        self, snapshot: Snapshot, prepared: _Prepared
    ) -> StoredAnswer | None:
        """
        This method looks for the answer to a request with ``Accept`` headers in an older snapshot.

        Up to wrapkit 0.11.8 the headers were not part of the key, so the
        answer is under the key of the request without them. An entry there
        that describes its ``accept_headers`` was written later, for a request
        that gave none: it is not the answer, which may differ in format.

        Args:
            snapshot (Snapshot): The snapshot being replayed.
            prepared (_Prepared): The request, with ``Accept`` headers.

        Returns:
            StoredAnswer | None: The answer, or ``None`` if there is none or
            it answers another request. The first one a client uses is
            logged at INFO.
        """
        answer = snapshot.get(self.distribution, self._plain_key(prepared))
        if answer is None or "accept_headers" in answer.request:
            return None
        if not self._told_older_snapshot:
            self._told_older_snapshot = True
            self.logger.info(
                "The snapshot's answer to %s was recorded before wrapkit told"
                " apart requests that differ only in Accept or Accept-Language."
                " If this code asks for one address in two formats or"
                " languages, record the snapshot again: it holds only one.",
                prepared.name,
            )
        return answer

    def _replay_or_cache(
        self, prepared: _Prepared
    ) -> tuple[dict[str, Any], Source] | None:
        """
        This method returns an answer that needs no request: replayed or cached.

        Args:
            prepared (_Prepared): The request.

        Returns:
            tuple[dict[str, Any], Source] | None: The answer in the form the
            cache stores and where it came from, or ``None`` to send the
            request.

        Raises:
            SnapshotMiss: If the client replays a snapshot that holds no
                answer to the request.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by _replayed
        replayed = self._replayed(prepared)
        if replayed is not None:
            return replayed, "snapshot"
        stored = self._cached(prepared)
        if stored is not None:
            return stored, "cache"
        return None

    def _settle(
        self,
        prepared: _Prepared,
        stored: Mapping[str, Any],
        source: Source,
        resp: RespT,
    ) -> RespT:
        """
        This method checks and records an answer rebuilt from a snapshot or the cache.

        A replayed answer goes through ``_check``, as it did when it was
        recorded; a cached one passed it before it was stored.

        Args:
            prepared (_Prepared): The request.
            stored (Mapping[str, Any]): The answer in the form the cache stores.
            source (Source): ``"snapshot"`` or ``"cache"``.
            resp (RespT): The answer rebuilt from ``stored``.

        Returns:
            RespT: ``resp``.
        """
        if source == "snapshot":
            self._check(resp, prepared.name)
        retrieved_at = stored.get("retrieved_at")
        if not isinstance(retrieved_at, str):
            retrieved_at = self._cache_time(prepared)
        self._record(
            prepared,
            resp.status_code,
            resp.headers.items(),
            resp.content,
            source,
            retrieved_at,
        )
        return resp

    def _cache_time(self, prepared: _Prepared) -> str | None:
        """
        This method returns when a cache entry written before wrapkit 0.10 was stored.

        Args:
            prepared (_Prepared): The request.

        Returns:
            str | None: The entry file's modification time, in the format of
            :func:`~wrapkit.provenance.utc_now`, or ``None`` if it cannot be
            read.
        """
        if self._cache is None:
            return None
        try:
            path = self._cache.path(prepared.url, prepared.pairs, key=prepared.key)
            if path is None:
                return None
            moment = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)
        except (OSError, ValueError):
            return None
        return moment.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _retrieval(
        self,
        prepared: _Prepared,
        status: int,
        headers: Iterable[tuple[str, str]],
        content: bytes,
        source: Source,
        retrieved_at: str | None,
    ) -> Retrieval:
        """
        This method builds the secret-free provenance record of an answer.

        Args:
            prepared (_Prepared): The request.
            status (int): The answer's status.
            headers (Iterable[tuple[str, str]]): The answer's headers.
            content (bytes): The answer's body.
            source (Source): Where the answer came from.
            retrieved_at (str | None): When it was fetched from the server;
                now when ``None``.

        Returns:
            Retrieval: The record; the key parameters are left out and every
            registered secret is masked.
        """
        client = f"{self.distribution} {_dist_version(self.distribution)}"
        common: dict[str, Any] = {
            "status": status,
            "headers": list(headers),
            "content": content,
            "hidden": self.key_params,
            "source": source,
            "client": client,
            "retrieved_at": retrieved_at,
            "mask": self._mask,
        }
        try:
            return retrieval(
                prepared.verb,
                prepared.url,
                prepared.pairs,
                body=prepared.body,
                **common,
            )
        except ValueError:
            # A body that cannot be hashed (a file object, say) is named by
            # its type rather than refusing the answer.
            body = f"<{type(prepared.body).__name__} body>"
            return retrieval(
                prepared.verb, prepared.url, prepared.pairs, body=body, **common
            )

    def _record(
        self,
        prepared: _Prepared,
        status: int,
        headers: Iterable[tuple[str, str]],
        content: bytes,
        source: Source,
        retrieved_at: str | None,
    ) -> None:
        """
        This method logs an answer in the client's recorder and in the session recorder.

        Args:
            prepared (_Prepared): The request.
            status (int): The answer's status.
            headers (Iterable[tuple[str, str]]): The answer's headers.
            content (bytes): The answer's body.
            source (Source): Where the answer came from.
            retrieved_at (str | None): When it was fetched from the server;
                now when ``None``.
        """
        item = self._retrieval(prepared, status, headers, content, source, retrieved_at)
        shared = session_recorder()
        shared.record(item)
        if self._recorder is not None and self._recorder is not shared:
            self._recorder.record(item)

    def _masked_text(self, exc: BaseException) -> str:
        """
        This method returns an error's message with the key masked.

        Args:
            exc (BaseException): The error, whose message may quote the URL.

        Returns:
            str: The redacted message.
        """
        return self._mask(str(exc))

    def _check(self, resp: RespT, label: str) -> None:
        """
        This method raises the error class for an error answer.

        Runs on every answer ``_send`` gets from the network. A subclass
        overrides it for its API: a 404 that means "no data", an error
        reported in a 200 answer, a bot challenge (:func:`is_challenge`).
        It must not read the body of a streamed answer unless the status
        is an error.

        Args:
            resp (RespT): The answer (``requests.Response`` for
                :class:`BaseClient`, ``httpx.Response`` for
                :class:`AsyncBaseClient`).
            label (str): Secret-free name of the request.

        Raises:
            Exception: ``error_class``, for a status of 400 or more, with
                :func:`error_text` as the message.
        """  # ruff: ignore[extraneous-docstring-exception] - raises the class's own `error_class`
        if resp.status_code >= _FIRST_ERROR_STATUS:
            detail = error_text(resp, redact=self._redact.redact)
            msg = f"HTTP {resp.status_code} for {label}: {detail}"
            raise self.error_class(self._redact.redact(msg))

    def _decode_json(self, resp: RespT, label: str) -> Any:  # ruff: ignore[any-type] - whatever the API answers
        """
        This method decodes a JSON answer.

        Args:
            resp (RespT): The answer.
            label (str): Secret-free name of the request.

        Returns:
            Any: The decoded JSON.

        Raises:
            Exception: ``error_class``, when the answer is not JSON or nests
                too deeply for Python's parser.
        """  # ruff: ignore[extraneous-docstring-exception] - raises the class's own `error_class`
        try:
            return resp.json()
        except (
            ValueError,
            RecursionError,
        ):  # RecursionError: JSON nested too deeply to parse
            # Masked before it is cut, so no part of a quoted key shows.
            shown = _squash(self._redact.redact(resp.text), 200)
            msg = f"Answer for {label} is not JSON: {shown}"
            raise self.error_class(self._redact.redact(msg)) from None


class BaseClient(_ClientCore[requests.Response]):
    """
    This class is the base class of a ``requests``-based wrapper client.

    Subclasses set the class attributes listed below and call :meth:`_send`.
    Use it as a context manager, or call :meth:`close`, to close a session the
    client created (a session passed in, or assigned to :attr:`session`, is
    left open).

    Hooks a subclass may override, each documented where it is defined:
    ``_check`` and ``_decode_json`` (reading answers), ``_cacheable`` and
    ``_cache_key`` (the cache), ``_announce`` (the request log line),
    ``_repr_fields`` (``repr``), ``_rate_limit``, ``_rate_limits``,
    ``_throttle_key`` and ``_throttle_for`` (the throttle), ``_retry_policy``,
    ``_retry_answer``, ``_retry_error``, ``_on_retry``, ``_on_give_up``,
    ``_on_answer``, ``_describe_answer``, ``_no_attempts`` and
    ``_attempt_guard`` (the retries), ``_transport_error`` (the error raised
    for a transport failure), ``_resolve_key`` and ``_key_header_for`` (the
    key), ``_user_agent`` (the User-Agent) and ``_adapter_throttle`` (the
    throttle of ``retries="adapter"``). Helpers it may call: ``_mask`` (mask
    the secrets in a text), ``_register_secret`` (mask one more secret) and
    ``_endpoint_throttle`` (the throttle of a ``rate_limits`` entry).

    With ``retries="adapter"`` the retries happen inside urllib3, as with
    ``"session"``, but the client sets them up: each request is sent once
    through ``_send``, and the constructor mounts an ``HTTPAdapter`` with a
    ``retry_class`` (a :class:`~wrapkit.http.ThrottledRetry`) on ``https://``
    and ``http://`` of **a session it creates**. That retry follows urllib3's
    own rules from ``adapter_retry_args`` when they are set, else the retry
    policy (``retry_methods``, ``adapter_raise_on_status``); either way every
    retry waits on ``_adapter_throttle()``, ``refused_statuses`` are never
    retried, and with ``throttle_redirects`` every redirect waits too. A
    session passed in, or assigned later through :attr:`session`, keeps its
    own adapters and retries untouched, unless ``caller_session`` is
    ``"gate"``: its retries then keep their settings but wait on the
    throttle (see :func:`~wrapkit.http.gate_session`).

    Attributes:
        distribution (str): Distribution name, for the version and the
            User-Agent product token.
        project_url (str): The project's URL, in the User-Agent.
        default_base_url (str): Root that relative paths are joined to.
        default_timeout (float): Per-request timeout in seconds.
        default_connect_timeout (float | None): Seconds allowed to connect;
            ``None`` applies ``default_timeout`` to the connection too.
        rate_limit (RateLimit | None): The provider's published limit; may
            be set per instance before ``super().__init__`` runs.
        default_rate (float | None): Requests a second when the caller gives
            none.
        throttle_key (str | None): Key shared by every throttle of the
            provider; the base URL's host when ``None``.
        rate_limits (Mapping[str, RateLimit | EndpointLimit]): Limits of
            single endpoints, by URL prefix, path or name.
        retry_policy (RetryPolicy): Retry rules.
        logger (logging.Logger): The package logger.
        error_class (type[Exception]): Raised for error answers.
        key_env (str | tuple[str, ...]): Environment variable(s) read for the
            key.
        key_params (tuple[str, ...]): Query parameters that carry the key.
        key_header (str | None): Header that carries the key.
        key_required (bool): Raise at construction when there is no key.
        missing_key_message (str): Message of the missing-key error.
        response_encoding (str | None): Encoding set on every answer.
        default_cache_ttl (float): Seconds a cached answer stays fresh.
        force_user_agent (bool): Send the client's User-Agent even through a
            session with its own.
        connect_timeout (float | None): Seconds allowed to connect, or
            ``None``; when set, ``(connect_timeout, timeout)`` is sent to
            ``requests``.
        announce_each_attempt (bool): Log the request line (``_announce``)
            before every attempt, retries included, rather than once per
            ``_send``.
        announce_retry_kinds (frozenset[RetryKind]): Log the request line
            again only before retries of these kinds.
        key_repr_name (str): Name of the key's ``set``/``unset`` field in
            ``repr``.
        chain_transport_cause (bool): Raise a transport error from a masked
            copy of its causes (:class:`TransportCause`) rather than
            ``from None``.
        session_user_agent (bool): Set the User-Agent in the headers of a
            session the client creates.
        live_retry_policy (bool): Build the retry rules with
            ``_retry_policy`` for each request rather than once.
        give_up_on_last (bool): Also call ``_on_give_up`` for a long
            ``Retry-After`` on the last attempt.
        session_headers (Mapping[str, str]): Headers set on a session the
            client creates.
        adapter_retry_args (Mapping[str, Any] | None): With
            ``retries="adapter"``, urllib3 ``Retry`` arguments the adapter's
            retry is built from (urllib3's own rules); ``None`` builds it
            from the retry policy.
        retry_methods (frozenset[str]): With ``retries="adapter"`` and no
            ``adapter_retry_args``, the methods retried.
        adapter_raise_on_status (bool): With ``retries="adapter"`` and no
            ``adapter_retry_args``, raise ``RetryError`` rather than return
            the last answer when retries run out.
        retry_class (type[ThrottledRetry]): With ``retries="adapter"``, the
            retry class mounted (or swapped in by ``caller_session``).
        refused_statuses (frozenset[int]): With ``retries="adapter"``,
            statuses never retried, even with a ``Retry-After``.
        throttle_redirects (bool): With ``retries="adapter"``, wait on the
            throttle before following each redirect.
        caller_session (Literal["leave", "gate"]): With
            ``retries="adapter"``, what happens to a session passed in or
            assigned: ``"leave"`` it as it is, or ``"gate"`` its retries.
        _policy (RetryPolicy): The retry rules in use. Stable: subclasses
            may read it, never assign it.
        _throttle (Throttle): The client's default throttle. Stable:
            subclasses may read it, never assign it.
        _cache (DiskCache | None): The disk cache, ``None`` when caching is
            off. Stable: subclasses may read it, never assign it.
    """

    _stock_agent: ClassVar[str] = "python-requests/"
    _retry_modes: ClassVar[tuple[str, ...]] = ("wrapkit", "session", "adapter")

    #: With ``retries="adapter"``: urllib3 ``Retry`` keyword arguments
    #: (``total``, ``backoff_factor``, ``status_forcelist``, ...) the
    #: adapter's retry is built from, with urllib3's own rules
    #: (:meth:`~wrapkit.http.ThrottledRetry.from_args`); the ``max_retries``
    #: option replaces their ``total``. ``None`` builds it from the retry
    #: policy (:meth:`~wrapkit.http.ThrottledRetry.from_policy`).
    adapter_retry_args: ClassVar[Mapping[str, Any] | None] = None
    #: With ``retries="adapter"`` and no ``adapter_retry_args``: the methods
    #: retried (urllib3's idempotent ones by default).
    retry_methods: ClassVar[frozenset[str]] = Retry.DEFAULT_ALLOWED_METHODS
    #: With ``retries="adapter"`` and no ``adapter_retry_args``: raise
    #: ``requests``' ``RetryError`` once retries run out, rather than return
    #: the last answer.
    adapter_raise_on_status: ClassVar[bool] = False
    #: With ``retries="adapter"``: the retry class mounted on the client's
    #: session (and swapped into a caller's with ``caller_session="gate"``).
    retry_class: ClassVar[type[ThrottledRetry]] = ThrottledRetry
    #: With ``retries="adapter"``: statuses never retried, even with a
    #: ``Retry-After``.
    refused_statuses: ClassVar[frozenset[int]] = frozenset()
    #: With ``retries="adapter"``: wait on the throttle before following each
    #: redirect (:class:`~wrapkit.http.RedirectGate`).
    throttle_redirects: ClassVar[bool] = False
    #: With ``retries="adapter"``: what happens to a session passed in or
    #: assigned through :attr:`session`. ``"leave"`` leaves it as it is;
    #: ``"gate"`` keeps its retry settings but makes its retries (and, with
    #: ``throttle_redirects``, its redirects) wait on the throttle and never
    #: retry ``refused_statuses`` (:func:`~wrapkit.http.gate_session`).
    caller_session: ClassVar[Literal["leave", "gate"]] = "leave"

    def __init__(self, **options: Unpack[ClientOptions]) -> None:
        """
        This method sets the client up; it performs no network access.

        Args:
            **options (Unpack[ClientOptions]): Keyword-only options:
                ``base_url`` (str, root for relative paths; ``default_base_url``
                by default), ``timeout`` (float, seconds),
                ``connect_timeout`` (float, seconds allowed to connect;
                ``default_connect_timeout`` when ``None``), ``session``
                (``requests.Session``; one the client owns when ``None``),
                ``requests_per_second`` (float, the caller's rate, at most
                the limit ``_rate_limit`` returns; ``default_rate`` when
                ``None`` or ``0``), ``max_retries`` (int), ``api_key`` (str;
                the ``key_env`` variables when ``None``; ``""`` means no
                key), ``throttle`` (a prebuilt
                :class:`~wrapkit.http.Throttle`, which replaces the rate
                options), ``cache_dir`` (directory of the cache; ``None``,
                the default, turns caching off), ``cache_ttl`` (float,
                seconds) and ``retries`` (``"wrapkit"``, the default,
                retries with :func:`~wrapkit.http.request_with_retries`;
                ``"session"`` sends each request once, for a session that
                retries by itself, such as
                :func:`~wrapkit.http.adapter_session`; ``"adapter"`` sends
                each request once too, and mounts a throttled urllib3 retry
                on a session the client creates, see the class docstring),
                ``recorder`` (a :class:`~wrapkit.provenance.Recorder` that
                logs every answer, which several clients may share; a new
                one when absent, none when ``None``) and ``snapshot`` (a
                :class:`~wrapkit.snapshot.Snapshot` to record answers to or
                replay them from; when absent, the one the
                ``WRAPKIT_SNAPSHOT`` and ``WRAPKIT_SNAPSHOT_DIR``
                environment variables name, if any; ``None`` for none).
                While a snapshot records, the cache is not read, so every
                answer is fetched in this run; while it replays, nothing is
                sent, the cache is not used and a request it does not hold
                raises :class:`~wrapkit.snapshot.SnapshotMiss`.

        Raises:
            TypeError: If an option is unknown.
            ValueError: If ``retries`` is invalid, ``requests_per_second``
                exceeds the limit (``RateLimitError``), or two
                ``rate_limits`` entries share a throttle key but state
                different limits.
            Exception: ``error_class``, from ``_require_key``, when
                ``key_required`` is set and there is no key.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by the helpers it calls
        self._configure(options, ClientOptions.__optional_keys__)
        session = options.get("session")
        self._owns_session = session is None
        self._session: requests.Session = (
            requests.Session() if session is None else session
        )
        self._guard_session(self._session)
        if session is None and self.session_headers:
            self._session.headers.update(self.session_headers)
        if self._owns_session and self.session_user_agent:
            self._session.headers["User-Agent"] = self.user_agent
        throttle = options.get("throttle")
        self._throttle: Throttle = (
            Throttle(
                options.get("requests_per_second") or self.default_rate,
                self.logger,
                limit=self._rate_limit(),
                key=self._throttle_key(),
            )
            if throttle is None
            else throttle
        )
        self._configure_rate_limits(options)
        if self.retries == "adapter":
            if self._owns_session:
                self._mount_adapter()
            else:
                self._gate_caller_session(self._session)

    def _adapter_throttle(self) -> Throttle:
        """
        This method returns the throttle urllib3's retries wait on with ``retries="adapter"``.

        Called by the constructor, after ``_throttle`` is built, and when a
        session is assigned with ``caller_session="gate"``. Override to give
        the retries another throttle. It must not rely on what a subclass
        sets after ``super().__init__`` returns, which is why it does not
        call ``_throttle_for``.

        Returns:
            Throttle: ``_throttle``.
        """
        return self._throttle

    def _mount_adapter(self) -> None:
        """This method mounts the throttled urllib3 retry of ``retries="adapter"`` on the session."""
        retry_args = self.adapter_retry_args
        if retry_args is not None and self._max_retries_option is not None:
            retry_args = {**retry_args, "total": self._max_retries_option}
        adapter_session(
            self._adapter_throttle(),
            self._adapter_policy,
            session=self._session,
            allowed_methods=self.retry_methods,
            retry_class=self.retry_class,
            retry_args=retry_args,
            refused=self.refused_statuses,
            raise_on_status=self.adapter_raise_on_status,
            throttle_redirects=self.throttle_redirects,
        )

    def _gate_caller_session(self, session: requests.Session) -> None:
        """
        This method gates a caller's session with ``caller_session="gate"``, and otherwise leaves it as it is.

        Args:
            session (requests.Session): A session passed in or assigned.
        """
        if self.caller_session == "gate":
            gate_session(
                session,
                self._adapter_throttle(),
                refused=self.refused_statuses,
                retry_class=self.retry_class,
                throttle_redirects=self.throttle_redirects,
            )

    @property
    def session(self) -> requests.Session:
        """
        This method returns the ``requests`` session the client sends through.

        Assigning a session makes the client send through it from then on.
        A session the client created is closed when replaced; one that was
        passed in or assigned is the caller's and is never closed by the
        client. Its own User-Agent is kept unless ``force_user_agent`` is
        set, as for a session passed to the constructor. With
        ``retries="adapter"`` its adapters are left as they are, unless
        ``caller_session`` is ``"gate"``.

        Returns:
            requests.Session: The session.
        """
        return self._session

    @session.setter
    def session(self, session: requests.Session) -> None:
        """
        This method makes the client send through ``session`` from now on.

        Args:
            session (requests.Session): The caller's session.
        """
        if session is self._session:
            return
        if self._owns_session:
            self._session.close()
        self._session = session
        self._owns_session = False
        self._guard_session(session)
        if self.retries == "adapter":
            self._gate_caller_session(session)

    def close(self) -> None:
        """This method closes the session if the client created it."""
        if self._owns_session:
            self._session.close()

    def __enter__(self) -> Self:
        """
        This method enters a ``with`` block.

        Returns:
            Self: The client.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """
        This method closes the client's own session on leaving a ``with`` block.

        Args:
            exc_type (type[BaseException] | None): The exception type, if any.
            exc (BaseException | None): The exception, if any.
            tb (TracebackType | None): Its traceback.
        """
        self.close()

    def _attempt_guard(self) -> contextlib.AbstractContextManager[object]:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method returns a context manager held around each attempt's send.

        Called by the retry loop before every attempt; the context is
        entered right around the send (after the throttle wait) and exited
        before any retry wait. Override to hold a process-wide lock or
        semaphore that caps the requests in flight without holding it
        through back-offs.

        Returns:
            contextlib.AbstractContextManager[object]: A no-op
            (``contextlib.nullcontext()``) by default.
        """
        return contextlib.nullcontext()

    def _throttle_for(self, path_or_url: str) -> Throttle:
        """
        This method returns the throttle a request waits on.

        Picks the ``rate_limits`` entry the URL falls under (the longest
        matching prefix, see ``rate_limits``). Override for limits a table
        cannot express, such as paths to normalise first; call
        :meth:`_endpoint_throttle` for a declared entry's throttle. A
        ``throttle`` passed to :meth:`_send` wins over it.

        Args:
            path_or_url (str): The request's path or URL, matched against
                ``rate_limits``.

        Returns:
            Throttle: The matching entry's throttle, else the client's.
        """
        name = self._endpoint_for(path_or_url)
        return self._throttle if name is None else self._endpoint_throttle(name)

    def _endpoint_throttle(self, name: str) -> Throttle:
        """
        This method returns the throttle of a ``rate_limits`` entry, built on first use.

        The throttle keeps the entry's limit under its key, at the client's
        rate (``requests_per_second``, else ``default_rate``) when that is no
        faster than the limit (the limit's own rate otherwise), and waits
        ``within`` the client's default throttle when the entry says so. It
        is built once per client.

        Args:
            name (str): The entry's name, as in ``rate_limits``.

        Returns:
            Throttle: The entry's throttle.

        Raises:
            KeyError: If there is no entry of that name.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by _endpoint_spec
        throttle = self._endpoint_throttles.get(name)
        if throttle is None:
            spec, rate = self._endpoint_spec(name)
            throttle = self._endpoint_throttles[name] = Throttle(
                rate,
                self.logger,
                limit=spec.entry.limit,
                key=spec.key,
                within=self._throttle if spec.entry.within else None,
            )
        return throttle

    def _send(  # ruff: ignore[too-many-parameters] - keyword-only request options
        self,
        method: str,
        path_or_url: str,
        *,
        params: Params | None = None,
        json: object = None,
        data: object = None,
        headers: Mapping[str, str] | None = None,
        label: str | None = None,
        cache: bool = False,
        stream: bool = False,
        throttle: Throttle | str | None = None,
        log_label: str | None = None,
        allow_redirects: bool | None = None,
        retry_policy: RetryPolicy | None = None,
        timeout: float | tuple[float, float] | None = None,
    ) -> requests.Response:
        """
        This method sends a request through the throttle, the retries and ``_check``.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters, the key included.
            json (object): A JSON body.
            data (object): A form or raw body.
            headers (Mapping[str, str] | None): Extra headers, which win over
                the User-Agent and the ``key_header`` the client adds. An
                ``Accept`` or ``Accept-Language`` given here is part of the
                key the answer is cached and archived under; one set on the
                session is not.
            label (str | None): Secret-free name of the request for retry
                and answer log lines and for errors; ``path_or_url`` when
                ``None``.
            cache (bool): Use the on-disk cache, if the client has one (any
                method; see ``_cache_key``). A hit is returned as stored,
                without a request or ``_check``; an answer is stored once
                ``_check`` passed, if ``_cacheable`` agrees.
            stream (bool): Passed to ``requests`` as ``stream=True``: the
                body is read when the caller reads it (``iter_content``).
                Close the answer when done. Cannot be combined with
                ``cache``.
            throttle (Throttle | str | None): The throttle this request waits
                on, instead of ``_throttle_for``'s, or the name of the
                ``rate_limits`` entry whose throttle it waits on.
            log_label (str | None): Secret-free name for the request log
                line; ``label`` when ``None``.
            allow_redirects (bool | None): Passed to ``requests`` as
                ``allow_redirects``; ``None`` leaves the session's default
                (follow redirects).
            retry_policy (RetryPolicy | None): The retry rules for this
                request only, instead of ``_policy``; the ``max_retries``
                and ``retries`` options are applied to it, as to what
                ``_retry_policy`` returns. A negative ``max_retries`` in it
                calls ``_no_attempts`` as one in ``_policy`` does.
            timeout (float | tuple[float, float] | None): The timeout of
                this request only: a ``(connect, read)`` pair, or seconds
                that replace ``timeout`` (``connect_timeout`` still
                applies).

        Returns:
            requests.Response: The answer, with ``response_encoding`` set.

        Raises:
            ValueError: If ``stream`` and ``cache`` are both true, or a body
                to cache is not bytes, str or JSON-serialisable.
            KeyError: If ``throttle`` names no ``rate_limits`` entry.
            SnapshotMiss: If the client replays a snapshot that holds no
                answer to the request; nothing is sent.
            Exception: The error ``_no_attempts`` returns, when the policy
                allows no attempt (a negative ``max_retries``, in ``_policy``
                or ``retry_policy``).
            Exception: ``error_class``, from ``_check``, for an error answer.
            requests.RequestException: A transport error, of the same type
                as the one ``requests`` raised, with the key masked in its
                message, a ``request`` holding only the method and the
                masked URL, and no ``response``, raised ``from None``: the
                original error (whose message quotes the URL, key included)
                is neither its cause nor its context, so it never reaches a
                traceback. With ``chain_transport_cause`` it is raised from a
                masked copy of the original's causes instead
                (:class:`TransportCause`). A subclass may raise another
                error instead (``_transport_error``).
        """  # ruff: ignore[extraneous-docstring-exception] - raised as a masked copy
        if stream and cache:
            msg = "stream=True cannot be combined with cache=True."
            raise ValueError(msg)
        if isinstance(throttle, str):
            throttle = self._endpoint_throttle(throttle)
        policy = self._policy_for(retry_policy, path_or_url if label is None else label)
        prepared = self._prepare(
            method,
            path_or_url,
            params,
            json if json is not None else data,
            headers=headers,
            label=label,
            log_label=log_label,
            cache=cache,
        )
        found = self._replay_or_cache(prepared)
        if found is not None:
            stored, source = found
            rebuilt = self._encoded(_requests_response(stored))
            return self._settle(prepared, stored, source, rebuilt)
        kwargs = self._request_kwargs(
            params,
            json,
            data,
            headers,
            self._session.headers.get("User-Agent"),
            path_or_url,
        )
        if stream:
            kwargs["stream"] = True
        if allow_redirects is not None:
            kwargs["allow_redirects"] = allow_redirects
        on_retry, before_attempt = self._attempt_callbacks(prepared)
        try:
            with _following(follows=allow_redirects is not False):
                resp = request_with_retries(
                    self._session,
                    prepared.verb,
                    prepared.url,
                    policy=policy,
                    throttle=(
                        throttle
                        if throttle is not None
                        else self._throttle_for(path_or_url)
                    ),
                    logger=self.logger,
                    label=prepared.name,
                    retry_answer=lambda r, n: self._retry_answer(self._encoded(r), n),
                    on_retry=on_retry,
                    on_answer=lambda r, n: self._on_answer(self._encoded(r), n),
                    on_give_up=self._on_give_up,
                    give_up_on_last=self.give_up_on_last,
                    before_attempt=before_attempt,
                    attempt_guard=self._attempt_guard,
                    describe_answer=lambda r, name, s: self._describe_answer(
                        self._encoded(r), name, s
                    ),
                    retry_error=self._retry_error,
                    timeout=self._request_timeout(timeout),
                    **kwargs,
                )
        except requests.RequestException as exc:
            error = self._transport_error(exc, prepared.name)
            cause = self._cause_chain(exc)
        else:
            self._accept(prepared, self._encoded(resp), streamed=stream)
            return resp
        # Raised once the handler is left, so the original (whose message
        # may quote the key) is not kept as the error's __context__ either.
        raise error from cause

    def _encoded(self, resp: requests.Response) -> requests.Response:
        """
        This method sets ``response_encoding`` on an answer, if the class has one.

        Args:
            resp (requests.Response): The answer.

        Returns:
            requests.Response: The same answer.
        """
        if self.response_encoding:
            resp.encoding = self.response_encoding
        return resp

    def _transport_error(self, exc: BaseException, label: str) -> BaseException:
        """
        This method returns the error ``_send`` raises for a transport failure.

        Called once retries are used up (or at once for an error not worth
        retrying), with the error ``requests`` raised, whose message may
        quote the URL and the key. ``_send`` raises what it returns
        ``from None``, so the original never reaches a traceback (or, with
        ``chain_transport_cause``, from a masked copy of its causes). Override
        to raise the wrapper's own error instead, building its message with
        :meth:`_mask`.

        Args:
            exc (BaseException): The error ``requests`` raised.
            label (str): Secret-free name of the request.

        Returns:
            BaseException: A copy of ``exc`` of the same type with the
            secrets masked in its message (a plain
            ``requests.RequestException`` when the type cannot be rebuilt
            from a message, or ``exc`` is not a ``requests`` error). Its
            ``request`` keeps only the method and the masked URL (``None``
            when ``exc`` had none), and it has no ``response``.
        """
        del label  # the default keeps the library's own message
        if isinstance(exc, requests.RequestException):
            return self._masked(exc)
        return requests.RequestException(self._mask(str(exc)))

    def _masked(self, exc: requests.RequestException) -> requests.RequestException:
        """
        This method copies a transport error with the key masked in its message.

        The copy's ``request`` holds only the method and the masked URL (the
        original's headers and body may carry the key), and it has no
        ``response``, whose ``request`` would carry them too.

        Args:
            exc (requests.RequestException): The error.

        Returns:
            requests.RequestException: An error of the same type (or a plain
            ``RequestException`` when the type cannot be rebuilt from a
            message).
        """
        text = self._masked_text(exc)
        request = self._masked_request(exc.request)
        try:
            return type(exc)(text, request=request)
        except TypeError:
            return requests.RequestException(text, request=request)

    def _masked_request(
        self, request: requests.PreparedRequest | requests.Request | None
    ) -> requests.PreparedRequest | None:
        """
        This method copies a request's method and URL, with the key masked in the URL.

        Args:
            request (requests.PreparedRequest | requests.Request | None): The
                request of a transport error.

        Returns:
            requests.PreparedRequest | None: A request with no headers and no
            body, or ``None`` when there was none.
        """
        if request is None:
            return None
        copy = requests.PreparedRequest()
        copy.method = request.method
        copy.url = self._mask(str(request.url or ""))
        return copy


def _answer_parts(resp: object) -> tuple[list[tuple[str, str]], bytes] | None:
    """
    This function returns an answer's headers and body, if it has them.

    Args:
        resp (object): An answer, or a wrapper's test double of one.

    Returns:
        tuple[list[tuple[str, str]], bytes] | None: The header pairs and the
        body, or ``None`` when the answer has no headers mapping or no
        ``bytes`` body.
    """
    headers = getattr(resp, "headers", None)
    content = getattr(resp, "content", None)
    if not isinstance(headers, Mapping) or not isinstance(content, (bytes, bytearray)):
        return None
    return [(str(k), str(v)) for k, v in headers.items()], bytes(content)


def _stored_form(answer: StoredAnswer) -> dict[str, Any]:
    """
    This function puts an answer from a snapshot in the form the cache stores.

    Args:
        answer (StoredAnswer): The archived answer.

    Returns:
        dict[str, Any]: ``status``, ``headers``, ``url``, base64
        ``content`` and ``retrieved_at``, as ``_ClientCore._accept`` caches
        an answer.
    """
    return {
        "status": answer.status,
        "headers": dict(answer.headers),
        "url": answer.url,
        "content": base64.b64encode(answer.content).decode("ascii"),
        "retrieved_at": answer.retrieved_at,
    }


def _requests_response(stored: Mapping[str, Any]) -> requests.Response:
    """
    This function rebuilds a ``requests`` answer from the cache.

    Args:
        stored (Mapping[str, Any]): What ``_ClientCore._accept`` saved.

    Returns:
        requests.Response: The answer, without the ``Set-Cookie`` headers an
        entry written by wrapkit 0.6 may hold.
    """
    resp = requests.Response()
    resp.status_code = int(stored["status"])
    resp.headers = CaseInsensitiveDict(_kept_headers(stored["headers"].items()))
    resp.url = str(stored["url"])
    resp.raw = io.BytesIO(base64.b64decode(stored["content"]))
    return resp


class AsyncBaseClient(_ClientCore[httpx.Response]):
    """
    This class is the base class of an ``httpx``-based async wrapper client.

    The async twin of :class:`BaseClient`, with the same class attributes,
    hooks and options: it sends through an ``httpx.AsyncClient`` (one it
    creates follows redirects, as ``requests`` does), waits on an
    :class:`~wrapkit.http.AsyncThrottle` and retries with
    :func:`~wrapkit.http.arequest_with_retries`. Its ``_send`` has no
    ``stream`` option. Use it with ``async with``, or await :meth:`aclose`.
    With ``connect_timeout`` set, the timeout is sent as
    ``httpx.Timeout(timeout, connect=connect_timeout)``.

    Attributes:
        _policy (RetryPolicy): The retry rules in use. Stable: subclasses
            may read it, never assign it.
        _throttle (AsyncThrottle): The client's default throttle. Stable:
            subclasses may read it, never assign it.
        _cache (DiskCache | None): The disk cache, ``None`` when caching is
            off. Stable: subclasses may read it, never assign it.
    """

    _stock_agent: ClassVar[str] = "python-httpx/"

    def __init__(self, **options: Unpack[AsyncClientOptions]) -> None:
        """
        This method sets the client up; it performs no network access.

        Args:
            **options (Unpack[AsyncClientOptions]): As for
                :class:`BaseClient`, with ``session`` an
                ``httpx.AsyncClient`` and ``throttle`` an
                :class:`~wrapkit.http.AsyncThrottle`.

        Raises:
            TypeError: If an option is unknown.
            ValueError: If ``retries`` is invalid (``"adapter"`` included:
                it needs a ``requests`` session), ``requests_per_second``
                exceeds the limit, or two ``rate_limits`` entries share a
                throttle key but state different limits.
            Exception: ``error_class``, from ``_require_key``, when
                ``key_required`` is set and there is no key.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by the helpers it calls
        self._configure(options, AsyncClientOptions.__optional_keys__)
        session = options.get("session")
        self._owns_session = session is None
        self._session: httpx.AsyncClient = (
            httpx.AsyncClient(follow_redirects=True) if session is None else session
        )
        self._guard_session(self._session)
        if session is None and self.session_headers:
            self._session.headers.update(self.session_headers)
        if self._owns_session and self.session_user_agent:
            self._session.headers["User-Agent"] = self.user_agent
        throttle = options.get("throttle")
        self._throttle: AsyncThrottle = (
            AsyncThrottle(
                options.get("requests_per_second") or self.default_rate,
                self.logger,
                limit=self._rate_limit(),
                key=self._throttle_key(),
            )
            if throttle is None
            else throttle
        )
        self._configure_rate_limits(options)

    @property
    def session(self) -> httpx.AsyncClient:
        """
        This method returns the ``httpx`` client the client sends through.

        Assigning an ``httpx.AsyncClient`` makes the client send through it
        from then on; it is the caller's and is never closed by the client.
        Its own User-Agent is kept unless ``force_user_agent`` is set.
        Closing the ``httpx`` client this client created takes an ``await``,
        which a setter cannot do, so replacing it while it is still open
        raises ``RuntimeError``: ``await client.aclose()`` first, or pass the
        ``session`` option to the constructor instead.

        Returns:
            httpx.AsyncClient: The client.
        """
        return self._session

    @session.setter
    def session(self, session: httpx.AsyncClient) -> None:
        """
        This method makes the client send through ``session`` from now on.

        Args:
            session (httpx.AsyncClient): The caller's ``httpx`` client.

        Raises:
            RuntimeError: If the ``httpx`` client this client created is
                still open.
        """
        if session is self._session:
            return
        if self._owns_session and not self._session.is_closed:
            msg = (
                f"{type(self).__name__} would drop the httpx client it created "
                "unclosed: await aclose() before assigning a session."
            )
            raise RuntimeError(msg)
        self._session = session
        self._owns_session = False
        self._guard_session(session)

    async def aclose(self) -> None:
        """This method closes the ``httpx`` client if this client created it."""
        if self._owns_session:
            await self._session.aclose()

    async def __aenter__(self) -> Self:
        """
        This method enters an ``async with`` block.

        Returns:
            Self: The client.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """
        This method closes the client's own ``httpx`` client on leaving the block.

        Args:
            exc_type (type[BaseException] | None): The exception type, if any.
            exc (BaseException | None): The exception, if any.
            tb (TracebackType | None): Its traceback.
        """
        await self.aclose()

    def _attempt_guard(self) -> contextlib.AbstractAsyncContextManager[object]:  # ruff: ignore[unused-self] - a hook subclasses override
        """
        This method returns an async context manager held around each attempt's send.

        As for :meth:`BaseClient._attempt_guard`, entered with
        ``async with`` (an ``asyncio.Semaphore``, say).

        Returns:
            contextlib.AbstractAsyncContextManager[object]: A no-op
            (``contextlib.nullcontext()``) by default.
        """
        return contextlib.nullcontext()

    def _throttle_for(self, path_or_url: str) -> AsyncThrottle:
        """
        This method returns the throttle a request waits on.

        As for :meth:`BaseClient._throttle_for`: the matching ``rate_limits``
        entry's throttle, else the client's; a ``throttle`` passed to
        :meth:`_send` wins over it.

        Args:
            path_or_url (str): The request's path or URL.

        Returns:
            AsyncThrottle: The matching entry's throttle, else the client's.
        """
        name = self._endpoint_for(path_or_url)
        return self._throttle if name is None else self._endpoint_throttle(name)

    def _endpoint_throttle(self, name: str) -> AsyncThrottle:
        """
        This method returns the throttle of a ``rate_limits`` entry, built on first use.

        As for :meth:`BaseClient._endpoint_throttle`, an
        :class:`~wrapkit.http.AsyncThrottle`.

        Args:
            name (str): The entry's name, as in ``rate_limits``.

        Returns:
            AsyncThrottle: The entry's throttle.

        Raises:
            KeyError: If there is no entry of that name.
        """  # ruff: ignore[extraneous-docstring-exception] - raised by _endpoint_spec
        throttle = self._endpoint_throttles.get(name)
        if not isinstance(throttle, AsyncThrottle):  # not built yet
            spec, rate = self._endpoint_spec(name)
            throttle = self._endpoint_throttles[name] = AsyncThrottle(
                rate,
                self.logger,
                limit=spec.entry.limit,
                key=spec.key,
                within=self._throttle if spec.entry.within else None,
            )
        return throttle

    async def _send(  # ruff: ignore[too-many-parameters] - keyword-only request options
        self,
        method: str,
        path_or_url: str,
        *,
        params: Params | None = None,
        json: object = None,
        data: object = None,
        headers: Mapping[str, str] | None = None,
        label: str | None = None,
        cache: bool = False,
        throttle: AsyncThrottle | str | None = None,
        log_label: str | None = None,
        allow_redirects: bool | None = None,
        retry_policy: RetryPolicy | None = None,
        timeout: float | tuple[float, float] | None = None,  # ruff: ignore[async-function-with-timeout] - passed to httpx for this request, not a deadline on the coroutine
    ) -> httpx.Response:
        """
        This method sends a request through the throttle, the retries and ``_check``.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters, the key included.
            json (object): A JSON body.
            data (object): A form body.
            headers (Mapping[str, str] | None): Extra headers, which win. An
                ``Accept`` or ``Accept-Language`` given here is part of the
                key the answer is cached and archived under; one set on the
                session is not.
            label (str | None): Secret-free name of the request;
                ``path_or_url`` when ``None``.
            cache (bool): Use the on-disk cache, if any (any method).
            throttle (AsyncThrottle | str | None): The throttle this request
                waits on, instead of ``_throttle_for``'s, or the name of the
                ``rate_limits`` entry whose throttle it waits on.
            log_label (str | None): Secret-free name for the request log
                line; ``label`` when ``None``.
            allow_redirects (bool | None): Passed to ``httpx`` as
                ``follow_redirects`` for this request; ``None`` leaves the
                ``httpx`` client's own setting.
            retry_policy (RetryPolicy | None): The retry rules for this
                request only, instead of ``_policy``; the ``max_retries``
                and ``retries`` options are applied to it, as to what
                ``_retry_policy`` returns. A negative ``max_retries`` in it
                calls ``_no_attempts`` as one in ``_policy`` does.
            timeout (float | tuple[float, float] | None): The timeout of
                this request only: a ``(connect, read)`` pair, sent as
                ``httpx.Timeout(read, connect=connect)``, or seconds that
                replace ``timeout`` (``connect_timeout`` still applies).

        Returns:
            httpx.Response: The answer, with ``response_encoding`` set.

        Raises:
            ValueError: If a body to cache is not bytes, str or
                JSON-serialisable.
            KeyError: If ``throttle`` names no ``rate_limits`` entry.
            SnapshotMiss: If the client replays a snapshot that holds no
                answer to the request; nothing is sent.
            Exception: The error ``_no_attempts`` returns, when the policy
                allows no attempt (a negative ``max_retries``, in ``_policy``
                or ``retry_policy``).
            Exception: ``error_class``, from ``_check``, for an error answer.
            httpx.HTTPError: A transport error, of the same type as the one
                ``httpx`` raised, with the key masked in its message and no
                ``request``, raised ``from None``, so the original (neither
                its cause nor its context) never reaches a traceback (with
                ``chain_transport_cause``, from a masked copy of its
                causes). A subclass may raise another error instead
                (``_transport_error``).
        """  # ruff: ignore[extraneous-docstring-exception] - raised as a masked copy
        if isinstance(throttle, str):
            throttle = self._endpoint_throttle(throttle)
        policy = self._policy_for(retry_policy, path_or_url if label is None else label)
        prepared = self._prepare(
            method,
            path_or_url,
            params,
            json if json is not None else data,
            headers=headers,
            label=label,
            log_label=log_label,
            cache=cache,
        )
        found = self._replay_or_cache(prepared)
        if found is not None:
            stored, source = found
            rebuilt = self._encoded(_httpx_response(stored, prepared.verb))
            return self._settle(prepared, stored, source, rebuilt)
        kwargs = self._request_kwargs(
            params,
            json,
            data,
            headers,
            self._session.headers.get("User-Agent"),
            path_or_url,
        )
        if allow_redirects is not None:
            kwargs["follow_redirects"] = allow_redirects
        on_retry, before_attempt = self._attempt_callbacks(prepared)
        follows = getattr(self._session, "follow_redirects", True)
        if allow_redirects is not None:
            follows = allow_redirects
        try:
            with _following(follows=follows):
                resp = await arequest_with_retries(
                    self._session,
                    prepared.verb,
                    prepared.url,
                    policy=policy,
                    throttle=(
                        throttle
                        if throttle is not None
                        else self._throttle_for(path_or_url)
                    ),
                    logger=self.logger,
                    label=prepared.name,
                    retry_answer=lambda r, n: self._retry_answer(self._encoded(r), n),
                    on_retry=on_retry,
                    on_answer=lambda r, n: self._on_answer(self._encoded(r), n),
                    on_give_up=self._on_give_up,
                    give_up_on_last=self.give_up_on_last,
                    before_attempt=before_attempt,
                    attempt_guard=self._attempt_guard,
                    describe_answer=lambda r, name, s: self._describe_answer(
                        self._encoded(r), name, s
                    ),
                    retry_error=self._retry_error,
                    timeout=self._httpx_timeout(timeout),
                    **kwargs,
                )
        except httpx.HTTPError as exc:
            error = self._transport_error(exc, prepared.name)
            cause = self._cause_chain(exc)
        else:
            self._accept(prepared, self._encoded(resp))
            return resp
        # Raised once the handler is left, so the original (whose message
        # may quote the key) is not kept as the error's __context__ either.
        raise error from cause

    def _httpx_timeout(
        self, timeout: float | tuple[float, float] | None = None
    ) -> float | httpx.Timeout:
        """
        This method returns a timeout in the form ``httpx`` takes.

        Args:
            timeout (float | tuple[float, float] | None): The timeout given
                to ``_send``, as for ``_request_timeout``.

        Returns:
            float | httpx.Timeout: Seconds as they are, or for a ``(connect,
            read)`` pair ``httpx.Timeout(read, connect=connect)`` (``read``
            also bounds writes and the wait for a connection pool slot).
        """
        value = self._request_timeout(timeout)
        if isinstance(value, tuple):
            connect, read = value
            return httpx.Timeout(read, connect=connect)
        return value

    def _encoded(self, resp: httpx.Response) -> httpx.Response:
        """
        This method sets ``response_encoding`` on an answer, if the class has one.

        An answer that already has it is left alone: ``httpx`` refuses to
        change the encoding once the text was read (by ``_retry_answer``,
        say).

        Args:
            resp (httpx.Response): The answer.

        Returns:
            httpx.Response: The same answer.
        """
        if self.response_encoding and resp.encoding != self.response_encoding:
            resp.encoding = self.response_encoding
        return resp

    def _transport_error(self, exc: BaseException, label: str) -> BaseException:
        """
        This method returns the error ``_send`` raises for a transport failure.

        As for :meth:`BaseClient._transport_error`, with the error ``httpx``
        raised, except that the copy has no ``request`` at all (reading it
        raises ``httpx``'s ``RuntimeError``), where the ``requests`` copy
        keeps one with the method and the masked URL.

        Args:
            exc (BaseException): The error ``httpx`` raised.
            label (str): Secret-free name of the request.

        Returns:
            BaseException: A copy of ``exc`` of the same type with the
            secrets masked in its message and no ``request`` (a plain
            ``httpx.HTTPError`` when the type cannot be rebuilt from a
            message, or ``exc`` is not an ``httpx`` error).
        """
        del label  # the default keeps the library's own message
        if isinstance(exc, httpx.HTTPError):
            return self._masked(exc)
        return httpx.HTTPError(self._mask(str(exc)))

    def _masked(self, exc: httpx.HTTPError) -> httpx.HTTPError:
        """
        This method copies a transport error with the key masked in its message.

        Unlike :meth:`BaseClient._masked`, the copy is built from the message
        alone: it has no ``request`` (reading it raises ``httpx``'s
        ``RuntimeError``), so the original's URL, headers and body are not
        kept.

        Args:
            exc (httpx.HTTPError): The error.

        Returns:
            httpx.HTTPError: An error of the same type, or a plain
            ``httpx.HTTPError`` when the type cannot be rebuilt from a
            message.
        """
        text = self._masked_text(exc)
        try:
            return type(exc)(text)
        except TypeError:
            return httpx.HTTPError(text)


def _httpx_response(stored: Mapping[str, Any], method: str) -> httpx.Response:
    """
    This function rebuilds an ``httpx`` answer from the cache.

    Args:
        stored (Mapping[str, Any]): What ``_ClientCore._accept`` saved.
        method (str): The request's method, for the answer's ``request``.

    Returns:
        httpx.Response: The answer, without the ``Set-Cookie`` headers an
        entry written by wrapkit 0.6 may hold, and without the headers that
        describe the bytes as sent (``Content-Encoding``,
        ``Transfer-Encoding`` and ``Content-Length``): the stored body is
        already decompressed, and ``httpx`` would decompress it again.
        ``httpx`` sets ``Content-Length`` to the size of the stored body, and
        leaves it out when that is empty. An answer to HEAD keeps its own, the
        size of the body a GET would get.
    """
    url = str(stored["url"])
    dropped = _TRANSFER_HEADERS - ({"content-length"} if method == "HEAD" else set())
    headers = _kept_headers(stored["headers"].items())
    return httpx.Response(
        int(stored["status"]),
        headers={k: v for k, v in headers.items() if k.lower() not in dropped},
        content=base64.b64decode(stored["content"]),
        request=httpx.Request(method, url),
    )
