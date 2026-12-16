"""
Base classes for a wrapper's client: the plumbing every client repeats.

A wrapper's client subclasses :class:`BaseClient` (``requests``) or
:class:`AsyncBaseClient` (``httpx``), declares what is specific to its API as
class attributes (distribution name, project URL, :class:`~wrapkit.http.RateLimit`,
:class:`~wrapkit.http.RetryPolicy`, logger, error class, key environment
variables, key parameter names or key header) and sends every request
through ``_send``, which takes care of:

* the base URL, the timeout and a browser-like User-Agent naming the
  distribution and its installed version;
* the throttle (shared by every client of the host, or chosen per request)
  and the retries;
* the API key: read from ``api_key`` or the environment, sent in a header
  if the class names one, registered with a
  :class:`~wrapkit.log.RedactFilter` on the package logger, left out of log
  lines, of ``repr`` and of the message of a transport error;
* an optional on-disk cache of answers (of any method), off unless the
  caller passes a ``cache_dir``;
* turning an error status into the wrapper's own error class (``_check``,
  which a subclass overrides for its API's quirks).

Where a wrapper differs, it overrides a documented hook rather than
``_send``: ``_check``, ``_decode_json``, ``_cacheable``, ``_cache_key``,
``_announce``, ``_repr_fields``, ``_rate_limit``, ``_throttle_key``,
``_throttle_for`` and ``_resolve_key`` (see :class:`BaseClient`).

:func:`error_text` and :func:`is_challenge` read an error answer and work
without the classes.

A subclass inherits the settings attributes, and Sphinx lists them on its API
page. To leave them out, add this to the subclass's ``autoclass``::

    :exclude-members: distribution, project_url, default_base_url,
        default_timeout, rate_limit, default_rate, throttle_key, retry_policy,
        logger, error_class, key_env, key_params, key_header, key_required,
        missing_key_message, response_encoding, default_cache_ttl,
        force_user_agent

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

from __future__ import annotations

import base64
import dataclasses
import functools
import hashlib
import io
import json
import os
from collections.abc import Mapping, Sequence
from importlib import metadata
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, TypedDict, Unpack
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
import requests
from requests.structures import CaseInsensitiveDict

from wrapkit.cache import DiskCache, cache_key, resolve_cache_dir
from wrapkit.http import (
    AsyncThrottle,
    RetryPolicy,
    Throttle,
    arequest_with_retries,
    request_with_retries,
    user_agent,
)
from wrapkit.log import RedactFilter, loggable, package_logger

if TYPE_CHECKING:
    import logging
    from collections.abc import Iterable
    from types import TracebackType

    from wrapkit.cache import CacheDir
    from wrapkit.http import RateLimit

__all__ = [
    "AsyncBaseClient",
    "AsyncClientOptions",
    "BaseClient",
    "ClientOptions",
    "Params",
    "error_text",
    "is_challenge",
]

#: Query parameters as a mapping or as (name, value) pairs.
type Params = Mapping[str, Any] | Sequence[tuple[str, Any]]

#: How a client retries: wrapkit's loop, or the session's own (one request).
type RetryMode = Literal["wrapkit", "session"]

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


def _squash(text: str, limit: int) -> str:
    """
    Collapse whitespace and cut ``text`` to ``limit`` characters.

    Args:
        text (str): Any text.
        limit (int): Most characters kept.

    Returns:
        str: The text on one line.
    """
    return " ".join(text.split())[:limit]


def _message(body: object, keys: Sequence[str]) -> str | None:
    """
    Find an error message in a decoded JSON answer.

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
) -> str:
    """
    Return a short message for an error answer, for an exception.

    The message is the first of ``keys`` found in a JSON object answer (an
    object under a key, such as ``{"error": {"message": ...}}``, gives its
    ``message``), else the answer's text, else its reason phrase, else
    ``"no details"``; whitespace is collapsed and the result cut to
    ``limit`` characters. Redact it before showing it if the answer may quote
    a key.

    Args:
        resp (requests.Response | httpx.Response): The answer.
        keys (Sequence[str]): JSON fields that may hold the message, in order.
        limit (int): Most characters returned.

    Returns:
        str: The message.
    """
    try:
        found = _message(resp.json(), keys)
    except ValueError:
        found = None
    if found is not None:
        return _squash(found, limit)
    text = _squash(resp.text, limit)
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
    Tell whether an answer is a bot challenge (a CAPTCHA or JavaScript check).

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
    Return the installed version of a distribution.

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
    Return the redaction filter of a logger and key parameters, installed once.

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
    Turn request parameters into (name, value) pairs.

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
    Describe a request body for a cache key.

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


def _kept_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """
    Return the headers of an answer that may be cached.

    Args:
        headers (Iterable[tuple[str, str]]): The answer's (name, value) pairs.

    Returns:
        dict[str, str]: The headers without ``Set-Cookie`` and
        ``Set-Cookie2`` (any case), which belong to one session only.
    """
    return {k: v for k, v in headers if k.lower() not in _UNCACHED_HEADERS}


def _without_params(url: str, names: Iterable[str]) -> str:
    """
    Return ``url`` without the query parameters in ``names``.

    Args:
        url (str): The URL of an answer.
        names (Iterable[str]): Query parameters to drop (the key parameters).

    Returns:
        str: The URL, unchanged when it has none of them.
    """
    drop = set(names)
    parts = urlsplit(url)
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    if not drop or not any(name in drop for name, _ in pairs):
        return url
    kept = urlencode([(k, v) for k, v in pairs if k not in drop])
    return urlunsplit(parts._replace(query=kept))


class _CommonOptions(TypedDict, total=False):
    """Constructor options shared by both client classes (see their docs)."""

    base_url: str
    timeout: float
    requests_per_second: float | None
    max_retries: int
    api_key: str | None
    cache_dir: CacheDir
    cache_ttl: float
    retries: RetryMode


class ClientOptions(_CommonOptions, total=False):
    """Keyword-only options of :class:`BaseClient` (documented there)."""

    session: requests.Session | None
    throttle: Throttle | None


class AsyncClientOptions(_CommonOptions, total=False):
    """Keyword-only options of :class:`AsyncBaseClient` (documented there)."""

    session: httpx.AsyncClient | None
    throttle: AsyncThrottle | None


@dataclasses.dataclass(frozen=True)
class _Prepared:
    """
    What ``_send`` works out before it sends a request.

    Attributes:
        verb (str): The HTTP method, upper case.
        url (str): The URL, without parameters.
        name (str): Secret-free name of the request, for retry and answer
            log lines and for errors.
        pairs (list[tuple[str, Any]]): The query parameters.
        key (str | None): The cache key, or ``None`` when the request does
            not use the cache.
    """

    verb: str
    url: str
    name: str
    pairs: list[tuple[str, Any]]
    key: str | None


class _ClientCore[RespT: (requests.Response, httpx.Response)]:
    """
    What both client classes share: settings, the key, logging and the cache.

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
    #: The provider's published limit; never exceeded. Override
    #: ``_rate_limit`` to choose one per instance.
    rate_limit: ClassVar[RateLimit | None] = None
    #: Requests a second when the caller gives none (``None``: as fast as
    #: ``rate_limit`` allows, or no throttle).
    default_rate: ClassVar[float | None] = None
    #: Key shared by every throttle of the provider; the base URL's host when
    #: ``None``. Override ``_throttle_key`` to choose one per instance.
    throttle_key: ClassVar[str | None] = None
    #: Retry rules; the ``max_retries`` option overrides their count.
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
    #: request when there is a key; ``None`` sends no key header.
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

    # Masks the key in logs and messages: one per logger and key parameters.
    _redact: ClassVar[RedactFilter] = _redact_filter(logger.name, key_params)

    # User-Agent of the HTTP library itself, replaced on every request.
    _stock_agent: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Give the subclass the redaction filter of its logger and key parameters.

        Args:
            **kwargs (Any): Passed on to ``object.__init_subclass__``.
        """
        super().__init_subclass__(**kwargs)
        cls._redact = _redact_filter(cls.logger.name, tuple(cls.key_params))

    def _configure(self, options: Mapping[str, Any], allowed: frozenset[str]) -> None:
        """
        Apply the options both classes share; nothing touches the network.

        The key is resolved here, before the constructor builds the throttle,
        so ``_rate_limit`` and ``_throttle_key`` can look at ``self._api_key``.

        Args:
            options (Mapping[str, Any]): The constructor's keyword options.
            allowed (frozenset[str]): The option names the class accepts.

        Raises:
            TypeError: If an option is unknown.
            ValueError: If ``retries`` is neither ``"wrapkit"`` nor
                ``"session"``.
        """
        unknown = sorted(set(options) - allowed)
        if unknown:
            msg = (
                f"{type(self).__name__} got unexpected option(s): {', '.join(unknown)}."
            )
            raise TypeError(msg)
        retries = options.get("retries", "wrapkit")
        if retries not in {"wrapkit", "session"}:
            msg = f"retries must be 'wrapkit' or 'session', got {retries!r}."
            raise ValueError(msg)
        self.retries: RetryMode = retries
        self.base_url: str = options.get("base_url") or self.default_base_url
        self.timeout: float = options.get("timeout", self.default_timeout)
        policy = self.retry_policy
        if options.get("max_retries") is not None:
            policy = dataclasses.replace(policy, max_retries=options["max_retries"])
        if retries == "session":
            policy = dataclasses.replace(policy, max_retries=0)
        self._policy = policy
        self._api_key = self._resolve_key(options.get("api_key"))
        self._redact.register(self._api_key)
        if self.key_required:
            self._require_key()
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
        self.user_agent = user_agent(
            self.distribution, _dist_version(self.distribution), self.project_url
        )

    def _resolve_key(self, api_key: str | None) -> str | None:
        """
        Return the API key to use, stripped.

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
        Return the API key, or raise the error class when there is none.

        Returns:
            str: The key.

        Raises:
            Exception: ``error_class``, with ``missing_key_message``.
        """  # ruff: ignore[docstring-extraneous-exception] - raises the class's own `error_class`
        if self._api_key is None:
            names = (self.key_env,) if isinstance(self.key_env, str) else self.key_env
            hint = f" or set {' or '.join(names)}" if names else ""
            msg = self.missing_key_message or f"No API key: pass api_key=...{hint}."
            raise self.error_class(msg)
        return self._api_key

    def _repr_fields(self) -> dict[str, object]:
        """
        Return what ``repr`` shows of the client.

        Override to add the settings that tell two clients apart (a language,
        a region), for example ``{**super()._repr_fields(), "lang": self.lang}``.
        Never return the key itself.

        Returns:
            dict[str, object]: ``api_key`` (``"set"`` or ``"unset"``) when the
            class declares a key (``key_env``, ``key_params`` or
            ``key_header``), then ``timeout``.
        """
        fields: dict[str, object] = {}
        if self.key_env or self.key_params or self.key_header:
            fields["api_key"] = "set" if self._api_key else "unset"
        fields["timeout"] = self.timeout
        return fields

    def __repr__(self) -> str:
        """
        Describe the client without revealing the key.

        Returns:
            str: ``ClassName(name=value, ...)`` from :meth:`_repr_fields`,
            each value as its ``repr`` except the ``api_key`` marker, for
            example ``ExampleClient(api_key=set, timeout=30.0)``.
        """
        shown = ", ".join(
            f"{name}={value}" if name == "api_key" else f"{name}={value!r}"
            for name, value in self._repr_fields().items()
        )
        return f"{type(self).__name__}({shown})"

    def _url(self, path_or_url: str) -> str:
        """
        Join a path to the base URL; a full URL is kept as it is.

        Args:
            path_or_url (str): A path below ``base_url``, or a full URL.

        Returns:
            str: The URL to request.
        """
        if path_or_url.startswith(("http://", "https://")) or not self.base_url:
            return path_or_url
        if not path_or_url:
            return self.base_url
        return f"{self.base_url.rstrip('/')}/{path_or_url.lstrip('/')}"

    def _rate_limit(self) -> RateLimit | None:
        """
        Return the limit the client's throttle enforces.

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
        Return the key the default throttle shares its history under.

        Called once by the constructor, after the key is resolved. Override
        when clients of one host must not share a budget, such as callers
        with a key and callers without one.

        Returns:
            str | None: ``throttle_key``, else the base URL's host.
        """
        return self.throttle_key or urlsplit(self.base_url).hostname

    def _headers(
        self, headers: Mapping[str, str] | None, current: str | bytes | None
    ) -> dict[str, str] | None:
        """
        Add the client's own headers to a request's headers.

        The User-Agent is added unless the session has its own (and
        ``force_user_agent`` is false); the key is added under
        ``key_header`` when both are set. A header of the request's own, in
        any case, wins over either.

        Args:
            headers (Mapping[str, str] | None): The request's own headers,
                which win.
            current (str | bytes | None): The session's ``User-Agent``.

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
        if self.key_header and self._api_key is not None:
            ours[self.key_header] = self._api_key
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
    ) -> dict[str, Any]:
        """
        Return the keyword arguments of a request; absent ones are left out.

        Args:
            params (Params | None): Query parameters.
            json_body (object): A JSON body.
            data (object): A form or raw body.
            headers (Mapping[str, str] | None): The request's own headers.
            current (str | bytes | None): The session's ``User-Agent``.

        Returns:
            dict[str, Any]: ``params``, ``json``, ``data`` and ``headers``,
            those that are not ``None``.
        """
        kwargs = {
            k: v
            for k, v in (("params", params), ("json", json_body), ("data", data))
            if v is not None
        }
        sent = self._headers(headers, current)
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
        Log a request at DEBUG, without the key parameters.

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
        Return the cache key of a request; it names the cache file.

        Called only when ``_send`` is asked to cache and the client has a
        cache. Override to leave out what does not change the answer (a
        request id in the body, say). Return a safe file name (ASCII
        letters, digits, ``.``, ``_`` and ``-``), such as a SHA-256 hex
        digest, computed without the key.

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
        """  # ruff: ignore[docstring-extraneous-exception] - raised by _body_signature
        if method == "GET":
            return cache_key(url, pairs, hidden=self.key_params)
        skip = set(self.key_params)
        signature = sorted((str(k), str(v)) for k, v in pairs if k not in skip)
        blob = json.dumps(
            [method, url, signature, _body_signature(body, skip)],
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cacheable(self, resp: RespT) -> bool:  # ruff: ignore[no-self-use] - a hook subclasses override
        """
        Tell whether an answer may be cached.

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
        label: str | None,
        log_label: str | None,
        cache: bool,
    ) -> _Prepared:
        """
        Work out a request's URL, names and cache key, and log it.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters.
            body (object): The JSON body, else the ``data`` body.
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
        self._announce(verb, name if log_label is None else log_label, pairs, body)
        key = (
            self._cache_key(verb, url, pairs, body)
            if cache and self._cache is not None
            else None
        )
        return _Prepared(verb, url, name, pairs, key)

    def _cached(self, prepared: _Prepared) -> dict[str, Any] | None:
        """
        Return a fresh cached answer, if there is one.

        Args:
            prepared (_Prepared): The request.

        Returns:
            dict[str, Any] | None: The stored answer, or ``None``.
        """
        if self._cache is None or prepared.key is None:
            return None
        hit, payload = self._cache.get(prepared.url, prepared.pairs, key=prepared.key)
        return payload if hit and isinstance(payload, dict) else None

    def _accept(self, prepared: _Prepared, resp: RespT) -> None:
        """
        Check an answer from the network, then cache it if it may be.

        Args:
            prepared (_Prepared): The request.
            resp (RespT): The answer, with ``response_encoding`` set.
        """
        self._check(resp, prepared.name)
        if self._cache is None or prepared.key is None or not self._cacheable(resp):
            return
        payload = {
            "status": resp.status_code,
            "headers": _kept_headers(resp.headers.items()),
            "content": base64.b64encode(resp.content).decode("ascii"),
            # The answer's URL can carry the key as a query parameter.
            "url": _without_params(str(resp.url), self.key_params),
        }
        self._cache.put(prepared.url, prepared.pairs, payload, key=prepared.key)

    def _masked_text(self, exc: BaseException) -> str:
        """
        Return an error's message with the key masked.

        Args:
            exc (BaseException): The error, whose message may quote the URL.

        Returns:
            str: The redacted message.
        """
        return self._redact.redact(str(exc))

    def _check(self, resp: RespT, label: str) -> None:
        """
        Raise the error class for an error answer.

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
        """  # ruff: ignore[docstring-extraneous-exception] - raises the class's own `error_class`
        if resp.status_code >= _FIRST_ERROR_STATUS:
            msg = f"HTTP {resp.status_code} for {label}: {error_text(resp)}"
            raise self.error_class(self._redact.redact(msg))

    def _decode_json(self, resp: RespT, label: str) -> Any:  # ruff: ignore[any-type] - whatever the API answers
        """
        Decode a JSON answer.

        Args:
            resp (RespT): The answer.
            label (str): Secret-free name of the request.

        Returns:
            Any: The decoded JSON.

        Raises:
            Exception: ``error_class``, when the answer is not JSON.
        """  # ruff: ignore[docstring-extraneous-exception] - raises the class's own `error_class`
        try:
            return resp.json()
        except ValueError:
            msg = f"Answer for {label} is not JSON: {_squash(resp.text, 200)}"
            raise self.error_class(self._redact.redact(msg)) from None


class BaseClient(_ClientCore[requests.Response]):
    """
    Base class of a ``requests``-based wrapper client.

    Subclasses set the class attributes listed below and call :meth:`_send`.
    Use it as a context manager, or call :meth:`close`, to close a session the
    client created (a session passed in is left open).

    Hooks a subclass may override, each documented where it is defined:
    ``_check`` and ``_decode_json`` (reading answers), ``_cacheable`` and
    ``_cache_key`` (the cache), ``_announce`` (the request log line),
    ``_repr_fields`` (``repr``), ``_rate_limit``, ``_throttle_key`` and
    ``_throttle_for`` (the throttle), and ``_resolve_key`` (the key).

    Attributes:
        distribution (str): Distribution name, for the version and the
            User-Agent product token.
        project_url (str): The project's URL, in the User-Agent.
        default_base_url (str): Root that relative paths are joined to.
        default_timeout (float): Per-request timeout in seconds.
        rate_limit (RateLimit | None): The provider's published limit.
        default_rate (float | None): Requests a second when the caller gives
            none.
        throttle_key (str | None): Key shared by every throttle of the
            provider; the base URL's host when ``None``.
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
    """

    _stock_agent: ClassVar[str] = "python-requests/"

    def __init__(self, **options: Unpack[ClientOptions]) -> None:
        """
        Set the client up; performs no network access.

        Args:
            **options (Unpack[ClientOptions]): Keyword-only options:
                ``base_url`` (str, root for relative paths; ``default_base_url``
                by default), ``timeout`` (float, seconds), ``session``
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
                :func:`~wrapkit.http.adapter_session`).

        Raises:
            TypeError: If an option is unknown.
            ValueError: If ``retries`` is invalid, or
                ``requests_per_second`` exceeds the limit
                (``RateLimitError``).
        """  # ruff: ignore[docstring-extraneous-exception] - raised by the helpers it calls
        self._configure(options, ClientOptions.__optional_keys__)
        session = options.get("session")
        self._owns_session = session is None
        self._session: requests.Session = (
            requests.Session() if session is None else session
        )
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

    @property
    def session(self) -> requests.Session:
        """
        The ``requests`` session the client sends through.

        Returns:
            requests.Session: The session.
        """
        return self._session

    def close(self) -> None:
        """Close the session if the client created it."""
        if self._owns_session:
            self._session.close()

    def __enter__(self) -> Self:
        """
        Enter a ``with`` block.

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
        Close the client's own session on leaving a ``with`` block.

        Args:
            exc_type (type[BaseException] | None): The exception type, if any.
            exc (BaseException | None): The exception, if any.
            tb (TracebackType | None): Its traceback.
        """
        self.close()

    def _throttle_for(self, path_or_url: str) -> Throttle:
        """
        Return the throttle a request waits on.

        Override for per-endpoint limits; a ``throttle`` passed to
        :meth:`_send` wins over it.

        Args:
            path_or_url (str): The request's path or URL; a subclass with
                per-endpoint limits picks its throttle by it.

        Returns:
            Throttle: The client's throttle.
        """
        del path_or_url  # one throttle serves every endpoint
        return self._throttle

    def _send(  # ruff: ignore[too-many-arguments] - keyword-only request options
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
        throttle: Throttle | None = None,
        log_label: str | None = None,
    ) -> requests.Response:
        """
        Send a request through the throttle, the retries and ``_check``.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters, the key included.
            json (object): A JSON body.
            data (object): A form or raw body.
            headers (Mapping[str, str] | None): Extra headers, which win over
                the User-Agent and the ``key_header`` the client adds.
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
            throttle (Throttle | None): The throttle this request waits on,
                instead of ``_throttle_for``'s.
            log_label (str | None): Secret-free name for the request log
                line; ``label`` when ``None``.

        Returns:
            requests.Response: The answer, with ``response_encoding`` set.

        Raises:
            ValueError: If ``stream`` and ``cache`` are both true, or a body
                to cache is not bytes, str or JSON-serialisable.
            requests.RequestException: A transport error, of the same type
                as the one ``requests`` raised, with the key masked in its
                message and raised ``from None``: the original error (whose
                message quotes the URL, key included) is not chained, so it
                never reaches a traceback.
        """  # ruff: ignore[docstring-extraneous-exception] - raised as a masked copy
        if stream and cache:
            msg = "stream=True cannot be combined with cache=True."
            raise ValueError(msg)
        prepared = self._prepare(
            method,
            path_or_url,
            params,
            json if json is not None else data,
            label=label,
            log_label=log_label,
            cache=cache,
        )
        stored = self._cached(prepared)
        if stored is not None:
            return self._encoded(_requests_response(stored))
        kwargs = self._request_kwargs(
            params, json, data, headers, self._session.headers.get("User-Agent")
        )
        if stream:
            kwargs["stream"] = True
        try:
            resp = request_with_retries(
                self._session,
                prepared.verb,
                prepared.url,
                policy=self._policy,
                throttle=(
                    throttle
                    if throttle is not None
                    else self._throttle_for(path_or_url)
                ),
                logger=self.logger,
                label=prepared.name,
                timeout=self.timeout,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise self._masked(exc) from None
        self._accept(prepared, self._encoded(resp))
        return resp

    def _encoded(self, resp: requests.Response) -> requests.Response:
        """
        Set ``response_encoding`` on an answer, if the class has one.

        Args:
            resp (requests.Response): The answer.

        Returns:
            requests.Response: The same answer.
        """
        if self.response_encoding:
            resp.encoding = self.response_encoding
        return resp

    def _masked(self, exc: requests.RequestException) -> requests.RequestException:
        """
        Copy a transport error with the key masked in its message.

        Args:
            exc (requests.RequestException): The error.

        Returns:
            requests.RequestException: An error of the same type (or a plain
            ``RequestException`` when the type cannot be rebuilt from a
            message), keeping its request and response.
        """
        text = self._masked_text(exc)
        try:
            return type(exc)(text, request=exc.request, response=exc.response)
        except TypeError:
            return requests.RequestException(
                text, request=exc.request, response=exc.response
            )


def _requests_response(stored: Mapping[str, Any]) -> requests.Response:
    """
    Rebuild a ``requests`` answer from the cache.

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
    Base class of an ``httpx``-based async wrapper client.

    The async twin of :class:`BaseClient`, with the same class attributes,
    hooks and options: it sends through an ``httpx.AsyncClient`` (one it
    creates follows redirects, as ``requests`` does), waits on an
    :class:`~wrapkit.http.AsyncThrottle` and retries with
    :func:`~wrapkit.http.arequest_with_retries`. Its ``_send`` has no
    ``stream`` option. Use it with ``async with``, or await :meth:`aclose`.
    """

    _stock_agent: ClassVar[str] = "python-httpx/"

    def __init__(self, **options: Unpack[AsyncClientOptions]) -> None:
        """
        Set the client up; performs no network access.

        Args:
            **options (Unpack[AsyncClientOptions]): As for
                :class:`BaseClient`, with ``session`` an
                ``httpx.AsyncClient`` and ``throttle`` an
                :class:`~wrapkit.http.AsyncThrottle`.

        Raises:
            TypeError: If an option is unknown.
            ValueError: If ``retries`` is invalid, or
                ``requests_per_second`` exceeds the limit.
        """  # ruff: ignore[docstring-extraneous-exception] - raised by the helpers it calls
        self._configure(options, AsyncClientOptions.__optional_keys__)
        session = options.get("session")
        self._owns_session = session is None
        self._session: httpx.AsyncClient = (
            httpx.AsyncClient(follow_redirects=True) if session is None else session
        )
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

    @property
    def session(self) -> httpx.AsyncClient:
        """
        The ``httpx`` client the client sends through.

        Returns:
            httpx.AsyncClient: The client.
        """
        return self._session

    async def aclose(self) -> None:
        """Close the ``httpx`` client if this client created it."""
        if self._owns_session:
            await self._session.aclose()

    async def __aenter__(self) -> Self:
        """
        Enter an ``async with`` block.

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
        Close the client's own ``httpx`` client on leaving the block.

        Args:
            exc_type (type[BaseException] | None): The exception type, if any.
            exc (BaseException | None): The exception, if any.
            tb (TracebackType | None): Its traceback.
        """
        await self.aclose()

    def _throttle_for(self, path_or_url: str) -> AsyncThrottle:
        """
        Return the throttle a request waits on.

        Override for per-endpoint limits; a ``throttle`` passed to
        :meth:`_send` wins over it.

        Args:
            path_or_url (str): The request's path or URL.

        Returns:
            AsyncThrottle: The client's throttle.
        """
        del path_or_url  # one throttle serves every endpoint
        return self._throttle

    async def _send(  # ruff: ignore[too-many-arguments] - keyword-only request options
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
        throttle: AsyncThrottle | None = None,
        log_label: str | None = None,
    ) -> httpx.Response:
        """
        Send a request through the throttle, the retries and ``_check``.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters, the key included.
            json (object): A JSON body.
            data (object): A form body.
            headers (Mapping[str, str] | None): Extra headers, which win.
            label (str | None): Secret-free name of the request;
                ``path_or_url`` when ``None``.
            cache (bool): Use the on-disk cache, if any (any method).
            throttle (AsyncThrottle | None): The throttle this request waits
                on, instead of ``_throttle_for``'s.
            log_label (str | None): Secret-free name for the request log
                line; ``label`` when ``None``.

        Returns:
            httpx.Response: The answer, with ``response_encoding`` set.

        Raises:
            ValueError: If a body to cache is not bytes, str or
                JSON-serialisable.
            httpx.HTTPError: A transport error, of the same type as the one
                ``httpx`` raised, with the key masked in its message and
                raised ``from None``, so the original never reaches a
                traceback.
        """  # ruff: ignore[docstring-extraneous-exception] - raised as a masked copy
        prepared = self._prepare(
            method,
            path_or_url,
            params,
            json if json is not None else data,
            label=label,
            log_label=log_label,
            cache=cache,
        )
        stored = self._cached(prepared)
        if stored is not None:
            return self._encoded(_httpx_response(stored, prepared.verb))
        kwargs = self._request_kwargs(
            params, json, data, headers, self._session.headers.get("User-Agent")
        )
        try:
            resp = await arequest_with_retries(
                self._session,
                prepared.verb,
                prepared.url,
                policy=self._policy,
                throttle=(
                    throttle
                    if throttle is not None
                    else self._throttle_for(path_or_url)
                ),
                logger=self.logger,
                label=prepared.name,
                timeout=self.timeout,
                **kwargs,
            )
        except httpx.HTTPError as exc:
            raise self._masked(exc) from None
        self._accept(prepared, self._encoded(resp))
        return resp

    def _encoded(self, resp: httpx.Response) -> httpx.Response:
        """
        Set ``response_encoding`` on an answer, if the class has one.

        Args:
            resp (httpx.Response): The answer.

        Returns:
            httpx.Response: The same answer.
        """
        if self.response_encoding:
            resp.encoding = self.response_encoding
        return resp

    def _masked(self, exc: httpx.HTTPError) -> httpx.HTTPError:
        """
        Copy a transport error with the key masked in its message.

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
    Rebuild an ``httpx`` answer from the cache.

    Args:
        stored (Mapping[str, Any]): What ``_ClientCore._accept`` saved.
        method (str): The request's method, for the answer's ``request``.

    Returns:
        httpx.Response: The answer, without the ``Set-Cookie`` headers an
        entry written by wrapkit 0.6 may hold.
    """
    url = str(stored["url"])
    return httpx.Response(
        int(stored["status"]),
        headers=_kept_headers(stored["headers"].items()),
        content=base64.b64decode(stored["content"]),
        request=httpx.Request(method, url),
    )
