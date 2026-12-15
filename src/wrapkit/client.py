"""
Base classes for a wrapper's client: the plumbing every client repeats.

A wrapper's client subclasses :class:`BaseClient` (``requests``) or
:class:`AsyncBaseClient` (``httpx``), declares what is specific to its API as
class attributes (distribution name, project URL, :class:`~wrapkit.http.RateLimit`,
:class:`~wrapkit.http.RetryPolicy`, logger, error class, key environment
variables and key parameter names) and sends every request through
``_send``, which takes care of:

* the base URL, the timeout and a browser-like User-Agent naming the
  distribution and its installed version;
* the throttle (shared by every client of the host) and the retries;
* the API key: read from ``api_key`` or the environment, registered with a
  :class:`~wrapkit.log.RedactFilter` on the package logger, left out of log
  lines, of ``repr`` and of the message of a transport error;
* an optional on-disk cache of GET answers, off unless the caller passes a
  ``cache_dir``;
* turning an error status into the wrapper's own error class (``_check``,
  which a subclass overrides for its API's quirks).

:func:`error_text` and :func:`is_challenge` read an error answer and work
without the classes.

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
    ...         return self._json(self._send("GET", "series", params=params), code)
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import io
import os
from collections.abc import Mapping, Sequence
from importlib import metadata
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, TypedDict, Unpack
from urllib.parse import urlsplit

import httpx
import requests
from requests.structures import CaseInsensitiveDict

from wrapkit.cache import DiskCache, resolve_cache_dir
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


class _ClientCore:
    """
    What both client classes share: settings, the key, logging and the cache.

    Attributes:
        distribution (str): Distribution name, for the version and the
            User-Agent product token.
        project_url (str): The project's URL, in the User-Agent.
        default_base_url (str): Root that relative paths are joined to.
        default_timeout (float): Per-request timeout in seconds.
        rate_limit (RateLimit | None): The provider's published limit.
        default_rate (float | None): Requests a second when the caller gives
            none (``None``: as fast as ``rate_limit`` allows, or no throttle).
        throttle_key (str | None): Key shared by every throttle of the
            provider; the base URL's host when ``None``.
        retry_policy (RetryPolicy): Retry rules; ``max_retries`` overrides its
            count.
        logger (logging.Logger): The package logger.
        error_class (type[Exception]): Raised for error answers; called with
            one message.
        key_env (str | tuple[str, ...]): Environment variable(s) read for the
            key, first non-empty one wins.
        key_params (tuple[str, ...]): Query parameters that carry the key,
            masked in logs and left out of cache file names.
        key_required (bool): Raise at construction when there is no key.
        missing_key_message (str): Message of the error raised for a missing
            key; a generic one naming ``key_env`` when empty.
        response_encoding (str | None): Encoding set on every answer before
            it is read; ``None`` leaves the HTTP library's choice.
        default_cache_ttl (float): Seconds a cached answer stays fresh.
    """

    distribution: ClassVar[str] = "wrapkit"
    project_url: ClassVar[str] = ""
    default_base_url: ClassVar[str] = ""
    default_timeout: ClassVar[float] = 30.0
    rate_limit: ClassVar[RateLimit | None] = None
    default_rate: ClassVar[float | None] = None
    throttle_key: ClassVar[str | None] = None
    retry_policy: ClassVar[RetryPolicy] = RetryPolicy()
    logger: ClassVar[logging.Logger] = package_logger(__name__)
    error_class: ClassVar[type[Exception]] = RuntimeError
    key_env: ClassVar[str | tuple[str, ...]] = ()
    key_params: ClassVar[tuple[str, ...]] = ()
    key_required: ClassVar[bool] = False
    missing_key_message: ClassVar[str] = ""
    response_encoding: ClassVar[str | None] = "utf-8"
    default_cache_ttl: ClassVar[float] = 86400.0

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

    def __repr__(self) -> str:
        """
        Describe the client without revealing the key.

        Returns:
            str: For example ``ExampleClient(api_key=set, timeout=30.0)``.
        """
        state = "set" if self._api_key else "unset"
        return f"{type(self).__name__}(api_key={state}, timeout={self.timeout!r})"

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

    def _throttle_key(self) -> str | None:
        """
        Return the key the default throttle shares its history under.

        Returns:
            str | None: ``throttle_key``, else the base URL's host.
        """
        return self.throttle_key or urlsplit(self.base_url).hostname

    def _headers(
        self, headers: Mapping[str, str] | None, current: str | bytes | None
    ) -> dict[str, str] | None:
        """
        Add the User-Agent to a request's headers unless the session has its own.

        Args:
            headers (Mapping[str, str] | None): The request's own headers,
                which win.
            current (str | bytes | None): The session's ``User-Agent``.

        Returns:
            dict[str, str] | None: The headers to send, or ``None`` for none.
        """
        if isinstance(current, bytes):
            current = current.decode("latin-1")
        if current is None or current.startswith(self._stock_agent):
            return {"User-Agent": self.user_agent, **(headers or {})}
        return dict(headers) if headers is not None else None

    def _announce(self, method: str, label: str, pairs: list[tuple[str, Any]]) -> None:
        """
        Log a request at DEBUG, without the key parameters.

        Args:
            method (str): The HTTP method.
            label (str): Secret-free name of the request.
            pairs (list[tuple[str, Any]]): Its query parameters.
        """
        shown = loggable([(k, str(v)) for k, v in pairs], self.key_params)
        self.logger.debug("%s %s %s", method, label, shown)

    def _cached(self, url: str, pairs: list[tuple[str, Any]]) -> dict[str, Any] | None:
        """
        Return a fresh cached answer, if there is one.

        Args:
            url (str): The URL, without parameters.
            pairs (list[tuple[str, Any]]): The query parameters.

        Returns:
            dict[str, Any] | None: The stored answer, or ``None``.
        """
        if self._cache is None:
            return None
        hit, payload = self._cache.get(url, pairs)
        return payload if hit and isinstance(payload, dict) else None

    def _store(
        self,
        url: str,
        pairs: list[tuple[str, Any]],
        resp: requests.Response | httpx.Response,
    ) -> None:
        """
        Cache an answer that passed ``_check``.

        Args:
            url (str): The URL, without parameters.
            pairs (list[tuple[str, Any]]): The query parameters.
            resp (requests.Response | httpx.Response): The answer.
        """
        if self._cache is None:
            return
        payload = {
            "status": resp.status_code,
            "headers": dict(resp.headers.items()),
            "content": base64.b64encode(resp.content).decode("ascii"),
            "url": str(resp.url),
        }
        self._cache.put(url, pairs, payload)

    def _masked_text(self, exc: BaseException) -> str:
        """
        Return an error's message with the key masked.

        Args:
            exc (BaseException): The error, whose message may quote the URL.

        Returns:
            str: The redacted message.
        """
        return self._redact.redact(str(exc))

    def _check(self, resp: requests.Response | httpx.Response, label: str) -> None:
        """
        Raise the error class for an error answer.

        Runs on every answer ``_send`` gets from the network. A subclass
        overrides it for its API: a 404 that means "no data", an error
        reported in a 200 answer, a bot challenge (:func:`is_challenge`).

        Args:
            resp (requests.Response | httpx.Response): The answer.
            label (str): Secret-free name of the request.

        Raises:
            Exception: ``error_class``, for a status of 400 or more, with
                :func:`error_text` as the message.
        """  # ruff: ignore[docstring-extraneous-exception] - raises the class's own `error_class`
        if resp.status_code >= _FIRST_ERROR_STATUS:
            msg = f"HTTP {resp.status_code} for {label}: {error_text(resp)}"
            raise self.error_class(self._redact.redact(msg))

    def _json(self, resp: requests.Response | httpx.Response, label: str) -> Any:  # ruff: ignore[any-type] - whatever the API answers
        """
        Decode a JSON answer.

        Args:
            resp (requests.Response | httpx.Response): The answer.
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


class BaseClient(_ClientCore):
    """
    Base class of a ``requests``-based wrapper client.

    Subclasses set the class attributes listed below and call :meth:`_send`.
    Use it as a context manager, or call :meth:`close`, to close a session the
    client created (a session passed in is left open).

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
        key_required (bool): Raise at construction when there is no key.
        missing_key_message (str): Message of the missing-key error.
        response_encoding (str | None): Encoding set on every answer.
        default_cache_ttl (float): Seconds a cached answer stays fresh.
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
                ``rate_limit``'s; ``default_rate`` when ``None`` or ``0``),
                ``max_retries`` (int), ``api_key`` (str; the ``key_env``
                variables when ``None``; ``""`` means no key), ``throttle``
                (a prebuilt :class:`~wrapkit.http.Throttle`, which replaces
                the rate options), ``cache_dir`` (directory of the GET cache;
                ``None``, the default, turns caching off), ``cache_ttl``
                (float, seconds) and ``retries`` (``"wrapkit"``, the default,
                retries with :func:`~wrapkit.http.request_with_retries`;
                ``"session"`` sends each request once, for a session that
                retries by itself, such as
                :func:`~wrapkit.http.adapter_session`).

        Raises:
            TypeError: If an option is unknown.
            ValueError: If ``retries`` is invalid, or
                ``requests_per_second`` exceeds ``rate_limit``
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
                limit=self.rate_limit,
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

        Args:
            path_or_url (str): The request's path or URL; a subclass with
                per-endpoint limits picks its throttle by it.

        Returns:
            Throttle: The client's throttle.
        """
        del path_or_url  # one throttle serves every endpoint
        return self._throttle

    def _send(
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
    ) -> requests.Response:
        """
        Send a request through the throttle, the retries and ``_check``.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters, the key included.
            json (object): A JSON body.
            data (object): A form or raw body.
            headers (Mapping[str, str] | None): Extra headers.
            label (str | None): Secret-free name of the request for logs and
                errors; ``path_or_url`` when ``None``.
            cache (bool): Use the on-disk cache, if the client has one (GET
                only). A hit is returned as stored, without a request or
                ``_check``; an answer is stored once ``_check`` passed.

        Returns:
            requests.Response: The answer, with ``response_encoding`` set.

        A transport error is raised as the same ``requests`` exception type
        with the key masked in its message and nothing chained to it, so the
        original message (which quotes the URL) never reaches a traceback.
        """
        verb = method.upper()
        url = self._url(path_or_url)
        name = path_or_url if label is None else label
        pairs = _pairs(params)
        self._announce(verb, name, pairs)
        use_cache = cache and verb == "GET"
        stored = self._cached(url, pairs) if use_cache else None
        if stored is not None:
            return self._encoded(_requests_response(stored))
        kwargs = {
            k: v
            for k, v in (("params", params), ("json", json), ("data", data))
            if v is not None
        }
        sent = self._headers(headers, self._session.headers.get("User-Agent"))
        if sent is not None:
            kwargs["headers"] = sent
        try:
            resp = request_with_retries(
                self._session,
                verb,
                url,
                policy=self._policy,
                throttle=self._throttle_for(path_or_url),
                logger=self.logger,
                label=name,
                timeout=self.timeout,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise self._masked(exc) from None
        self._check(self._encoded(resp), name)
        if use_cache:
            self._store(url, pairs, resp)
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
        stored (Mapping[str, Any]): What :meth:`_ClientCore._store` saved.

    Returns:
        requests.Response: The answer.
    """
    resp = requests.Response()
    resp.status_code = int(stored["status"])
    resp.headers = CaseInsensitiveDict(stored["headers"])
    resp.url = str(stored["url"])
    resp.raw = io.BytesIO(base64.b64decode(stored["content"]))
    return resp


class AsyncBaseClient(_ClientCore):
    """
    Base class of an ``httpx``-based async wrapper client.

    The async twin of :class:`BaseClient`, with the same class attributes and
    options: it sends through an ``httpx.AsyncClient`` (one it creates follows
    redirects, as ``requests`` does), waits on an
    :class:`~wrapkit.http.AsyncThrottle` and retries with
    :func:`~wrapkit.http.arequest_with_retries`. Use it with ``async with``,
    or await :meth:`aclose`.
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
                ``requests_per_second`` exceeds ``rate_limit``.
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
                limit=self.rate_limit,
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

        Args:
            path_or_url (str): The request's path or URL.

        Returns:
            AsyncThrottle: The client's throttle.
        """
        del path_or_url  # one throttle serves every endpoint
        return self._throttle

    async def _send(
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
    ) -> httpx.Response:
        """
        Send a request through the throttle, the retries and ``_check``.

        Args:
            method (str): The HTTP method.
            path_or_url (str): A path below ``base_url``, or a full URL.
            params (Params | None): Query parameters, the key included.
            json (object): A JSON body.
            data (object): A form body.
            headers (Mapping[str, str] | None): Extra headers.
            label (str | None): Secret-free name of the request;
                ``path_or_url`` when ``None``.
            cache (bool): Use the on-disk cache, if any (GET only).

        Returns:
            httpx.Response: The answer, with ``response_encoding`` set.

        A transport error is raised as the same ``httpx`` exception type with
        the key masked in its message and nothing chained to it.
        """
        verb = method.upper()
        url = self._url(path_or_url)
        name = path_or_url if label is None else label
        pairs = _pairs(params)
        self._announce(verb, name, pairs)
        use_cache = cache and verb == "GET"
        stored = self._cached(url, pairs) if use_cache else None
        if stored is not None:
            return self._encoded(_httpx_response(stored))
        kwargs = {
            k: v
            for k, v in (("params", params), ("json", json), ("data", data))
            if v is not None
        }
        sent = self._headers(headers, self._session.headers.get("User-Agent"))
        if sent is not None:
            kwargs["headers"] = sent
        try:
            resp = await arequest_with_retries(
                self._session,
                verb,
                url,
                policy=self._policy,
                throttle=self._throttle_for(path_or_url),
                logger=self.logger,
                label=name,
                timeout=self.timeout,
                **kwargs,
            )
        except httpx.HTTPError as exc:
            raise self._masked(exc) from None
        self._check(self._encoded(resp), name)
        if use_cache:
            self._store(url, pairs, resp)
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


def _httpx_response(stored: Mapping[str, Any]) -> httpx.Response:
    """
    Rebuild an ``httpx`` answer from the cache.

    Args:
        stored (Mapping[str, Any]): What :meth:`_ClientCore._store` saved.

    Returns:
        httpx.Response: The answer.
    """
    url = str(stored["url"])
    return httpx.Response(
        int(stored["status"]),
        headers=stored["headers"],
        content=base64.b64decode(stored["content"]),
        request=httpx.Request("GET", url),
    )
