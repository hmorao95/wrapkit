# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.8.0] - 2026-12-18

Some wrappers could not move onto `BaseClient` without changing behaviour
their users or their own tests rely on: their backoff, their retry and
give-up log lines, throttling reported inside a 200 answer, a separate
connect timeout, a second credential to mask, a replaceable session. These
additions let a wrapper keep that behaviour by declaring it. With default
settings nothing changes: a 0.7 subclass, or a caller of the retry
functions, gets the same waits, log lines, exceptions, retries and cache
keys as before.

### Added

- `wrapkit.http.RetryPolicy` fields, all off by default:
  - `growth` (default `2.0`): the backoff after failed attempt `n` is
    `backoff * growth ** (n - 1)`, then jitter, then the `max_wait` cap.
    `growth=3.0, jitter=False, max_wait=math.inf` waits 1, 3, 9, ...
  - `retry_after_floor`: treat `Retry-After` (or `default_retry_after`) as
    the shortest wait, so the wait is the larger of it and the backoff.
    A `Retry-After` above `max_retry_after` still ends the retries.
  - `transport_errors`: the transport errors retried; `None` keeps
    `RETRY_ERRORS` / `ASYNC_RETRY_ERRORS`, `()` retries none.
  - `retry_certificate_errors`: retry a failed certificate check like any
    other transport error instead of raising it at once.
- `RetryPolicy.wait` and `RetryPolicy.retry_after` are documented as
  overridable in a subclass, for backoff shapes `growth` cannot give (a
  linear `backoff * attempt`, say); the retry functions and
  `ThrottledRetry` take every wait from them.
- Keyword arguments of `request_with_retries`, `get_with_retries`,
  `arequest_with_retries` and `aget_with_retries`, all `None` by default:
  - `retry_answer(resp, attempt)`: decide from an answer whether to retry
    it, and after how long, before the status rules (for throttling
    reported inside a 200 answer). Asked only while a retry is left.
  - `on_answer(resp, attempt)`: see every answer, retried ones included.
  - `before_attempt(attempt)`: called right before each attempt, after the
    throttle wait.
  - `attempt_guard()`: a context manager (an async one for the async
    functions) entered right around each attempt's send and exited before
    any retry wait, so a lock that caps requests in flight is not held
    through back-offs.
  - `on_retry(event)`: replaces the WARNING line before a retry; it gets a
    `RetryEvent` (method, label, wait, attempt, attempts, reason, status,
    error).
  - `on_give_up(event)`: replaces the warning for a `Retry-After` longer
    than `max_retry_after`; it gets a `GiveUpEvent` (label, header,
    seconds, `max_retry_after`).
- `RetryEvent` and `GiveUpEvent`, frozen dataclasses exported from
  `wrapkit.http`.
- `BaseClient` / `AsyncBaseClient` hooks:
  - `_retry_policy`: the `RetryPolicy` of the instance, built after the key
    is resolved, so it can use attributes the subclass set before calling
    `super().__init__`. The `max_retries` and `retries="session"` options
    still apply to what it returns.
  - `_retry_answer`, `_on_answer`, `_on_retry` and `_on_give_up`, passed to
    the retry functions by `_send`. The defaults retry nothing more, do
    nothing, and log the same two warnings as 0.7.
  - `_no_attempts(label)`: the error to raise, without sending anything,
    when the policy has a negative `max_retries`. By default it returns
    `None` and the request is sent once, as before.
  - `_user_agent`: the User-Agent string, stored as `self.user_agent`.
  - `_attempt_guard`: the context manager `_send` holds around each
    attempt's send; a no-op `contextlib.nullcontext()` by default.
  - `_transport_error(exc, label)`: the error `_send` raises, `from None`,
    for a transport failure. By default the same masked copy as 0.7; a
    wrapper can return its own error, building the message with `_mask`.
  - `_key_header_for(path_or_url)`: the header that carries the key on a
    route (`key_header` by default; `None` sends no key), for APIs that
    want the key on some routes only, or under different names.
- `BaseClient` / `AsyncBaseClient` helpers: `_mask(text)` masks the key and
  every registered secret in any text; `_register_secret(value)` adds a
  second credential (a client ID, say) to what logs and errors mask.
- `announce_each_attempt` client setting: log the request line before every
  attempt, retries included, instead of once per `_send`.
- `_send` options `retry_policy` (a policy for one request, with the
  `max_retries` and `retries` options applied), `timeout` (a timeout for
  one request, such as a long download: seconds, or a `(connect, read)`
  pair) and `allow_redirects` (`allow_redirects` for requests,
  `follow_redirects` for httpx).
- A `connect_timeout` option, its class default `default_connect_timeout`
  and `self.connect_timeout`, all `None` by default. When set, `BaseClient`
  sends `(connect_timeout, timeout)` to requests and `AsyncBaseClient`
  sends `httpx.Timeout(timeout, connect=connect_timeout)`, and `repr`
  shows it. `timeout`, `default_timeout` and `self.timeout` keep their 0.7
  type, `float`.
- A `session` setter on both clients. The client never closes a session it
  was given or that was assigned. `BaseClient` closes a session it created
  when it is replaced; `AsyncBaseClient` raises `RuntimeError` rather than
  drop an `httpx` client it created that is still open (await `aclose()`
  first).
- `_policy`, `_throttle` and `_cache` are documented as stable for
  subclasses to read (never to assign), so a wrapper can offer its own
  read-only `retry`, `throttle` or `cache` properties.

### Changed

- `rate_limit` is an instance attribute with a class default rather than a
  `ClassVar`, so a subclass can set `self.rate_limit` before calling
  `super().__init__`. Setting it on the class works as before.
- `RetryPolicy` rejects a `growth` below 1 and a negative `backoff` with
  `ValueError`.

## [0.7.0] - 2026-12-16

Moving three wrappers onto `BaseClient` (a JSON-RPC client with no key, a POST
client with a streamed download, and a client with a key sent in a header)
showed that each still had to override private methods to keep its own
behaviour. These hooks and settings let such a client declare it instead.

### Added

- `BaseClient` / `AsyncBaseClient` settings:
  - `key_header`: send the API key in this request header (the key is still
    registered with the `RedactFilter` and masked in logs and errors).
  - `force_user_agent`: send the client's User-Agent even when the caller's
    session has its own (by default the caller's is kept, as in 0.6).
- `BaseClient` / `AsyncBaseClient` hooks, each documented with when to
  override it:
  - `_rate_limit`: the `RateLimit` for this instance. The API key is resolved
    before the throttle is built, so a client can pick a different limit when
    it has a key; `requests_per_second` is checked against that limit.
  - `_repr_fields`: the fields `repr` shows.
  - `_cache_key` and `_cacheable`: the cache key of a request, and whether an
    answer that passed `_check` is stored (to skip empty answers, say).
  - `_announce` is now a documented hook and receives the request body.
- `_send` options:
  - `throttle`: the throttle for this one request, for APIs that serve
    methods with different limits from one URL.
  - `log_label`: the name in the request log line; `label` still names the
    retry and answer lines.
  - `stream` (sync only): passes `stream=True` to requests, for downloads
    read in chunks; it cannot be combined with `cache`.
- `wrapkit.cache.cache_key`, `DiskCache.key`, and a `key=` argument on
  `DiskCache.path`, `get` and `put` for callers that build their own keys
  (checked so a key cannot leave the cache folder).
- Docstrings (`#:`) on the client settings attributes, so they read sensibly
  on a wrapper's API page.

### Changed

- README: each public wrapper in the list links to its documentation site.
- `cache=True` now caches any HTTP method, keyed by method, URL, parameters
  and body. In 0.6 it was ignored for anything but GET. GET keys are the same
  as in 0.6, so existing caches still hit.
- **Breaking** (for `BaseClient` subclasses):
  - `_json` is renamed `_decode_json`, with no alias. The short name clashed
    with helpers the wrappers already have.
  - `_check`, `_decode_json` and `_cacheable` take `requests.Response` on
    `BaseClient` and `httpx.Response` on `AsyncBaseClient`, so a sync client
    needs no httpx import or cast.
  - `_announce` overrides must accept the new `body` argument.
- `repr` shows `api_key=` only for clients that declare a key (`key_env`,
  `key_params` or `key_header`).
- Headers passed to `_send` replace the client's own whatever their case; a
  lowercase `user-agent` used to be sent next to the client's.
- `request_with_retries` closes a streamed answer it discards before a retry,
  so its connection is not held until garbage collection.

### Fixed

- The client cache no longer stores `Set-Cookie` or `Set-Cookie2` response
  headers, and drops them from entries written by 0.6, so session cookies are
  not kept on disk.
- The client cache stored each answer's URL as sent, so a key sent as a query
  parameter (`key_params`) was written to disk. The stored URL now leaves the
  key parameters out. Entries written by 0.6 keep theirs until they expire or
  the cache folder is cleared.

## [0.6.0] - 2026-12-15

### Added

- Documentation site built with Sphinx (`docs/`): installation, modules,
  usage, the wrapper layout, the list of wrappers, the API reference and this
  changelog. A Docs workflow builds it on every push and pull request, with
  warnings as errors, and publishes it to GitHub Pages from `main`.
- `wrapkit.client`: `BaseClient` and `AsyncBaseClient`, the client plumbing
  the 57 wrappers each wrote by hand. A subclass declares its distribution,
  project URL, rate limit, retry policy, logger, error class and key variables
  as class attributes, and gets: session ownership (`close`, `with`, only a
  session it created is closed); a User-Agent from the installed version, sent
  per request, so a caller's session gets it too; the throttle; an API key
  from the argument or the environment, registered with a `RedactFilter`,
  hidden in `repr` and masked in transport errors; an opt-in disk cache for
  GET; and `_send`, `_json` and an overridable `_check` that raises the error
  class with the service's message. `retries="session"` serves clients whose
  session retries through a urllib3 adapter. `error_text` and `is_challenge`
  are usable on their own. Wrappers adopt it one by one; nothing changes for
  wrappers that do not.
- `wrapkit.testing`: pytest fixtures and fakes for wrapper test suites, loaded
  with `pytest_plugins = ["wrapkit.testing"]` (the new `testing` extra installs
  pytest): fresh throttle state, recorded sleeps with a clock that advances,
  an isolated home folder, CLI logger resets, and `FakeResponse` /
  `FakeSession`. Test suites patched wrapkit's private names
  (`wrapkit.http._SHARED`, `wrapkit.http.time`) to do this, which tied 48
  suites to wrapkit's internals.
- `wrapkit.http`:
  - `request_with_retries` and `arequest_with_retries`, the retry loop for any
    HTTP method; `get_with_retries` and `aget_with_retries` now call them, with
    the same behaviour and log lines. Wrappers that POST had copied the loop.
  - `RetryPolicy.default_retry_after`, the wait for a retryable status that
    came without a usable `Retry-After` (off by default).
  - `Retry-After` values with a unit word (`30 sec`, `5s`, `10 seconds`) are
    read as seconds; they were ignored.
  - `ThrottledRetry` and `adapter_session`, for clients whose `requests`
    session retries through a urllib3 adapter: the retries follow a
    `RetryPolicy` and wait through a wrapkit `Throttle`.
- Four modules for the data platforms many sources publish on. Like
  `wrapkit.sdmx`, they send no request: they build URLs and query parameters,
  quote every value that goes into a URL or a query language so a user's input
  cannot change a query, and parse the answers into pandas frames, raising
  errors with the caller's exception class.
  - `wrapkit.statsuite`: SDMX REST services on the .Stat Suite NSI web service
    (OECD, ABS, Istat). Data, structure, dataflow-list and `availableconstraint`
    URLs; checked data, structure and availability parameters (`format` asks
    for SDMX-CSV with labels); `Accept` headers; a 404 `NoRecordsFound` read as
    "no data" and a 413 as "too large"; and the actual content constraint in
    force (`current_constraint_json`).
  - `wrapkit.odata`: OData 2, 3 and 4 JSON. System query options (`query`,
    `next_page`); `$filter` literals per version and checked property paths
    (`literal`, `path`, `compare`, `one_of`, `contains`, `all_of`, `any_of`);
    pages in the v4, v3 JSON light and v2/v3 verbose shapes (`parse_page`);
    `strip_metadata`, `to_frame` and `error_message`.
  - `wrapkit.ckan`: CKAN's Action API and DataStore. `action_url`, `unwrap`,
    `package_search_params` and `datastore_params` (checked against `MAX_ROWS`
    and `MAX_LIMIT`), `page_offsets`, PostgreSQL quoting for
    `datastore_search_sql` (`sql_literal`, `sql_identifier`), `packages_frame`,
    `resources_frame`, and `parse_datastore`, which types the columns from
    their declared types.
  - `wrapkit.opendatasoft`: Opendatasoft's Explore API v2.1. Catalog, dataset,
    records and exports URLs; `records_params` and `export_params` from a
    `Query`, checked against the documented limits; ODSQL quoting (`field`,
    `literal`, `date_range`); paging within the records endpoint's
    10,000-row window (`pages`, `needs_export`); and parsers of records,
    catalog pages, JSON exports and error payloads.

### Fixed

- `write_frame` refuses Excel output to a `.xls` name with a `ValueError`.
  Since 0.4.1 it wrote an `.xlsx` workbook under that name, which Excel warns
  about when the file is opened; before 0.4.1, pandas refused the name.

### Changed

- README: the layout every wrapper follows, all 57 wrappers (the 56 built
  on wrapkit and `worldbank-commodities-client`, which shares their layout),
  with links to the public ones, and Docs and zizmor badges. The versioning
  note now describes the PyPI minor range wrappers depend on, not git tags.
- Pre-commit hooks are pinned to commit SHAs, with ruff and codespell at the
  versions in `uv.lock`. The mypy hook now runs `uv run mypy` in the project
  environment; the isolated hook environment lacked pytest and failed on the
  tests. New hooks check `pyproject.toml` (validate-pyproject), that `uv.lock`
  is current (uv-lock) and the GitHub workflows (zizmor, actionlint,
  check-github-workflows).
- `.gitattributes` keeps line endings LF in the repository; `.editorconfig`
  and a pull-request template are added.

### Security

- The workflows' `actions/checkout` steps no longer leave the job's GitHub
  token in the checkout (`persist-credentials: false`); no job pushes. CI's
  token is read-only (`permissions: contents: read`), and
  `astral-sh/setup-uv` is pinned to the v10.4.2 commit.
- Dependabot proposes only releases at least seven days old (`cooldown`);
  security updates are not delayed.

## [0.5.0] - 2026-12-11

### Added

- `wrapkit.sdmx`: the SDMX parsing the ECB, BIS and OECD wrappers each
  carried. Period labels (`period_start`, `parse_period`, `period_after`,
  `period_bound`), dataflow references and keys (`FlowRef`, `parse_flow`,
  `build_key`, `key_text`), structure messages in SDMX-ML 2.1 and SDMX-JSON
  (`parse_dataflows_xml`/`_json`, `parse_structure_xml`/`_json`, `Structure`,
  `Component`, `Availability`, `concept_name`), SDMX-CSV 1.0 and 2.0
  (`read_csv`, `csv_columns`, `typed_frame`, `spread_attributes`,
  `with_dates`) and the reshapes (`to_tidy`, `to_wide`, `deleted`, `live`,
  `unit_label`). It sends no request. Errors name the service and use the
  caller's exception class when given (`source=`, `error=`). On the saved
  answers in the three wrappers' test fixtures it gives the same frames and
  structures as their own code.

## [0.4.1] - 2026-12-11

### Security

- `write_frame` stored Excel text that starts with `=` as a live formula
  (openpyxl, and xlsxwriter when installed, both do this), so a value from an
  API such as `=HYPERLINK(...)` would run when the file was opened. Such text
  is now stored as text, in cells and headers. The Excel engine is fixed to
  openpyxl, a dependency; pandas no longer switches to xlsxwriter when it is
  installed.
- `configure_logging`'s console and file handlers now apply the package
  logger's `RedactFilter`s themselves. A logger's filters skip records from its
  child loggers, so a key logged on `<package>.client` reached `--log-file`
  and the console unmasked.
- `cli.run` now also catches errors outside `expected` (not `SystemExit` or
  `KeyboardInterrupt`): it logs the traceback at DEBUG, prints it to stderr
  masked like the log, and exits 1. Before, such an error reached Python's own
  handler, which printed any key in its URL in clear. **Behaviour change:**
  `run` now raises `SystemExit(1)` for these errors instead of letting the
  original exception propagate; the process exit code is 1 either way.
- The publish workflow runs only for a published release: the manual trigger,
  which could upload from any branch and skipped the version check, is gone.
  Both workflows pin their actions to commit SHAs instead of movable tags.

## [0.4.0] - 2026-12-05

### Added

- Published on PyPI (`pip install wrapkit`), through a release-triggered
  Trusted Publishing workflow. Package metadata gained classifiers and
  changelog/issues links.

### Changed

- **Breaking:** Python 3.12 is now the minimum supported version (3.10 reached
  end of life in October 2026); 3.10 and 3.11 users keep the last release that
  supports them (0.3.1). CI runs on 3.12 and 3.13.
- Lock refreshed; soupsieve 4.x (security fixes).

## [0.3.1] - 2026-12-05

### Fixed

- Two `AsyncThrottle`s with the same `key` in one event loop each had their
  own asyncio lock, so two clients of one provider could send at the same
  instant. The lock now lives in the key's shared state, one per loop.
- Two throttles with the same `key` and a `per_day` limit each loaded their
  own daily ledger, so they counted separately and overwrote each other's
  file. The key now has one ledger; if their daily limits differ, the
  stricter one applies.

## [0.3.0] - 2026-12-05

### Added

- `RateLimit`: a provider's published request limit (`requests_per_second`,
  `per_minute`, `per_hour`, `per_day`) and its `source`. Its `interval` is the
  strictest spacing of the first three, so no window can be exceeded;
  `describe()` renders it for READMEs and errors.
- `Throttle(..., limit=, key=, ledger_dir=)` and `AsyncThrottle` enforce a
  `RateLimit` strictly: `requests_per_second` may only slow the client down
  (asking for more raises the new `RateLimitError`), and `None` or `0` means
  the limit's own rate instead of no throttle. Throttles with the same `key`
  share one request history across instances and threads (now thread-safe).
  `per_day` is a rolling 24-hour count kept in
  `~/.cache/wrapkit/rate_limits/<key>.json`; once used up the throttle raises
  the new `QuotaExhausted` before any request is sent. Without `limit`,
  `Throttle` behaves as before.

### Fixed

- A server's `Retry-After` is no longer cut to `max_wait` (30 s), which made
  clients retry before the server allowed: a 60-second block (GIE, FRED, SSB)
  was retried after 30 s, restarting the block. `RetryPolicy` gains
  `max_retry_after` (default 120 s): a numeric `Retry-After` on a 429 or 503 is
  waited out in full up to that value. A longer one ends the retries:
  `get_with_retries` and `aget_with_retries` return that answer at once and log
  a warning, instead of coming back early. `max_wait` now caps only the
  backoff. New helpers `RetryPolicy.retry_after` and `RetryPolicy.gives_up`.

## [0.2.10] - 2026-11-18

### Fixed

- `DiskCache.get` treats an entry whose file time is ahead of the clock as
  expired. With a positive TTL it used to serve such an entry as fresh until
  the clock passed the file time plus the TTL. A file dated a day ahead (by
  clock skew on a shared cache, or set by anyone who can touch the entry)
  stayed fresh for a day plus the TTL. 0.2.8 fixed this for a TTL of zero
  only. The age is now taken in whole nanoseconds, so an entry read right
  after it is written is never mistaken for one dated ahead. An entry with a
  future time is fetched again and rewritten, and logs `Cache expired`.

## [0.2.9] - 2026-11-18

### Security

- `RedactFilter.install()` now also attaches to `urllib3.connection`,
  `urllib3.poolmanager`, `httpcore.http11` and `httpcore.http2`. urllib3 2.x
  logs the full request URL, query included, at WARNING when a response's
  headers fail to parse (and at INFO when a `PoolManager` follows a
  redirect), and httpcore logs response headers at DEBUG, where a redirect's
  `Location` can repeat the query. A logger's filters only run on records
  created on that logger, so those records reached root, `urllib3` or
  `httpcore` handlers with the key in clear text even with the filter
  installed as documented. `HTTP_LOGGERS` keeps its first three names and
  order and gains the four new ones; a wrapper test that checks its exact
  contents will see the difference.
- `run()` now masks the `Error: <message>` line it prints for an expected
  error with every `RedactFilter` attached to the `logger` it is given (for a
  `LoggerAdapter`, the logger it wraps), as the DEBUG record of the same
  error already was. A `requests` error quotes the request URL (connection
  refused, timeout, DNS, proxy or TLS failure, or `raise_for_status()`), so
  with the key in the query string the line printed it in clear. It now shows
  `api_key=***`. Wrappers wired as the README shows need no change; a filter
  on a parent logger or a handler is not used. A message without a secret is
  printed exactly as before.
- `DiskCache.put` now writes through a temp file created exclusively by
  `tempfile.mkstemp` under a random name, instead of the guessable
  `<entry>.<pid>.tmp` opened with a truncating open. Anyone who could write
  the cache directory could plant a link at the old name and make the write
  overwrite the link's target with the caller's privileges, and two puts of
  the same key in one process could break each other. On POSIX, entries are
  now created with mode `0o600` (owner only) instead of `0o666 & ~umask`, so
  a cache directory shared between accounts no longer exposes them to the
  others. `DiskCache.get` treats an entry that is not a regular file (a
  symlink, FIFO or directory) as a miss instead of following or opening it.
  Entry names, their JSON bytes and the atomic swap are unchanged.

### Fixed

- On Windows, a clone whose path has non-ASCII characters (such as
  `C:\Users\João\...`) left `wrapkit` unimportable when `uv sync` built the
  environment on Python 3.10 or 3.11, which read the editable install's `.pth`
  file in the ANSI code page. The development environment now defaults to
  Python 3.12 (`.python-version`), which reads it as UTF-8. CI still runs the
  checks on 3.10 to 3.13. The README gives workarounds for 3.10 and 3.11.

## [0.2.8] - 2026-11-07

### Changed

- `snake` drops accents and spells out German letters instead of turning
  them into underscores: `Região` becomes `regiao` (was `regi_o`), `Größe`
  `groesse` (was `gr_e`). Other letters, such as `ø`, are kept. Column names
  that had such letters change in the wrappers that use `snake`.

### Fixed

- `RedactFilter` now also masks secrets in a record's traceback and stack,
  not only its message. `run()` logs every expected error with its
  traceback, and a `requests` error quotes the full URL, so an API key in
  the query string reached `--log-file` in clear text. A traceback that held
  a secret is kept as cleaned text only (the record's `exc_info` is
  cleared); one without a secret is left as it was.
- `key_strings` (and so `select_new` and `upsert`) now keeps a date's time
  zone and fraction of a second in the key. Times with a zone are keyed in
  UTC, so the two 02:00 hours of the night DST ends no longer share a key,
  and neither do two stamps in the same second; `upsert` used to keep one
  row and drop the other. `upsert` now also reads back stored times with
  mixed UTC offsets (both sides of a DST change) and returns them in the
  fresh column's zone. Naive whole-second dates key exactly as before.
- `read_existing(text_cols=...)` keeps a missing value missing. On pandas
  before 3 it became the text `"nan"`, which never matched the fresh row's
  key again, so `select_new` returned that row as new on every run.
- `AsyncThrottle` works under more than one event loop. Its lock used to
  belong to the first loop it queued callers in, so a client reused under a
  second `asyncio.run()` raised `RuntimeError` on its next burst of requests.
- `period_start` and `period_end` read the SDMX month spelling `2024-M06`
  (also `2024M06`, `2024-M6`, `2024m6`) as June 2024. pandas read it as
  `2024-01-01 00:00:06`, so an `end` bound silently kept only January 1.
  Other year-plus-code labels that are not supported (`2024-M13`,
  `2024-S1`, `2024-W23`) now raise `ValueError` instead of being read as a
  time of day.
- `DiskCache` with `ttl_seconds=0` (or less) never serves an entry. A file
  written a moment ago could carry a time a hair ahead of the clock, and the
  negative age counted as fresh.
- `literal_keeping_codes` no longer quotes the zero-led parts of a date or a
  time: `2024-01-15` used to arrive as `2024-'01'-15`, `06/2024` as
  `'06'/2024`. Codes such as `01` are still kept as text.
- `resolve_out` keeps `./data.csv` (or `.\data.csv`) in the current
  directory, as its docstring says; only a bare name goes to `outputs/`.
- `get_with_retries` and `aget_with_retries` no longer retry a failed
  certificate check (an `SSLError` is a `ConnectionError`), which used to
  cost about 15 s of backoff before the same error. Other SSL errors, such
  as a dropped handshake, are still retried.

## [0.2.7] - 2026-11-07

### Fixed

- `period_start` and `period_end` now read month labels in any common
  spelling (`2024-6`, `2024/06`, `06/2024`, `2024.06`, `Jun 2024`) as the
  whole month. They used to fall through to `pandas.Timestamp`, which reads
  them as the month's first day, so an `end="2024-6"` bound stopped on
  June 1 instead of covering June. `2024-06`, `202406`, years, quarters and
  full dates behave as before.

## [0.2.6] - 2026-11-04

### Fixed

- `read_existing` now reads stored numbers back exactly. Before pandas 3.1,
  `pd.to_numeric` parsed about one full-precision float in eight one unit in
  the last place off the value `to_csv` wrote, so `select_new` counted those
  unchanged rows as revisions and `update_csv` rewrote them on every run
  (pandas 2.3, which Python 3.10 gets, and 3.0). Floats are now parsed with
  `float`; integers and text that is not a number are handled as before.

## [0.2.5] - 2026-11-04

### Fixed

- `key_strings` (and so `select_new` and `upsert`) now writes a whole
  number spelled as a decimal as an integer: `110.0` and `110` give the same
  key. pandas spells a number by its column's dtype, and a numeric key column
  turns float when a fetch has a gap in it, so the same key used to read
  `110` in one run and `110.0` in the next (or in the stored CSV). A revised
  row was then added next to the old one instead of replacing it. Codes
  without a decimal point, such as `"01"`, are unchanged; a text key spelled
  `"110.0"` now also matches `"110"`.

## [0.2.4] - 2026-11-04

### Fixed

- `read_existing` no longer turns codes such as `"NA"` (Namibia,
  Netherlands Antilles), `"None"` or `"null"` into missing values when it
  reads a stored CSV. Only an empty field counts as missing now. Before,
  those rows lost their key, so every update re-added them as new and the
  file gained a duplicate row with a blank key.
- `select_new` no longer crashes with "Cannot mask with non-boolean array
  containing NA" when a compared column is a nullable dtype and one side is
  `<NA>`, for example a unit or flag that appears or disappears. That change
  now counts as a revision.
- `DiskCache.put` writes through a temp file and `Path.replace`, so an
  interrupted write no longer leaves a truncated entry. `DiskCache.get`
  treats an entry it cannot decode as a miss rather than raising on every
  call until the TTL runs out.

## [0.2.3] - 2026-11-04

### Changed

- `.gitignore` now also ignores LaTeX build files (`*.aux`, `*.log`,
  `*.synctex.gz`, `*.fdb_latexmk` and the like) and Jupyter checkpoints
  (`.ipynb_checkpoints/`). No change to the package.

## [0.2.2] - 2026-11-03

### Added

- `snake(name, acronyms=True)` keeps a run of capitals as a word of its own:
  `GDPValue` becomes `gdp_value` and `isCAMRelevant` `is_cam_relevant`. The
  default is unchanged (`gdpvalue`).
- `upsert(..., numeric_cols=[...])` sorts those columns as numbers, so `9`
  comes before `10` even when the stored rows were read back as text. Other
  sort columns are still compared as text.

### Fixed

- `read_existing` treats a zero-byte CSV as no prior extract. Before, pandas
  raised `EmptyDataError` on it.
- `select_new` and `key_strings` build their work frames in one step, and
  `read_existing` returns a consolidated frame after parsing a CSV. With more
  than about 100 value columns, pandas warned about a fragmented frame, an
  error under a warnings-as-errors test setup.

## [0.2.1] - 2026-11-02

### Fixed

- `RedactFilter.redact` masks registered secrets longest first. Before, a
  secret that contains a shorter registered one (a password that includes the
  user name) could be masked in pieces, leaving a fragment in the log line.
- `configure_logging` accepts a non-string level and rejects it with its usual
  `ValueError`. Fire turns `--log-level 10` into an int, which used to crash on
  `.upper()`.
- `wrapkit.cli.run` returns what the command returned, as `fire.Fire` does, so
  a wrapper whose `main()` passes that value on can use it.

## [0.2.0] - 2026-11-01

### Added

- `wrapkit.cli.run` takes `error_prefix` (default `"Error"`) and
  `failure_message` (default `"Command failed"`), so a CLI in another language
  prints and logs its own words (ine-pt-api uses Portuguese). The
  defaults keep 0.1.0's output.

### Changed

- `pre-commit` is no longer a dev dependency: run the hooks with
  `uvx pre-commit` (for example `uvx pre-commit install`). This drops
  `virtualenv` and `filelock` from `uv.lock`; filelock has no patched release
  for Python 3.10.

## [0.1.0] - 2026-11-01

### Added

- `wrapkit.log`: package logger, CLI console and file handlers, plain-text file
  tracebacks, secret redaction on the HTTP loggers.
- `wrapkit.cache`: `DEFAULT_CACHE_DIR`, `resolve_cache_dir`, `cache_path`,
  `DiskCache`.
- `wrapkit.http`: `RetryPolicy`, `get_with_retries`, `aget_with_retries`,
  `Throttle`, `AsyncThrottle`, `user_agent`.
- `wrapkit.frames`: tidy-shape helpers, `as_polars`, `snake`, `period_start`,
  `period_end`.
- `wrapkit.incremental`: `key_strings`, `select_new`, `read_existing`, `upsert`.
- `wrapkit.io`: `write_frame`, `frame_format`.
- `wrapkit.cli`: `resolve_out`, `as_text`, `bind_bool_flags`,
  `literal_keeping_codes`, `set_parse_fns`, `run`.

[Unreleased]: https://github.com/hmorao95/wrapkit/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/hmorao95/wrapkit/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/hmorao95/wrapkit/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/hmorao95/wrapkit/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/hmorao95/wrapkit/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/hmorao95/wrapkit/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/hmorao95/wrapkit/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/hmorao95/wrapkit/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/hmorao95/wrapkit/compare/v0.2.10...v0.3.0
[0.2.10]: https://github.com/hmorao95/wrapkit/compare/v0.2.9...v0.2.10
[0.2.9]: https://github.com/hmorao95/wrapkit/compare/v0.2.8...v0.2.9
[0.2.8]: https://github.com/hmorao95/wrapkit/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/hmorao95/wrapkit/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/hmorao95/wrapkit/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/hmorao95/wrapkit/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/hmorao95/wrapkit/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/hmorao95/wrapkit/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/hmorao95/wrapkit/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/hmorao95/wrapkit/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/hmorao95/wrapkit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hmorao95/wrapkit/releases/tag/v0.1.0
