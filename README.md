# wrapkit

[![PyPI](https://img.shields.io/pypi/v/wrapkit.svg)](https://pypi.org/project/wrapkit/)
[![CI](https://github.com/hmorao95/wrapkit/actions/workflows/ci.yml/badge.svg)](https://github.com/hmorao95/wrapkit/actions/workflows/ci.yml)
[![Docs](https://github.com/hmorao95/wrapkit/actions/workflows/docs.yml/badge.svg)](https://github.com/hmorao95/wrapkit/actions/workflows/docs.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2a6db2.svg)](https://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![zizmor](https://img.shields.io/badge/%F0%9F%8C%88-zizmor-white?labelColor=white)](https://zizmor.sh/)
[![Keep a Changelog](https://img.shields.io/badge/changelog-Keep%20a%20Changelog-orange.svg)](https://keepachangelog.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/license/mit)

Shared infrastructure for my data-API wrappers (`pyeia-client`, `entsoe-api`,
`ine-pt-client` and [the rest](#wrappers-built-on-wrapkit)). Each wrapper used to
carry its own copy of the same plumbing; `wrapkit` holds it once, so a fix lands
in one place.

It holds only generic, secret-free code. Endpoints, parsing of a single
source's formats and each wrapper's public API stay in the wrapper. What many
sources share lives here: the SDMX standard, and the request building and
answer parsing of the platforms they publish on (.Stat Suite, OData, CKAN,
Opendatasoft), never the requests themselves.

Documentation: <https://hmorao95.github.io/wrapkit/>

## Install

<!-- docs-install-start -->

From PyPI:

```bash
pip install wrapkit
```

In a wrapper's `pyproject.toml`:

```toml
dependencies = ["wrapkit>=0.10,<0.11"]
```

Releases before 0.4.0 exist only as git tags; a pinned tag still works:

```toml
dependencies = ["wrapkit @ git+https://github.com/hmorao95/wrapkit@v0.3.1"]

[tool.hatch.metadata]
allow-direct-references = true
```

A package that depends on wrapkit by git URL cannot be uploaded to PyPI (PyPI
rejects direct references); depend on the PyPI release instead.

wrapkit requires Python 3.12 or newer. In a clone, `uv sync` uses Python 3.12,
set in `.python-version` (uv downloads it if needed).

<!-- docs-install-end -->

## Modules

<!-- docs-modules-start -->

| Module | What it gives a wrapper |
|---|---|
| `wrapkit.log` | `package_logger`, `configure_logging` (colored stderr console, plain DEBUG log file), `PlainFormatter`, `RedactFilter` (masks a key's query parameter and registered secrets on the `urllib3`/`httpcore`/`httpx` loggers), `loggable` |
| `wrapkit.cache` | the `DEFAULT_CACHE_DIR` sentinel, `resolve_cache_dir` (`None` or `""` = no cache), `cache_path` and `DiskCache` (JSON files named by a digest that leaves secrets out, written through an exclusive temp file) |
| `wrapkit.http` | `RetryPolicy` (429/5xx and transport errors, doubling backoff with jitter, `Retry-After` in seconds (`30`, `30 sec`) honoured in full up to `max_retry_after`, then no early retry; `default_retry_after` for a 429 without one; capped backoff; `growth` for another backoff base (below 1 for a shrinking one), `retry_after_floor` to wait at least the backoff, `transport_errors`, `transport_exclude` and `retry_certificate_errors` for which transport errors are retried, `answer_retries` for a budget of its own for the retries `retry_answer` asks for, and `wait` / `retry_after` overridable in a subclass for other backoff shapes), `request_with_retries` / `get_with_retries` (requests, any method) and `arequest_with_retries` / `aget_with_retries` (httpx), with callbacks to retry an answer by its content (`retry_answer`, which may return an `AnswerRetry` that starts the attempt count afresh), refuse a transport retry error by error (`retry_error`), see every answer (`on_answer`), word or drop the DEBUG line of each answer (`describe_answer`), act before each attempt (`before_attempt`), hold a lock around each send but not its back-off (`attempt_guard`) and replace the retry and give-up warnings (`on_retry` with a `RetryEvent` whose `kind` tells a status, transport or answer retry apart, `on_give_up` with a `GiveUpEvent`, also told with `last=True` of a long `Retry-After` on the last attempt when `give_up_on_last` is set), `ThrottledRetry` / `adapter_session` (the same policy and throttle for clients whose `requests` session retries through a urllib3 adapter; or urllib3's own rules plus the throttle with `ThrottledRetry.from_args` / `adapter_session(retry_args=...)`, `refused` statuses never retried, session `headers`, `throttle_redirects`), `gate_session` (make the retries and redirects of a caller's session wait on a throttle, keeping its retry settings) and `RedirectGate`, `RateLimit` (a provider's published limit and its source), `EndpointLimit` (one endpoint's limit, its key, whether it also counts against the API's budget, and whether it is chosen by URL or by name only), `Throttle` / `AsyncThrottle` (strict: never faster than a `RateLimit`, shared by key across clients and threads, rolling daily quota kept on disk, `within` an outer throttle for an endpoint inside an API's budget), `RateLimitError`, `QuotaExhausted`, `user_agent` |
| `wrapkit.client` | `BaseClient` / `AsyncBaseClient`: the plumbing a wrapper client repeats, declared with class attributes. Session ownership (`close`, `with`), User-Agent from the installed version (`force_user_agent` to keep it over a caller's session, `session_user_agent` to set it on a session the client creates), throttle and retry policy (chosen per instance with `_rate_limit` / `_throttle_key` / `_retry_policy`, read again for each request with `live_retry_policy`, or a `rate_limit` set on the instance, or per request with `_send(throttle=..., retry_policy=...)`; per-endpoint limits declared in a `rate_limits` table of URL prefixes, paths or names, matched by longest prefix, each built lazily with its own key, chosen per instance with `_rate_limits`, by name with `_send(throttle="name")`, or from an overridden `_throttle_for` with `_endpoint_throttle`), retry hooks (`_retry_answer`, `_retry_error`, `_on_answer`, `_describe_answer`, `_on_retry`, `_on_give_up`, `_no_attempts`, `_attempt_guard`, `announce_each_attempt`, or `announce_retry_kinds` for the retry kinds after which the request line is logged again), an API key from the argument or environment variables, sent as a query parameter or in a `key_header` (chosen per route with `_key_header_for`; masked in logs, hidden in `repr` (under `key_repr_name`), masked in transport errors, whose original is neither their cause nor their context (`chain_transport_cause` raises them from a masked copy of its causes, `TransportCause`), or replaced by the wrapper's own error with `_transport_error`; `_register_secret` masks another credential, `_mask` masks them in any text), a timeout in seconds with an optional separate `connect_timeout`, a `session` that can be replaced, a `_user_agent` hook, an opt-in disk cache for any method (`_cache_key`, `_cacheable`; response cookies are never stored), streamed downloads (`stream=True`, sync), `_send(allow_redirects=..., timeout=...)`, and the hooks `_send`, `_check`, `_decode_json`, `_announce` and `_repr_fields`, typed per HTTP library (`retries="session"` for adapter sessions; `retries="adapter"` on `BaseClient` mounts a throttled urllib3 retry on the client's own session, from `adapter_retry_args` or the policy, with `retry_methods`, `adapter_raise_on_status`, `retry_class`, `refused_statuses`, `throttle_redirects`, `caller_session="gate"` for a caller's session and the `_adapter_throttle` hook). `session_headers` are set on a session the client creates. `_policy`, `_throttle` and `_cache` are stable for subclasses to read. `SETTINGS_ATTRIBUTES` names the settings attributes, in the order of the `:exclude-members:` line the module docstring recommends for a subclass's API page. `error_text` and `is_challenge` work without the classes |
| `wrapkit.testing` | Fixtures and fakes for wrapper test suites (`pytest_plugins = ["wrapkit.testing"]`, needs the `testing` extra or pytest): `wrapkit_fresh_throttles`, `wrapkit_sleeps` (no real sleeps, a clock that advances; urllib3's retry waits included, so adapter-mode tests assert exact waits), `wrapkit_http_server` (a `ScriptedServer` on `127.0.0.1` answering from a script of `reply(status, body, headers)`, recording each `ReceivedRequest`), `isolated_home`, `cli_logger_fixture` / `reset_cli_logger`, `reset_throttles`, `FakeResponse` and `FakeSession`. Test suites use these instead of wrapkit's private names |
| `wrapkit.layout` | `python -m wrapkit.layout check [PATH]`: checks a wrapper repository against the shared layout (files, package modules, the README layout section, the wrapkit range stated in the docs, versions, CHANGELOG headings and links, badges against `STANDARD_BADGES`, the client's `:exclude-members:` line, pyproject settings, CI and pre-commit), with `--select` / `--ignore`, `--strict`, `--release [VERSION]`, text, JSON or GitHub annotation output, and exceptions with a reason in `[tool.wrapkit.layout]`. Standard library only; it reads the files `git ls-files` lists and never imports the checked package. `check` runs it from Python; `RULES` and `CONFIG_KEYS` list the rules and settings |
| `wrapkit.frames` | `tidy_frame` / `empty_tidy` (date, dimensions, value, unit), `as_polars`, `snake`, `period_start` / `period_end` (an end at year, quarter or month precision, such as `2024`, `2024-Q2`, `2024-06` or `Jun 2024`, covers the whole period) |
| `wrapkit.incremental` | `key_strings`, `select_new`, `read_existing`, `upsert`: the pieces of `new_observations` and `update_csv`; `upsert(..., revisions="keep")` keeps every revised value with its `vintage`, `as_of` rebuilds the data as known at a date, and `revision_report` lists each revision |
| `wrapkit.io` | `write_frame` (CSV, Excel, Parquet or JSON by extension; the same bytes on every run and OS, written atomically, with `record=` a provenance record beside the file) and `frame_digest` (a hash of a frame's content that ignores file format, row and column order) |
| `wrapkit.provenance` | `Retrieval` (one answer: method, URL and parameters without the key, status, time, SHA-256 of the body, `Last-Modified`, `ETag`, source, client), `Recorder` and `session_recorder` (logs that every client writes to), `attach` / `retrievals_of` (records carried by a frame), `write_record` / `read_record` (the `<file>.provenance.json` written next to a dataset) and `environment` |
| `wrapkit.snapshot` | `Snapshot`: an archive of raw answers a client records to (`WRAPKIT_SNAPSHOT=record`) and replays from (`WRAPKIT_SNAPSHOT=replay`) without the network or an API key, in `WRAPKIT_SNAPSHOT_DIR`; `SnapshotMiss`; `python -m wrapkit.snapshot list|verify DIR` |
| `wrapkit.cli` | `resolve_out`, `as_text`, `bind_bool_flags`, `literal_keeping_codes`, `set_parse_fns`, and `run` (short `Error: ...` line, masked by the logger's `RedactFilter`, and exit 1 for expected errors) |
| `wrapkit.sdmx` | SDMX parsing without requests: period labels, `FlowRef` / `parse_flow` / `build_key`, SDMX-ML and SDMX-JSON structure messages (`parse_structure_xml` / `parse_structure_json`, with availability from the "actual" content constraint), SDMX-CSV 1.0 and 2.0 to a typed long frame (`typed_frame`, attribute rows spread over observations, deletions kept), and `to_tidy` / `to_wide` |
| `wrapkit.statsuite` | Requests to SDMX REST services on the .Stat Suite NSI web service (OECD, ABS, Istat), built on `wrapkit.sdmx`: checked data, structure, dataflow-list and `availableconstraint` URLs (`data_url`, `structure_url`, `dataflows_url`, `availability_url`), checked query parameters (`data_params`, `structure_params`, `availability_params`), the `Accept` headers, the 404 `NoRecordsFound` ("no data") and 413 ("too large") answers (`answer_text`, `no_data`, `too_large`, `error_text`), and the actual content constraint in force (`current_constraint_json`) |
| `wrapkit.odata` | OData 2, 3 and 4 JSON without requests: system query options as (name, value) pairs (`query`, `next_page` for `$top`/`$skip` paging), `$filter` building with literals quoted for the version and property paths checked (`literal`, `path`, `compare`, `one_of`, `contains`, `all_of` / `any_of`), one page in any JSON shape (`parse_page`: rows, next link, count), rows without metadata (`strip_metadata`, `to_frame`) and error payloads (`error_message`) |
| `wrapkit.ckan` | CKAN Action API and DataStore without requests: `action_url`, `unwrap` (the `success`/`result`/`error` envelope), `package_search_params` / `datastore_params` (limits checked against `MAX_ROWS` / `MAX_LIMIT`), `page_offsets`, `sql_literal` / `sql_identifier` (PostgreSQL quoting for `datastore_search_sql`), `packages_frame` / `resources_frame`, and `parse_datastore` (a `DatastorePage` with a frame typed from the declared field types, the total, the next link and SQL truncation) |
| `wrapkit.opendatasoft` | Opendatasoft Explore API v2.1 portals without requests: catalog, dataset, records and exports URLs, `records_params` / `export_params` from a `Query` (checked against the documented limits), ODSQL quoting (`field`, `literal`, `date_range`), records paging within the 10,000-row window (`pages`, `needs_export`), and parsers of records, catalog pages, JSON exports (typed by `field_types`) and error payloads (`raise_for_error`) |

The SDMX and platform modules (`sdmx`, `statsuite`, `odata`, `ckan`,
`opendatasoft`) send no request: a wrapper builds the URL and parameters with
them, fetches the answer with `wrapkit.http` and hands it back to be parsed.
They know no service's address, quote every value that goes into a URL or a
query language, so a user's input cannot change a query, and raise errors with
the wrapper's own exception class, naming its service.

<!-- docs-modules-end -->

## Example

<!-- docs-usage-start -->

A wrapper's client subclasses `wrapkit.client.BaseClient`, declares what is
specific to its API as class attributes, and sends every request through
`_send`:

```python
from typing import Any

from wrapkit import http, log
from wrapkit.client import BaseClient


class ExampleError(Exception):
    """Raised for an error answer from the API."""


class ExampleClient(BaseClient):
    distribution = "example-client"
    project_url = "https://github.com/example/example-client"
    default_base_url = "https://api.example.org/v1"
    # The provider's published limit, with where it is stated.
    rate_limit = http.RateLimit(
        per_minute=30, per_day=500, source="https://api.example.org/docs/limits"
    )
    logger = log.package_logger("example_client")
    error_class = ExampleError
    key_env = "EXAMPLE_API_KEY"
    key_params = ("api_key",)

    def series(self, code: str) -> Any:
        params = [("code", code), ("api_key", self._require_key())]
        resp = self._send("GET", "series", params=params, label=code)
        return self._decode_json(resp, code)


with ExampleClient(requests_per_second=0.5) as client:
    data = client.series("ABC")
```

The client gets a session it closes on exit, a User-Agent naming
`example-client` and its installed version, a timeout, the throttle and the
retries (429, 5xx and network errors, honouring `Retry-After`). The key comes
from the `api_key` argument or `EXAMPLE_API_KEY`, and is masked in log lines,
in `repr` and in error messages. An error status is raised as `ExampleError`.
Answers are cached on disk only if the caller passes a `cache_dir`. Where an
API differs, the subclass overrides a documented hook (`_check`,
`_decode_json`, `_retry_answer` and the others the `wrapkit.client` module
lists) rather than `_send`.

### Request limits

Every wrapper defines its provider's limit as a `RateLimit`, so the code
enforces what its README states. A caller may slow down
(`requests_per_second=0.5`) but never go faster: that raises
`RateLimitError`, and `None` means "as fast as the limit allows". Every client
of the same host shares one budget. `per_day` raises `QuotaExhausted` once it
is used up, counted over a rolling 24 hours in `~/.cache/wrapkit/rate_limits`. Where a provider
publishes no number, the wrapper picks a conservative rate and says so in
`source` ("no published limit"). A robots.txt `Crawl-delay` counts as a limit.
The ledger of daily quotas is not locked between processes running at the same
time; within one process the count is exact.

### Reproducible data builds

Every answer a client receives is recorded as a
`wrapkit.provenance.Retrieval`: the method, the URL and parameters without
the key, the status, when it was fetched, the SHA-256 of the body and the
provider's `Last-Modified` and `ETag`. A cached or replayed answer keeps the
time it was first fetched. The records go to the client's `recorder` and to
`session_recorder()`, which every client in the process shares. That works
with any wrapper, including one that builds its clients internally:

```python
from wrapkit import io, provenance

log = provenance.session_recorder()
mark = log.mark()
frame = some_wrapper.series("ABC")  # any wrapper built on wrapkit
io.write_frame(frame, "data/abc.csv", record=log.since(mark))
```

This writes `data/abc.csv` and `data/abc.csv.provenance.json`. The record
holds the requests behind the file, the SHA-256 of the file and of its
content (`frame_digest`, which ignores file format, row and column order),
the row count and column types, and the Python and package versions. A
replication package's README can cite the sources with their access dates
from it, and a later build can tell from the hashes whether a provider has
revised the data.

`write_frame` writes the same bytes for the same data on every run and
operating system: `\n` line endings in CSV, no write time in gzip headers,
fixed timestamps inside Excel files. Parquet and Excel bytes also depend on
the pyarrow and openpyxl versions, which is why the record keeps
`frame_digest`.

A snapshot keeps the raw answers themselves. Build the data once with

```bash
WRAPKIT_SNAPSHOT=record WRAPKIT_SNAPSHOT_DIR=snapshot python build_data.py
```

and every answer is fetched afresh (the cache is not read) and stored in
`snapshot/`. With `WRAPKIT_SNAPSHOT=replay` the same script runs with no
network and no API key, gets byte-identical answers, and stops with
`SnapshotMiss` at a request the snapshot does not hold. A client takes a
`snapshot=Snapshot(directory, mode)` option too. `python -m wrapkit.snapshot
verify snapshot` checks every stored answer against its hash. Check the
provider's terms before publishing a snapshot: some forbid redistributing
their data. In that case, ship only the provenance records, so that a
replicator who fetches the data again can check it against the hashes.

Statistics offices revise published values. By default `upsert` replaces a
revised row, so a stored extract always holds the latest values. With
`revisions="keep"` it keeps every value ever fetched instead: a row is
added only when its key is new or its values changed, stamped with a
`vintage` column (when it was fetched). Repeated updates of one CSV then
build a vintage dataset, even for a source that publishes none:

```python
from wrapkit import incremental

stored = incremental.read_existing("data/gdp.csv", fresh, ["value"])
merged = incremental.upsert(stored, fresh, ["date", "code"], revisions="keep")
real_time = incremental.as_of(merged, ["date", "code"], "2025-03-31")
revisions = incremental.revision_report(merged, ["date", "code"])
```

`as_of` returns each key's latest row as of a date, and `revision_report`
lists each revision with its previous value, the revised value and the
change.

<!-- docs-usage-end -->

## Wrapper layout

<!-- docs-layout-start -->

Every wrapper built on wrapkit uses the same layout, so moving between them
needs no relearning:

```text
src/<pkg>/
  __init__.py     public API (re-exports) and __version__
  __main__.py     only runs cli.cli, for `python -m <pkg>`
  cli.py          the python-fire CLI and the console-script entry point cli()
  client.py       the client class; the only module that makes HTTP requests
  exceptions.py   the wrapper's exception classes
  models.py       dataclasses and typed records, where the package has any
  <topic>.py      pure helpers without HTTP, named for what they do
                  (periods.py, parsing.py, frames.py, incremental.py, ...)
tests/
  conftest.py     shared fixtures; HTTP is stubbed, tests never hit the network
  test_<module>.py  one file per module above
  test_live.py    live checks against the real service, deselected by default
  fixtures/       recorded or synthetic answers, with NOTICE.md on their source
docs/             Sphinx site: index, installation, usage, api, changelog
```

- The console script targets `<pkg>.cli:cli`. `cli()` returns `None`, so the
  console-script wrapper never passes a return value to `sys.exit`.
- `client.py` may import `exceptions`, `models` and the topic modules, never
  `cli`. A client built on `wrapkit.client.BaseClient` inherits its settings
  attributes (`distribution`, `logger`, `key_env` and the rest), which Sphinx
  lists on the client's API page. To leave them out, give its `autoclass` an
  `:exclude-members:` line naming them; the `wrapkit.client` module docstring
  gives the line, built from `wrapkit.client.SETTINGS_ATTRIBUTES`.
- A bare `--out` writes to `outputs/` (`wrapkit.cli.resolve_out`); older
  wrappers keep the output location they shipped with.
- Every repository has the same tooling: `CLAUDE.md` pointing at `AGENTS.md`,
  `.editorconfig`, `.gitattributes`, SHA-pinned pre-commit hooks (ruff,
  codespell, mypy, validate-pyproject, uv-lock, zizmor, actionlint,
  check-github-workflows) and a pull request template.

`python -m wrapkit.layout check` checks a repository against this layout; the
docs' layout page lists its rules and settings.

wrapkit itself is a single package, `src/wrapkit/`, with one module per area
(see the Modules section) and one test file per module in `tests/`.

<!-- docs-layout-end -->

## Shared workflows

<!-- docs-workflows-start -->

The wrapkit repository holds two reusable GitHub Actions workflows with the
checks every wrapper runs, so the steps, and the Actions they pin, are kept in
one place and each Actions update lands here once. A wrapper calls them from
its own workflows. A private repository may call them too, because wrapkit is
public.

Pin the call to a commit, with the release tag in a comment, as with any
action. `<sha>` is the commit the tag points to, which
`git ls-remote https://github.com/hmorao95/wrapkit 'refs/tags/v0.10.1^{}'`
prints; Dependabot's `github-actions` updates move the pin and the comment to
later releases.

```yaml
# .github/workflows/ci.yml
name: CI

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  ci:
    uses: hmorao95/wrapkit/.github/workflows/wrapper-ci.yml@<sha> # v0.10.1
    with:
      python-versions: '["3.12", "3.13"]'
```

`wrapper-ci.yml` runs on Ubuntu with uv's cache: `uv sync --locked`, then each
check as its own step (ruff check, ruff format, codespell, deptry,
interrogate, mypy, ty, the layout check, pytest), with the commands and
arguments of the wrappers' own `ci.yml`. It needs only `contents: read` and
takes no secrets. A check that needs one, such as a live API test with a key,
stays a job of its own next to the call.

| Input | Type | Default | What it does |
|---|---|---|---|
| `python-versions` | string | `'["3.12"]'` | A JSON list of Python versions. The whole gate runs once on each, with `UV_PYTHON` set to it. |
| `codespell-paths` | string | `"src tests docs README.md CHANGELOG.md"` | The paths codespell checks, separated by spaces. Those that don't exist are left out. |
| `ty` | boolean | `true` | Run `uv run ty check`. |
| `interrogate` | boolean | `true` | Run `uv run interrogate -c pyproject.toml src tests`. |
| `layout-check` | boolean | `false` | Run `uv run python -m wrapkit.layout check`, which needs wrapkit 0.9 or later in the wrapper's lock file. |
| `extras` | boolean | `false` | Add `--all-extras` to `uv sync`. |

```yaml
# .github/workflows/docs.yml
name: Docs

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

jobs:
  docs:
    uses: hmorao95/wrapkit/.github/workflows/wrapper-docs.yml@<sha> # v0.10.1
    with:
      deploy: true
    permissions:
      contents: read
      pages: write
      id-token: write
```

`wrapper-docs.yml` installs the `docs` dependency group and builds the Sphinx
site with `sphinx-build -W --keep-going`, so a warning fails it. With `deploy`
set, a push to the default branch of a public repository also publishes the
site to GitHub Pages, in a separate job that alone gets the `pages` and
`id-token` permissions; a pull request, another branch or a private
repository only builds it. Give the calling job those two permissions even
when `deploy` is off: GitHub checks the called jobs' permissions against the
caller's when the run starts, whether or not the deploy job would run. The
workflow never switches Pages on; that is done once in the repository's
settings (Source: GitHub Actions).

| Input | Type | Default | What it does |
|---|---|---|---|
| `deploy` | boolean | `false` | Publish to GitHub Pages on a push to the default branch of a public repository. |
| `python-version` | string | `"3.12"` | The Python version the docs are built with. |

<!-- docs-workflows-end -->

## Wrappers built on wrapkit

<!-- docs-wrappers-start -->

These are the 57 wrappers. All but `worldbank-commodities-client` depend
on wrapkit, and that one follows the same layout. The linked ones are
public, each with a documentation site and a release on PyPI; the others are
private repositories for now.

### Energy

- [`dgeg-fuel-api`](https://github.com/hmorao95/dgeg-fuel-api) ([docs](https://hmorao95.github.io/dgeg-fuel-api/), [PyPI](https://pypi.org/project/dgeg-fuel-api/)): DGEG fuel prices (Portugal)
- `entsoe-api`: ENTSO-E Transparency Platform (European electricity)
- `entsog-api`: ENTSOG Transparency Platform (European gas)
- `esios-api`: ESIOS, Red Eléctrica (Spanish electricity)
- `mobie-api`: MOBI.E EV charging stations, status and prices (Portugal's
  National Access Point)
- [`pyeia-client`](https://github.com/hmorao95/pyeia-client) ([docs](https://hmorao95.github.io/pyeia-client/), [PyPI](https://pypi.org/project/pyeia-client/)): U.S. Energy Information Administration, API v2
- `pyelexon-client`: Elexon Insights Solution (GB electricity)
- `pyenergycharts-client`: Energy-Charts, Fraunhofer ISE (European power)
- `pygie-client`: GIE AGSI+ and ALSI (EU gas storage and LNG terminals)
- `pyomie-client`: OMIE (Iberian electricity market)
- `pysmard-client`: SMARD, Bundesnetzagentur (German electricity market)
- `ree-apidatos-api`: REE apidatos (Spanish power system)
- `ren-datahub-api`: REN Data Hub (Portuguese electricity and gas)
- `tankerkoenig-api`: Tankerkönig fuel prices (Germany)

### Official statistics

- `cbs-odata-client`: CBS StatLine (Statistics Netherlands)
- [`cso-client`](https://github.com/hmorao95/cso-client) ([docs](https://hmorao95.github.io/cso-client/), [PyPI](https://pypi.org/project/cso-client/)): CSO PxStat (Central Statistics Office Ireland)
- `datagovsg-client`: data.gov.sg (Singapore)
- `destatis-genesis-client`: Destatis GENESIS-Online (Germany)
- [`dst-client`](https://github.com/hmorao95/dst-client) ([docs](https://hmorao95.github.io/dst-client/), [PyPI](https://pypi.org/project/dst-client/)): StatBank (Statistics Denmark)
- [`eurostat-client`](https://github.com/hmorao95/eurostat-client) ([docs](https://hmorao95.github.io/eurostat-client/), [PyPI](https://pypi.org/project/eurostat-client/)): Eurostat
- [`gus-bdl-client`](https://github.com/hmorao95/gus-bdl-client) ([docs](https://hmorao95.github.io/gus-bdl-client/), [PyPI](https://pypi.org/project/gus-bdl-client/)): Local Data Bank, BDL (Statistics Poland)
- [`ine-es-client`](https://github.com/hmorao95/ine-es-client) ([docs](https://hmorao95.github.io/ine-es-client/), [PyPI](https://pypi.org/project/ine-es-client/)): INE JSON API (Statistics Spain)
- `ine-pt-client`: Statistics Portugal
- [`insee-client`](https://github.com/hmorao95/insee-client) ([docs](https://hmorao95.github.io/insee-client/), [PyPI](https://pypi.org/project/insee-client/)): INSEE BDM macro-economic series, SDMX (France)
- [`istat-client`](https://github.com/hmorao95/istat-client) ([docs](https://hmorao95.github.io/istat-client/), [PyPI](https://pypi.org/project/istat-client/)): IstatData, SDMX (Italy)
- `landesdatenbank-nrw-api`: Landesdatenbank NRW (North Rhine-Westphalia)
- [`pxweb-client`](https://github.com/hmorao95/pxweb-client) ([docs](https://hmorao95.github.io/pxweb-client/), [PyPI: `pxweb-api-client`](https://pypi.org/project/pxweb-api-client/)): PxWeb databases, with presets for the Nordic statistics offices
- `pyabs-client`: Australian Bureau of Statistics
- `pybea-client`: U.S. Bureau of Economic Analysis
- `pybls-client`: U.S. Bureau of Labor Statistics
- `pyoecd-client`: OECD Data Explorer
- `pystatcan-client`: Statistics Canada (Web Data Service)
- `ssb-api-client`: Statistics Norway (SSB)

### Central banks and markets

- [`bancaditalia-client`](https://github.com/hmorao95/bancaditalia-client) ([docs](https://hmorao95.github.io/bancaditalia-client/), [PyPI](https://pypi.org/project/bancaditalia-client/)): Banca d'Italia statistical database (BDS)
- [`bde-client`](https://github.com/hmorao95/bde-client) ([docs](https://hmorao95.github.io/bde-client/), [PyPI](https://pypi.org/project/bde-client/)): Banco de España statistics
- [`bpstat-client`](https://github.com/hmorao95/bpstat-client) ([docs](https://hmorao95.github.io/bpstat-client/), [PyPI](https://pypi.org/project/bpstat-client/)): Banco de Portugal BPstat
- [`bundesbank-client`](https://github.com/hmorao95/bundesbank-client) ([docs](https://hmorao95.github.io/bundesbank-client/), [PyPI](https://pypi.org/project/bundesbank-client/)): Deutsche Bundesbank time-series database, SDMX
- [`norgesbank-client`](https://github.com/hmorao95/norgesbank-client) ([docs](https://hmorao95.github.io/norgesbank-client/), [PyPI](https://pypi.org/project/norgesbank-client/)): Norges Bank open data, SDMX
- `pybis-client`: Bank for International Settlements
- `pycftc-client`: CFTC Commitments of Traders
- [`pyecb-client`](https://github.com/hmorao95/pyecb-client) ([docs](https://hmorao95.github.io/pyecb-client/), [PyPI](https://pypi.org/project/pyecb-client/)): ECB Data Portal
- [`pyfred-client`](https://github.com/hmorao95/pyfred-client) ([docs](https://hmorao95.github.io/pyfred-client/), [PyPI](https://pypi.org/project/pyfred-client/)): FRED and ALFRED (St. Louis Fed)
- [`riksbank-client`](https://github.com/hmorao95/riksbank-client) ([docs](https://hmorao95.github.io/riksbank-client/), [PyPI](https://pypi.org/project/riksbank-client/)): Sveriges Riksbank (SWEA rates, SWESTR, forecasts)
- [`snb-client`](https://github.com/hmorao95/snb-client) ([docs](https://hmorao95.github.io/snb-client/), [PyPI](https://pypi.org/project/snb-client/)): Swiss National Bank data portal

### Trade, commodities and transport

- `census-trade-client`: U.S. Census Bureau international trade
- `comtrade-api`: UN Comtrade
- `imf-commodities-api`: IMF Primary Commodity Prices
- `pegelonline-client`: PEGELONLINE (German river gauge levels)
- `portwatch-api`: IMF PortWatch (port calls and chokepoint transits)
- `unctadstat-client`: UNCTADstat
- `usda-grain-freight-api`: USDA AgTransport grain freight rates
- `wits-api`: World Bank WITS (tariffs)
- [`worldbank-commodities-client`](https://github.com/hmorao95/worldbank-commodities-client) ([docs](https://hmorao95.github.io/worldbank-commodities-client/), [PyPI: `worldbank-commodities`](https://pypi.org/project/worldbank-commodities/)): World Bank Commodity Price Data (the Pink Sheet)

### Agriculture

- `pyagrifood-client`: European Commission Agri-food Data Portal
- `pynass-client`: USDA NASS Quick Stats
- `pypsd-client`: USDA FAS PSD (supply and use balances)

### Web archives

- [`arquivo-client`](https://github.com/hmorao95/arquivo-client) ([docs](https://hmorao95.github.io/arquivo-client/), [PyPI](https://pypi.org/project/arquivo-client/)): Arquivo.pt, the Portuguese web archive

<!-- docs-wrappers-end -->

## Versioning

Semantic versioning. Wrappers depend on a minor range such as
`wrapkit>=0.5,<0.6`, so a new minor release only reaches a wrapper when its
range is bumped.

## License

MIT
