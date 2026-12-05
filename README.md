# wrapkit

[![CI](https://github.com/hmorao95/wrapkit/actions/workflows/ci.yml/badge.svg)](https://github.com/hmorao95/wrapkit/actions/workflows/ci.yml)

Shared infrastructure for my data-API wrappers (`eia-api`, `entsoe-api`,
`ine-pt-api` and the rest). Each wrapper used to carry its own copy of the same
plumbing; `wrapkit` holds it once, so a fix lands in one place.

It holds only generic, secret-free code. Endpoints, request building, response
parsing and each wrapper's public API stay in the wrapper.

## Install

wrapkit is installed from GitHub, pinned to a release tag (no credentials
needed):

```bash
pip install "wrapkit @ git+https://github.com/hmorao95/wrapkit@v0.2.10"
```

In a wrapper's `pyproject.toml`:

```toml
dependencies = ["wrapkit @ git+https://github.com/hmorao95/wrapkit@v0.2.10"]

[tool.hatch.metadata]
allow-direct-references = true
```

In a clone, `uv sync` uses Python 3.12, set in `.python-version` (uv downloads
it if needed). On Windows, avoid 3.10 and 3.11 in a clone whose path has
non-ASCII characters, such as `C:\Users\João\...`. Those versions read the
editable install's `.pth` file in the ANSI code page, so the path comes out
garbled and `import wrapkit` fails with `ModuleNotFoundError`. On 3.10, setting
`PYTHONUTF8=1` fixes it. On 3.11 it does not, so move the clone to an
ASCII-only path or set `PYTHONPATH=src`. A regular, non-editable install is not
affected.

## Modules

| Module | What it gives a wrapper |
|---|---|
| `wrapkit.log` | `package_logger`, `configure_logging` (colored stderr console, plain DEBUG log file), `PlainFormatter`, `RedactFilter` (masks a key's query parameter and registered secrets on the `urllib3`/`httpcore`/`httpx` loggers), `loggable` |
| `wrapkit.cache` | the `DEFAULT_CACHE_DIR` sentinel, `resolve_cache_dir` (`None` or `""` = no cache), `cache_path` and `DiskCache` (JSON files named by a digest that leaves secrets out, written through an exclusive temp file) |
| `wrapkit.http` | `RetryPolicy` (429/5xx and transport errors, doubling backoff with jitter, numeric `Retry-After` honoured in full up to `max_retry_after`, then no early retry; capped backoff), `get_with_retries` (requests), `aget_with_retries` (httpx), `RateLimit` (a provider's published limit and its source), `Throttle` / `AsyncThrottle` (strict: never faster than a `RateLimit`, shared by key across clients and threads, rolling daily quota kept on disk), `RateLimitError`, `QuotaExhausted`, `user_agent` |
| `wrapkit.frames` | `tidy_frame` / `empty_tidy` (date, dimensions, value, unit), `as_polars`, `snake`, `period_start` / `period_end` (an end at year, quarter or month precision, such as `2024`, `2024-Q2`, `2024-06` or `Jun 2024`, covers the whole period) |
| `wrapkit.incremental` | `key_strings`, `select_new`, `read_existing`, `upsert`: the pieces of `new_observations` and `update_csv` |
| `wrapkit.io` | `write_frame` (CSV, Excel, Parquet or JSON by extension) |
| `wrapkit.cli` | `resolve_out`, `as_text`, `bind_bool_flags`, `literal_keeping_codes`, `set_parse_fns`, and `run` (short `Error: ...` line, masked by the logger's `RedactFilter`, and exit 1 for expected errors) |

## Example

```python
from wrapkit import cache, http, log

_log = log.package_logger("my_api")
_redact = log.RedactFilter(["api_key"]).install("my_api")


class Client:
    def __init__(self, api_key, cache_dir=cache.DEFAULT_CACHE_DIR):
        _redact.register(api_key)
        self.cache = cache.DiskCache(
            cache.resolve_cache_dir(cache_dir, "my_api"),
            ttl_seconds=86400,
            hidden=["api_key"],
            logger=_log,
        )
        self.throttle = http.Throttle(
            requests_per_second, _log, limit=LIMIT, key="api.example.org"
        )


# The provider's published limit, with where it is stated. A caller may slow
# down (requests_per_second=0.5) but never go faster: that raises
# RateLimitError, and None means "as fast as the limit allows". Every client
# with the same key shares one budget. per_day raises QuotaExhausted once used
# up, counted over a rolling 24 hours in ~/.cache/wrapkit/rate_limits.
LIMIT = http.RateLimit(
    per_minute=30, per_day=500, source="https://api.example.org/docs/limits"
)
```

### Request limits

Every wrapper defines its provider's limit as a `RateLimit` and passes it to
its `Throttle`, so the code enforces what its README states. Where a provider
publishes no number, the wrapper picks a conservative rate and says so in
`source` ("no published limit"). A robots.txt `Crawl-delay` counts as a limit.
The ledger of daily quotas is not locked between processes running at the same
time; within one process the count is exact.

## Versioning

Semantic versioning. Wrappers pin a tag, so a new wrapkit release only reaches
a wrapper when its pin is bumped.

## License

MIT
