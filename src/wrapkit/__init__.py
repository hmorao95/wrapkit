"""
This module holds the shared infrastructure for the data-API wrappers.

The modules, each importable on its own:

* :mod:`wrapkit.log`: package logger, CLI log handlers, secret redaction.
* :mod:`wrapkit.cache`: the ``DEFAULT_CACHE_DIR`` sentinel and an on-disk JSON
  cache whose file names never contain a secret.
* :mod:`wrapkit.http`: retries with backoff and ``Retry-After`` for any
  method, a request-rate throttle (sync and async), urllib3 adapter retries
  through the same throttle, the User-Agent pattern.
* :mod:`wrapkit.client`: ``BaseClient`` and ``AsyncBaseClient``, the session,
  key, throttle, cache and request plumbing of a wrapper client.
* :mod:`wrapkit.testing`: pytest fixtures and fakes for wrapper test suites
  (needs pytest; never imported by wrapkit itself).
* :mod:`wrapkit.frames`: the tidy output shape, polars conversion, period
  start/end parsing.
* :mod:`wrapkit.incremental`: new/revised-row selection and upserts for
  ``new_observations`` and ``update_csv``.
* :mod:`wrapkit.io`: write a frame to CSV, Excel, Parquet or JSON by extension,
  byte for byte the same on every run and OS, optionally with a provenance
  record beside it; a format-free digest of a frame's content.
* :mod:`wrapkit.provenance`: a record of every answer a client received (URL,
  time, hashes) and the record file written next to a dataset.
* :mod:`wrapkit.snapshot`: an archive of raw answers that a client records to
  and replays from, without the network or an API key.
* :mod:`wrapkit.cli`: python-fire helpers and the error-handling runner.
* :mod:`wrapkit.sdmx`: SDMX parsing: period labels, dataflow references and
  keys, SDMX-ML and SDMX-JSON structure messages, SDMX-CSV long frames and
  their wide and tidy reshapes.
* :mod:`wrapkit.statsuite`: requests to SDMX REST services on the .Stat Suite
  NSI web service: checked URLs and query parameters, ``Accept`` headers and
  the reading of its "no data" and "too large" answers.
* :mod:`wrapkit.odata`: OData 2, 3 and 4 JSON: system query options, ``$filter``
  literals and expressions, pages in any JSON shape and error payloads.
* :mod:`wrapkit.ckan`: CKAN's Action API and DataStore: action URLs, the
  answer envelope, search parameters, SQL quoting and typed DataStore frames.
* :mod:`wrapkit.opendatasoft`: Opendatasoft's Explore API v2.1: endpoint URLs,
  records and exports parameters, ODSQL quoting, paging and typed frames.
* :mod:`wrapkit.layout`: the layout checker (``python -m wrapkit.layout check``).

The SDMX and platform modules send no request; a wrapper fetches the answers
with :mod:`wrapkit.http`.
"""

from __future__ import annotations  # For postponed evaluation of annotations

__version__ = "0.11.6"

__all__ = ["__version__"]
