# wrapkit

[![Downloads](https://static.pepy.tech/badge/wrapkit/month)](https://pepy.tech/projects/wrapkit)
[![GitHub release](https://img.shields.io/github/v/release/hmorao95/wrapkit)](https://github.com/hmorao95/wrapkit/releases)
[![CI](https://github.com/hmorao95/wrapkit/actions/workflows/ci.yml/badge.svg)](https://github.com/hmorao95/wrapkit/actions/workflows/ci.yml)
[![Docs](https://github.com/hmorao95/wrapkit/actions/workflows/docs.yml/badge.svg)](https://github.com/hmorao95/wrapkit/actions/workflows/docs.yml)
[![Python](https://img.shields.io/pypi/pyversions/wrapkit.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2a6db2.svg)](https://mypy-lang.org/)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/license/mit)

wrapkit is the shared core of my Python clients for economic and
statistical data APIs: central banks, statistics offices, energy, trade and
commodity data ([the full list](#wrappers-built-on-wrapkit)). If you use one
of those wrappers, wrapkit is why they all behave the same way: each keeps to
its provider's published request limit, masks your API key in logs and error
messages, and records where every dataset came from, so a data build can be
cited, checked and rerun.

For a wrapper author, wrapkit holds the plumbing each wrapper used to carry
its own copy of: a client base class, retries and throttling, caching,
logging, tidy frames, incremental updates, file output and CLI helpers, and
parsers for SDMX and the .Stat Suite, OData, CKAN and Opendatasoft platforms.
A fix lands once, here. wrapkit holds only generic, secret-free code:
endpoints, the parsing of one source's formats and each wrapper's public API
stay in the wrapper.

Documentation: <https://hmorao95.github.io/wrapkit/>

Contents:

- [Install](#install)
- [What every wrapper does for you](#what-every-wrapper-does-for-you)
- [Wrappers built on wrapkit](#wrappers-built-on-wrapkit)
- [Writing a wrapper](#writing-a-wrapper)
- [Modules](#modules)
- [Wrapper layout](#wrapper-layout)
- [Shared workflows](#shared-workflows)
- [Development](#development)
- [Citation](#citation)
- [Versioning](#versioning)

## Install

<!-- docs-install-start -->

From PyPI:

```bash
pip install wrapkit
```

In a wrapper's `pyproject.toml`:

```toml
dependencies = ["wrapkit>=0.11,<0.12"]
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

## What every wrapper does for you

<!-- docs-users-start -->

Every wrapper built on wrapkit behaves the same way in what follows, so what
holds for one holds for all of them.

### Request limits

Each wrapper states its provider's published limit as a `RateLimit` and
never sends requests faster than that. You may slow it down
(`requests_per_second=0.5`) but not speed it up: a faster rate raises
`RateLimitError`, and `None` means as fast as the limit allows. All clients
of one host share one budget. A daily quota (`per_day`) is counted over a
rolling 24 hours in `~/.cache/wrapkit/rate_limits` and raises
`QuotaExhausted` once used up; the count is exact within one process but not
locked between processes running at the same time, which can miss each
other's latest request. Use the same wrapkit version in every environment
that shares a quota. If the file cannot be written, a warning says so and the
quota holds only within one program. Where a provider publishes no number,
the wrapper picks a conservative rate and says so in `source` ("no published
limit"). A robots.txt `Crawl-delay` counts as a limit.

A redirect is the one exception: the second request it leads to is sent at
once and not counted, unless the wrapper sets `throttle_redirects` (for its
`requests` client only).

### Keys, retries and caching

An API key comes from an argument or an environment variable and is masked
in log lines, in `repr` and in error messages. A key sent in a header goes only
to the API's own host: a full URL on another host is requested without it, and
when a redirect leaves the host (or drops `https` for `http`), the header is
not sent on. A redirect that would repeat a request body holding the key on
another host is an error, and a next-page link that an OData or CKAN service
points at another host is refused. Rate-limit (429), server (5xx)
and network errors are retried with a growing backoff, honouring
`Retry-After`. A request whose body can be read only once, such as a
generator, is not sent again once it was read. Answers are cached on disk
only when you pass a `cache_dir`. An answer that cannot be written there is
still returned, with a warning.

### Where the data came from

Every answer a client accepts is recorded as a
`wrapkit.provenance.Retrieval`: the method, the URL and parameters without
the key, the status, when it was fetched, the SHA-256 of the body and the
provider's `Last-Modified` and `ETag`. A cached or replayed answer keeps the
time it was first fetched. An answer raised as an error is not recorded. Nor
is a file downloaded as a stream, whose body the client does not read, unless
the build records or replays a snapshot (see below). The records go to the
client's `recorder` and to `session_recorder()`, which every client in the
process shares, so this works with any wrapper, including one that builds its
clients internally:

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
replication package can cite its sources with access dates from it, and a
later build can tell from the hashes whether a provider has revised the data.
If you write the file again without `record`, the old record stays, and a
warning says that it does not describe the new file. Where a method of the
wrapper writes the file, replace the record with
`provenance.write_record(path, log.since(mark))` after it.

`incremental.update_frame` takes `record` too: each update that changes the
file adds its requests to those already in the record, and logs a warning when
earlier rows came without one.

A Parquet file does not keep when its data were fetched, so that the same data
give the same bytes; its record does. For a file you make from it, pass
`record=provenance.read_record("data/abc.parquet").retrievals`. With
`record=True` on the frame read back, the new record lacks the access dates,
and a warning says so.

`write_frame` writes the same bytes for the same data on every run and
operating system (`\n` line endings in CSV, no write time in compressed files,
fixed timestamps inside Excel files). Parquet and Excel bytes also depend on
the pyarrow and openpyxl versions, which is why the record keeps
`frame_digest`. `pandas.read_csv` changes some values, such as the code `01`
or a time in a local zone; the documentation of `frame_digest` says how to
read a CSV back so that its digest is that of the record.

The file name chooses the format, also before a compression ending:
`data.json.gz` is compressed JSON. Excel has no time zones and no dates before
1900: times lose their zone, and dates before 1900 are written as text.

A JSON file holds numbers and times in full. Times with a zone are written in
UTC, and infinities, which JSON does not have, as `null`. Read the file with
`json.loads`, or with `pandas.read_json(path, precise_float=True)`: without
that option pandas changes the last digits of long numbers.

A CSV file holds text exactly as the API sent it. A spreadsheet that opens
the file runs a cell starting with `=`, `+`, `-`, `@`, a tab or a carriage
return as a formula, and some also when the sign follows spaces, so
`write_frame` logs a warning on the `wrapkit.io` logger naming the columns
that hold such text. For a file meant to be opened
in a spreadsheet, `write_frame(frame, path, formula_guard=True)` writes those
cells with a leading `'`, which spreadsheets show as text; that file no
longer holds the data exactly as sent. Excel output always stores such text
as text.

### Replaying a build offline

A snapshot keeps the raw answers themselves. Build the data once with

```bash
WRAPKIT_SNAPSHOT=record WRAPKIT_SNAPSHOT_DIR=snapshot python build_data.py
```

and every answer is fetched afresh (the cache is not read) and stored in
`snapshot/`. With `WRAPKIT_SNAPSHOT=replay` the same script runs with no
network and no API key, gets byte-identical answers, and stops with
`SnapshotMiss` at a request the snapshot does not hold. The one exception: an
answer that quotes the API key (an error message, or an API that echoes its
request) is stored with the key replaced by `***`, and a warning says so. A
key shorter than eight characters is not looked for in the answers, where it
may be an ordinary word or number. Before you publish the folder, search it for
such a key, or for the key's longest run of letters and digits if it has other
characters, which an answer may write in another way.

No key is needed when the wrapper sends it in a header, in a parameter or a
body field (at any depth) named in its `key_params`, or as the user name or
password of the address. The same holds for a key in the path of the address,
if the request has it nowhere else. Put anywhere else, in a parameter missing
from `key_params` or in a body given as text, a replay needs the key the
snapshot was recorded with. So does a snapshot recorded with wrapkit 0.11.9 or
earlier whose requests had the key in the address or in a nested field: to
replay it without, record it again in an empty folder.

The tokens of an OAuth answer (`access_token`, `refresh_token` and `id_token`
in JSON) are stored as `***` too. For a token of another name, the wrapper
calls `_register_secret` in its `_on_answer` hook.

Two requests to one address that ask for different formats or languages (their
own `Accept` or `Accept-Language` headers) are stored apart. A snapshot
recorded with wrapkit 0.11.8 or earlier still replays, but it holds only the
last of such answers: if the build asks for one address in two formats, record
it again. Record into an empty folder, because recording into the old one
leaves its answers there and an earlier wrapkit would replay them. Replay a
snapshot with the wrapkit version that recorded it or a later one.

The same holds, up to wrapkit 0.11.9, for requests that differ only in
`allow_redirects=False`, in the body of a GET, or in the values of a numpy
array or pandas Series that its printed text leaves out or rounds. Where the
snapshot shows that an answer belongs to another of these requests, the replay
stops with `SnapshotMiss`.

A snapshot keeps one answer per request, the latest. When the build sends a
request twice and the answers differ, a warning says so, because a replay
gives the latest one both times; an error does not replace a good answer. Both
hold within one Python process. To record a second time in the same process, in
a notebook say, start with an empty folder: a good answer from the first time
would otherwise stay where the second one got an error.

A client also takes a `snapshot=Snapshot(directory, mode)` option, and
`python -m wrapkit.snapshot verify snapshot` checks every stored answer
against its hash and prints the snapshot's digest, one SHA-256 over every
entry; it fails for a folder that holds no entry. Publish that digest with the
paper: an entry edited together with its hash still passes `verify`, but not
`verify snapshot --digest <published digest>`, and a replay run with
`WRAPKIT_SNAPSHOT_DIGEST=<published digest>` stops before it uses any answer
if the folder no longer matches. Check the provider's terms before publishing a snapshot:
some forbid redistributing their data. Then ship only the provenance
records, so that a replicator who fetches the data again can check it
against the hashes.

Recording also writes `snapshot/.gitattributes`, which stops git from
converting line endings in the stored answers. Commit it with the snapshot: a
converted answer no longer matches its hash, and replay stops. If the folder
already has such a file, it is left as it is, and a warning says when the lines
below are missing from it. A snapshot recorded with wrapkit 0.11.8 or earlier
has no such file, so git may have damaged it already, and recording into the
same folder again does not repair what git holds. To repair it, write these
lines to `snapshot/.gitattributes`:

```text
/entries/** -text
/objects/** -text
```

Then run `verify` on the folder that recorded the snapshot. If that folder is
sound, commit its bytes again:

```bash
git add snapshot/.gitattributes
git add --renormalize snapshot
git commit -m "Store the snapshot byte for byte"
```

Older clones may keep damaged files after a pull, so clone the repository
again. If only the repository is left, commit `.gitattributes` alone and check
the folder out again, which discards uncommitted changes in it:

```bash
git add snapshot/.gitattributes
git commit -m "Store the snapshot byte for byte"
git rm -r -f -q snapshot
git checkout HEAD -- snapshot
```

An answer that `verify` still reports was converted when it was committed, so
the repository never held its bytes. If every line of it ended in CRLF,
replacing each LF in the object file by CRLF restores them. Otherwise record
the snapshot again.

### Keeping revised values

Statistics offices revise published values. By default `upsert` replaces a
revised row, so a stored extract always holds the latest values. With
`revisions="keep"` it keeps every value ever fetched instead: a row is added
only when its key is new or one of its `value_cols` changed, stamped with a
`vintage` column (when it was fetched). A value that the CSV only spells in
another way, such as `110` and `110.0`, has not changed; text codes are compared
as they are spelled. Repeated updates of one CSV then build a vintage dataset,
even for a source that publishes none:

```python
from wrapkit import incremental

keys = ["date", "code"]
result = incremental.update_frame(
    "data/gdp.csv",
    fresh,
    keys,
    value_cols=["value"],
    number_cols=["value"],
    revisions="keep",
)
print(result.summary())  # Added 0 new and 2 revised rows -> data/gdp.csv (418 rows)

stored = incremental.read_existing("data/gdp.csv", fresh, ["value"])
real_time = incremental.as_of(stored, keys, "2025-03-31")
revisions = incremental.revision_report(stored, keys)
```

`as_of` returns each key's latest row as of a date (a date covers the whole
day, in the time zone `tz`), and `revision_report` lists each revision with
its previous value, the revised value and the change. Each update is also
logged in `data/gdp.csv.updates.jsonl`, so the log shows when the data was
checked and found unchanged. Pass `revisions="keep"` on every update of such a
file: without it, `update_frame` and `upsert` raise `ValueError` and change
nothing, because replacing rows would delete the older vintages. For a source
that publishes its own vintages, such as ALFRED, `import_vintages` merges them
in by publication date.

<!-- docs-users-end -->

## Wrappers built on wrapkit

<!-- docs-wrappers-start -->

These are the 67 wrappers. All but `worldbank-commodities-client` depend
on wrapkit, and that one follows the same layout. The linked ones are
public, each with a documentation site and a release on PyPI; the others are
private repositories for now.

### Energy

- [`dgeg-fuel-api`](https://github.com/hmorao95/dgeg-fuel-api) ([docs](https://hmorao95.github.io/dgeg-fuel-api/), [PyPI](https://pypi.org/project/dgeg-fuel-api/)): DGEG fuel prices (Portugal)
- `dgeg-plants-client`: DGEG registries of power plants (Portugal)
- `mobie-api`: MOBI.E EV charging stations, status and prices (Portugal's
  National Access Point)
- [`pyeia-client`](https://github.com/hmorao95/pyeia-client) ([docs](https://hmorao95.github.io/pyeia-client/), [PyPI](https://pypi.org/project/pyeia-client/)): U.S. Energy Information Administration, API v2
- `pyelexon-client`: Elexon Insights Solution (GB electricity)
- `pyenergycharts-client`: Energy-Charts, Fraunhofer ISE (European power)
- [`pyentsoe-client`](https://github.com/hmorao95/pyentsoe-client) ([docs](https://hmorao95.github.io/pyentsoe-client/), [PyPI](https://pypi.org/project/pyentsoe-client/)): ENTSO-E Transparency Platform (European electricity)
- [`pyentsog-client`](https://github.com/hmorao95/pyentsog-client) ([docs](https://hmorao95.github.io/pyentsog-client/), [PyPI](https://pypi.org/project/pyentsog-client/)): ENTSOG Transparency Platform (European gas)
- [`pyesios-client`](https://github.com/hmorao95/pyesios-client) ([docs](https://hmorao95.github.io/pyesios-client/), [PyPI](https://pypi.org/project/pyesios-client/)): ESIOS, Red Eléctrica (Spanish electricity)
- [`pygie-client`](https://github.com/hmorao95/pygie-client) ([docs](https://hmorao95.github.io/pygie-client/), [PyPI](https://pypi.org/project/pygie-client/)): GIE AGSI+ and ALSI (EU gas storage and LNG terminals)
- `pyomie-client`: OMIE (Iberian electricity market)
- [`pysmard-client`](https://github.com/hmorao95/pysmard-client) ([docs](https://hmorao95.github.io/pysmard-client/), [PyPI](https://pypi.org/project/pysmard-client/)): SMARD, Bundesnetzagentur (German electricity market)
- `ree-apidatos-api`: REE apidatos (Spanish power system)
- `ren-datahub-client`: REN Data Hub (Portuguese electricity and gas)
- `tankerkoenig-api`: Tankerkönig fuel prices (Germany)

### Official statistics

- `cbs-odata-client`: CBS StatLine (Statistics Netherlands)
- [`cso-client`](https://github.com/hmorao95/cso-client) ([docs](https://hmorao95.github.io/cso-client/), [PyPI](https://pypi.org/project/cso-client/)): CSO PxStat (Central Statistics Office Ireland)
- `datagovsg-client`: data.gov.sg (Singapore)
- `dadosgov-client`: dados.gov.pt, the Portuguese open data portal
- `destatis-genesis-client`: Destatis GENESIS-Online (Germany)
- [`dst-client`](https://github.com/hmorao95/dst-client) ([docs](https://hmorao95.github.io/dst-client/), [PyPI](https://pypi.org/project/dst-client/)): StatBank (Statistics Denmark)
- [`eurostat-client`](https://github.com/hmorao95/eurostat-client) ([docs](https://hmorao95.github.io/eurostat-client/), [PyPI](https://pypi.org/project/eurostat-client/)): Eurostat
- [`gus-bdl-client`](https://github.com/hmorao95/gus-bdl-client) ([docs](https://hmorao95.github.io/gus-bdl-client/), [PyPI](https://pypi.org/project/gus-bdl-client/)): Local Data Bank, BDL (Statistics Poland)
- [`ine-es-client`](https://github.com/hmorao95/ine-es-client) ([docs](https://hmorao95.github.io/ine-es-client/), [PyPI](https://pypi.org/project/ine-es-client/)): INE JSON API (Statistics Spain)
- [`ine-pt-client`](https://github.com/hmorao95/ine-pt-client) ([docs](https://hmorao95.github.io/ine-pt-client/), [PyPI](https://pypi.org/project/ine-pt-client/)): Statistics Portugal
- [`insee-client`](https://github.com/hmorao95/insee-client) ([docs](https://hmorao95.github.io/insee-client/), [PyPI](https://pypi.org/project/insee-client/)): INSEE BDM macro-economic series, SDMX (France)
- [`istat-client`](https://github.com/hmorao95/istat-client) ([docs](https://hmorao95.github.io/istat-client/), [PyPI](https://pypi.org/project/istat-client/)): IstatData, SDMX (Italy)
- `justica-client`: DGPJ justice statistics (Portugal)
- `landesdatenbank-nrw-api`: Landesdatenbank NRW (North Rhine-Westphalia)
- [`pxweb-client`](https://github.com/hmorao95/pxweb-client) ([docs](https://hmorao95.github.io/pxweb-client/), [PyPI: `pxweb-api-client`](https://pypi.org/project/pxweb-api-client/)): PxWeb databases, with presets for the Nordic statistics offices
- [`pyabs-client`](https://github.com/hmorao95/pyabs-client) ([docs](https://hmorao95.github.io/pyabs-client/), [PyPI](https://pypi.org/project/pyabs-client/)): Australian Bureau of Statistics
- [`pybea-client`](https://github.com/hmorao95/pybea-client) ([docs](https://hmorao95.github.io/pybea-client/), [PyPI](https://pypi.org/project/pybea-client/)): U.S. Bureau of Economic Analysis
- `pybls-client`: U.S. Bureau of Labor Statistics
- [`pyoecd-client`](https://github.com/hmorao95/pyoecd-client) ([docs](https://hmorao95.github.io/pyoecd-client/), [PyPI](https://pypi.org/project/pyoecd-client/)): OECD Data Explorer
- [`pystatcan-client`](https://github.com/hmorao95/pystatcan-client) ([docs](https://hmorao95.github.io/pystatcan-client/), [PyPI](https://pypi.org/project/pystatcan-client/)): Statistics Canada (Web Data Service)
- `rnal-client`: Turismo de Portugal registries of local accommodation and hotels
- `sgmai-client`: SGMAI election results (Portugal)
- `sns-client`: SNS Transparency portal (Portuguese National Health Service)
- `ssb-api-client`: Statistics Norway (SSB)

### Central banks and markets

- [`bancaditalia-client`](https://github.com/hmorao95/bancaditalia-client) ([docs](https://hmorao95.github.io/bancaditalia-client/), [PyPI](https://pypi.org/project/bancaditalia-client/)): Banca d'Italia statistical database (BDS)
- [`bde-client`](https://github.com/hmorao95/bde-client) ([docs](https://hmorao95.github.io/bde-client/), [PyPI](https://pypi.org/project/bde-client/)): Banco de España statistics
- [`bpstat-client`](https://github.com/hmorao95/bpstat-client) ([docs](https://hmorao95.github.io/bpstat-client/), [PyPI](https://pypi.org/project/bpstat-client/)): Banco de Portugal BPstat
- [`bundesbank-client`](https://github.com/hmorao95/bundesbank-client) ([docs](https://hmorao95.github.io/bundesbank-client/), [PyPI](https://pypi.org/project/bundesbank-client/)): Deutsche Bundesbank time-series database, SDMX
- [`norgesbank-client`](https://github.com/hmorao95/norgesbank-client) ([docs](https://hmorao95.github.io/norgesbank-client/), [PyPI](https://pypi.org/project/norgesbank-client/)): Norges Bank open data, SDMX
- [`pybis-client`](https://github.com/hmorao95/pybis-client) ([docs](https://hmorao95.github.io/pybis-client/), [PyPI](https://pypi.org/project/pybis-client/)): Bank for International Settlements
- [`pycftc-client`](https://github.com/hmorao95/pycftc-client) ([docs](https://hmorao95.github.io/pycftc-client/), [PyPI](https://pypi.org/project/pycftc-client/)): CFTC Commitments of Traders
- [`pyecb-client`](https://github.com/hmorao95/pyecb-client) ([docs](https://hmorao95.github.io/pyecb-client/), [PyPI](https://pypi.org/project/pyecb-client/)): ECB Data Portal
- [`pyfred-client`](https://github.com/hmorao95/pyfred-client) ([docs](https://hmorao95.github.io/pyfred-client/), [PyPI](https://pypi.org/project/pyfred-client/)): FRED and ALFRED (St. Louis Fed)
- [`riksbank-client`](https://github.com/hmorao95/riksbank-client) ([docs](https://hmorao95.github.io/riksbank-client/), [PyPI](https://pypi.org/project/riksbank-client/)): Sveriges Riksbank (SWEA rates, SWESTR, forecasts)
- [`snb-client`](https://github.com/hmorao95/snb-client) ([docs](https://hmorao95.github.io/snb-client/), [PyPI](https://pypi.org/project/snb-client/)): Swiss National Bank data portal

### Trade, commodities and transport

- `census-trade-client`: U.S. Census Bureau international trade
- `comtrade-api`: UN Comtrade
- `imf-commodities-api`: IMF Primary Commodity Prices
- `pegelonline-client`: PEGELONLINE (German river gauge levels)
- `pyportwatch-client`: IMF PortWatch (port calls and chokepoint transits)
- `unctadstat-client`: UNCTADstat
- `usda-grain-freight-api`: USDA AgTransport grain freight rates
- `wits-api`: World Bank WITS (tariffs)
- [`worldbank-commodities-client`](https://github.com/hmorao95/worldbank-commodities-client) ([docs](https://hmorao95.github.io/worldbank-commodities-client/), [PyPI: `worldbank-commodities`](https://pypi.org/project/worldbank-commodities/)): World Bank Commodity Price Data (the Pink Sheet)

### Agriculture

- `pyagrifood-client`: European Commission Agri-food Data Portal
- `pynass-client`: USDA NASS Quick Stats
- `pypsd-client`: USDA FAS PSD (supply and use balances)
- `sima-client`: SIMA agricultural market prices, GPP (Portugal)

### Environment

- `icnf-client`: ICNF rural fires (Portugal)
- `sniamb-client`: SNIAmb, APA environmental datasets (Portugal)
- `snirh-client`: SNIRH water resources, APA (Portugal)

### Web archives

- [`arquivo-client`](https://github.com/hmorao95/arquivo-client) ([docs](https://hmorao95.github.io/arquivo-client/), [PyPI](https://pypi.org/project/arquivo-client/)): Arquivo.pt, the Portuguese web archive

<!-- docs-wrappers-end -->

## Writing a wrapper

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
retries. The key comes from the `api_key` argument or `EXAMPLE_API_KEY` and
is masked wherever it could show. An error status is raised as
`ExampleError`, and every other answer is recorded for provenance (a streamed
one only with a snapshot). Where an API differs, the subclass overrides a
documented hook (`_check`, `_decode_json`, `_retry_answer` and the others the
`wrapkit.client` module lists) rather than `_send`.

Every wrapper defines its provider's limit as a `RateLimit`, with the page
that states it in `source`, so the code enforces what its README says. An API
with separate limits per endpoint declares them in a `rate_limits` table of
`EndpointLimit` entries.

<!-- docs-usage-end -->

## Modules

<!-- docs-modules-start -->

| Module | What it gives a wrapper |
|---|---|
| `wrapkit.client` | `BaseClient` / `AsyncBaseClient`: session, User-Agent, API key handling and masking, throttle, retries, opt-in disk cache and streamed downloads, declared with class attributes and adjusted through documented hooks |
| `wrapkit.http` | `RetryPolicy` and request functions with retries for requests and httpx; `RateLimit`, `EndpointLimit` and the strict, shared `Throttle` / `AsyncThrottle`; `adapter_session` / `gate_session` for sessions that retry through urllib3 |
| `wrapkit.log` | `package_logger`, `configure_logging` (colored console, plain DEBUG log file) and `RedactFilter`, which masks keys and registered secrets in the HTTP libraries' logs |
| `wrapkit.cache` | `DiskCache` (JSON files named by a digest that leaves secrets out) and `resolve_cache_dir` |
| `wrapkit.frames` | `tidy_frame` / `empty_tidy` (date, dimensions, value, unit), `as_polars`, `snake`, `period_start` / `period_end` |
| `wrapkit.incremental` | `update_frame`, the whole update of a stored CSV (dry run, column guard, run log, status line), with `read_existing`, `select_new`, `upsert`, `lookback_start` and `last_date`; `revisions="keep"`, `import_vintages`, `as_of` and `revision_report` for vintages |
| `wrapkit.io` | `write_frame` (CSV, Excel, Parquet or JSON; byte-stable, atomic, optionally with a provenance record) and `frame_digest` |
| `wrapkit.provenance` | `Retrieval` records of the answers clients accept, `Recorder` / `session_recorder`, `write_record` / `read_record` for `<file>.provenance.json`, and `record_matches` (whether it still describes the file) |
| `wrapkit.snapshot` | `Snapshot`: records raw answers and replays them without the network or a key; `python -m wrapkit.snapshot` lists and verifies one |
| `wrapkit.cli` | python-fire helpers: `run` (a short `Error: ...` line and exit 1 for expected errors), `resolve_out`, `bind_bool_flags`, `set_parse_fns` and others |
| `wrapkit.testing` | pytest plugin for wrapper test suites (`pytest_plugins = ["wrapkit.testing"]`, `testing` extra): a clock without real sleeps, fresh throttles, a scripted local HTTP server, fake sessions and responses |
| `wrapkit.layout` | `python -m wrapkit.layout check`: checks a wrapper repository against the shared layout |
| `wrapkit.sdmx` | SDMX parsing: flow references and keys, structure messages, SDMX-CSV to a typed frame, `to_tidy` / `to_wide` |
| `wrapkit.statsuite` | URLs, query parameters and answer handling for .Stat Suite SDMX services (OECD, ABS, Istat) |
| `wrapkit.odata` | OData 2 to 4: query options, `$filter` building with quoted literals, paging and page parsing |
| `wrapkit.ckan` | CKAN Action API and DataStore: URLs, checked parameters, SQL quoting, paging and typed frames |
| `wrapkit.opendatasoft` | Opendatasoft Explore API v2.1: URLs, checked queries, ODSQL quoting, paging and parsers |

The API reference documents every class, function and parameter.

The SDMX and platform modules (`sdmx`, `statsuite`, `odata`, `ckan`,
`opendatasoft`) send no request: a wrapper builds the URL and parameters with
them, fetches the answer with `wrapkit.http` and hands it back to be parsed.
They know no service's address, quote every value that goes into a URL or a
query language, so a user's input cannot change a query, and raise errors with
the wrapper's own exception class, naming its service.

<!-- docs-modules-end -->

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
`git ls-remote https://github.com/hmorao95/wrapkit 'refs/tags/v0.11.11^{}'`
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
    uses: hmorao95/wrapkit/.github/workflows/wrapper-ci.yml@<sha> # v0.11.11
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
    uses: hmorao95/wrapkit/.github/workflows/wrapper-docs.yml@<sha> # v0.11.11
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

## Development

```bash
uv sync
uv run pytest
```

[AGENTS.md](AGENTS.md) lists the full quality gate CI runs (ruff, codespell,
deptry, interrogate, mypy, ty and pytest with at least 95% coverage), the
docs build, the conventions and the release steps. Tests never hit the
network. Changes are recorded in [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use wrapkit, please cite it (see `CITATION.cff`):

> Morão, H. (2027). *wrapkit* (v0.11.11) [Software].
> https://pypi.org/project/wrapkit/

## Versioning

Semantic versioning. Wrappers depend on a minor range such as
`wrapkit>=0.11,<0.12`, so a new minor release only reaches a wrapper when its
range is bumped. The floor may name a patch release (`wrapkit>=0.11.6,<0.12`),
so that earlier ones, without its fixes, cannot be installed.

## License

MIT
