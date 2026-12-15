# wrapkit

Shared infrastructure for the data-API wrappers in
[github.com/hmorao95](https://github.com/hmorao95): logging with secret
redaction, retries and a strict throttle, tidy frames, incremental updates,
file output, python-fire helpers, SDMX parsing and helpers for the .Stat
Suite, OData, CKAN and Opendatasoft platforms. Each wrapper used to carry
its own copy of this plumbing; wrapkit holds it once, so a fix lands in one
place.

wrapkit holds only generic, secret-free code. Endpoints, parsing of a single
source's formats and each wrapper's public API stay in the wrapper. What many
sources share lives here: the SDMX standard, and the request building and
answer parsing of the platforms they publish on (.Stat Suite, OData, CKAN,
Opendatasoft), never the requests themselves.

```{toctree}
:maxdepth: 2

installation
modules
usage
layout
wrappers
api
changelog
```
