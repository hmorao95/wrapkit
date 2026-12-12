# wrapkit

Shared infrastructure for the data-API wrappers in
[github.com/hmorao95](https://github.com/hmorao95): logging with secret
redaction, retries and a strict throttle, tidy frames, incremental updates,
file output, python-fire helpers and SDMX parsing. Each wrapper used to carry
its own copy of this plumbing; wrapkit holds it once, so a fix lands in one
place.

wrapkit holds only generic, secret-free code. Endpoints, request building,
parsing of a single source's formats and each wrapper's public API stay in the
wrapper.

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
