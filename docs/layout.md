# Wrapper layout

```{include} ../README.md
:start-after: <!-- docs-layout-start -->
:end-before: <!-- docs-layout-end -->
```

## Shared workflows

```{include} ../README.md
:start-after: <!-- docs-workflows-start -->
:end-before: <!-- docs-workflows-end -->
```

## Checking the layout

`wrapkit.layout` checks a repository against this layout, so the drift that
creeps in between releases (a wrapkit range in AGENTS.md that fell behind
`pyproject.toml`, an `:exclude-members:` line without the settings added in a
later release, a stale CHANGELOG compare link) is caught in CI rather than by
a reader:

```bash
uv run python -m wrapkit.layout check            # the current directory
uv run python -m wrapkit.layout check --release v1.2.3
uv run python -m wrapkit.layout --explain F4
```

It uses the standard library only, reads the files `git ls-files` lists (so
untracked build output such as `docs/_build/` is never read; `--no-git` walks
the tree instead) and never imports the checked package: classes are found by
parsing the source.

Options:

- `--select RULE[,RULE...]` and `--ignore RULE[,RULE...]`: rule IDs, or a
  group letter such as `F` for every CHANGELOG rule.
- `--strict`: warnings fail too.
- `--release [VERSION]`: release mode. The version checks (E2, E3) become
  strict and `[Unreleased]` must be empty; with a tag such as `v1.2.3` or
  `1.2.3`, the tag, `pyproject.toml`, `__version__`, the CITATION `version`
  and the newest CHANGELOG heading must all agree.
- `--format text|json|github`: one finding per line in ruff's style
  (`CHANGELOG.md:12:1: F4 error ...`) and a count, a JSON object with the
  findings and the counts, or GitHub Actions `::error` / `::warning`
  annotations.
- `--list-rules`, `--explain RULE`.

The exit code is 0 when there is no error (warnings are still printed), 1 when
there are errors (or warnings under `--strict`) and 2 for a usage or
configuration problem: not a wrapper repository, a bad `[tool.wrapkit.layout]`
table, an unknown rule, an exception without a `reason`.

A repository that differs on purpose says so in its `pyproject.toml`:

```toml
[tool.wrapkit.layout]
ignore = ["A6"]           # rule IDs, repository-wide
coverage-floor = 90       # must equal [tool.coverage.report] fail_under

[[tool.wrapkit.layout.exceptions]]
rule = "B6"
paths = ["src/example/compat.py"]
reason = "compatibility shim; re-exports only"
```

Every exception needs a `reason`. One that no longer matches any finding, with
or without `--release`, is reported (X1), so it does not outlive its reason.

### Rules and settings

"pkg" is the package named in `[tool.hatch.build.targets.wheel] packages`, and
`example-client` stands for any wrapper. The tables below are generated from
`wrapkit.layout.RULES` and `wrapkit.layout.CONFIG_KEYS`.

<!-- layout-reference -->
