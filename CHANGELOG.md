# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.11.11] - 2027-01-02

### Added

- A citation file, `CITATION.cff`, and a citation section in the README.
- Keywords for economics, statistics and the supported data platforms.

### Changed

- The standard README badges of `wrapkit.layout` no longer include PyPI, zizmor
  and Keep a Changelog, and now include ty, after mypy. Rules G2 and G3 report a
  README that still shows the old set; G3 now asks for the Downloads badge.

## [0.11.10] - 2026-12-26

### Added

- `upsert`, `update_frame` and `revision_report` in `wrapkit.incremental` take
  `tz`, the time zone of vintages without one, as `as_of` does. A wrapper that
  passes it must require this release.
- `provenance.record_matches(path)` tells whether a data file has a provenance
  record that describes it as it is now. A wrapper that calls it must require
  this release.
- `http.RedirectGate.hooks_for` returns the `hooks` argument that paces the
  redirects of one request, and `snapshot.Snapshot.recorded_in_this_run` tells
  whether this Python process recorded an entry. wrapkit's own clients use them.
  A wrapper that calls either must require this release.

### Fixed

- A misspelt option stops the program before the command runs. `tool update-csv
  out.csv --towns=Oeiras` used to fetch and store the unfiltered data, and only
  then reported `--towns` with exit code 2. The exit code is the same; the file
  is no longer touched. This covers commands whose return annotation is plain
  data (`str`, `dict[str, Any]`, `None`); Fire handles any other command as
  before. **A file updated by such a call holds rows that were not asked for:**
  delete it, then fetch it again. If it is kept with `revisions="keep"`, rename
  it instead, because its past values cannot be fetched again.
- `tidy_frame` writes a whole number in a dimension as `110`, also when the
  column has a missing value or decimals (`1.0` next to `2.5` is now `1`).
  Before, one gap turned the column into `110.0`, and the next update stored
  those rows twice. **If a dimension of a stored tidy file holds values such as
  `110.0` that were fetched as numbers,** the next update raises `ValueError`
  and says how to repair the file, instead of adding those rows a second time as
  `110`.
- `period_start`, `period_end` and `tidy_frame` raise `ValueError` for a date in
  digits that does not start with its four-digit year. `01/11/2026` was read as
  11 January but `13/11/2026` as 13 November, and `26-11-01` as 26 November
  2001. Write `2026-11-01`, or read a column with `pandas.to_datetime(column,
  format="%d/%m/%Y")` first. `period_start` and `period_end` still accept a day
  that has one reading and ends with a four-digit year, such as `30/11/2026` or
  `11/30/2026`; `tidy_frame` does not, because a column can hold both kinds.
  **Tidy files made from such dates may hold swapped
  days and months:** delete the file, then fetch it again; an update alone
  leaves the wrong rows beside the right ones. Rename a file kept with
  `revisions="keep"` instead, and start a new one.
- `tidy_frame` reads period labels as `period_start` does. `201112` became 20
  November 2012, `2024-M06` six seconds past midnight on 1 January, and the
  number `2024` a moment in 1970. **Delete files with such dates, then fetch
  them again;** an update alone leaves the wrong rows in the file. Rename a file
  kept with `revisions="keep"` instead, and start a new one.
- `period_start` and `period_end` read `2Q2024` and `24Q2` as a whole quarter;
  an end bound used to stop at its first day. Labels that do not give their year
  and period for certain (`2024-T2`, `M06 2024`, `Jun-24`, `06/24`, `Jun`) raise
  `ValueError` instead of giving a wrong date. The message shows how to write a
  period.
- `tidy_frame` keeps dates before 1678 and after 2261, as `datetime64[us]`,
  instead of raising `OutOfBoundsDatetime`.
- With pandas 2, `tidy_frame` reads numbers given as text exactly; the last
  digit could be off. **The first update of a stored file may therefore report
  such values as revised, once,** although the source did not change them. With
  `revisions="keep"` they stay in the file as past values.
- `snake` spells umlauts in capitals as one word: `GRÖSSE` gives `groesse`, not
  `groe_sse`. **A column of that kind gets a new name:** rename it in stored
  files, or `update_frame` raises `SchemaChangeError`.
- `as_text` returns a decimal number as typed, so `--start 2024.10` is October,
  not January.
- `literal_keeping_codes` keeps codes such as `16E0603` as text (they became
  `inf`), and no longer puts quotes into plain text or joins `[01 02]` into one
  code.
- `bind_bool_flags` accepts `--no-cache False`; it used to switch the flag on.
- `set_parse_fns` also applies to `*args` and class methods.
- `run` masks keys in usage errors and in everything else a command writes to
  stderr.
- `run` explains what to do when the output cannot hold a letter, as in a file
  or a pipe on Windows: the message names the letter, the encoding and the
  setting `PYTHONUTF8=1`. The exit code is still 1, and the output is not
  altered.
- `wrapkit_fresh_throttles` leaves tests marked `live` alone, so they keep to
  the provider's limit.
- `FakeResponse` can be streamed and closed. With `encoding=None` it takes its
  encoding from the headers, as a live answer does, and encodes a `text` body
  with it.
- An update no longer revises or duplicates rows whose values the CSV only
  spells differently: numbers of 10^16 and more, `float32` values, and datetime
  columns not named in `date_cols`. With `revisions="replace"`, rows stored
  twice for this reason are joined at the next change, and the newest is kept.
  For an id of 10^16 or more that the update does not fetch, it can be the older
  one; fetch such a file anew.
- Whole numbers above 2^53 are no longer rounded when a column has a gap or
  meets decimals. **Rounded numbers in existing files cannot be recovered**, and
  an update takes them for unchanged: fetch the data into a new file.
- Text such as `:` or `c` in a number column stays in stored rows; an update
  erased it. Fetch those rows again. Such text is a value of its own now, so a
  stored `na` whose new value is missing counts as revised, once.
- A change in a text column such as `1` to `1.0`, or `1.10` to `1.1`, is stored.
  It was ignored. The other way round it still is, because pandas writes a
  number as `1.0` or `1.1`, so the file may hold the same number.
- `update_frame` with `record` adds its requests to the provenance record; it
  replaced the earlier ones. A missing or outdated record is repaired by the
  next run with `record`, also when the data did not change.
- `update_frame(dry_run=True)` raises what the real update would raise before
  writing, and counts the rows the file would have.
- `value_cols` that seem misspelt raise `ValueError`, also in `import_vintages`,
  which returned an almost empty table. Changes in such a column were never
  seen. A name that is close to another column's, such as an optional `flag`
  beside `flags`, raises too while the source does not send it: leave it out
  until then.
- `update_frame` accepts a key column that is new or gone (with
  `allow_schema_change`) and column names that are numbers.
- A line cut short in `<file>.updates.jsonl` no longer makes the log unreadable.
- `update_frame`, `select_new` and `import_vintages` raise `ValueError` when the
  stored rows have codes such as `110.0` and the new rows write `110`. wrapkit
  up to 0.11.9 wrote `110.0` for a dimension with a gap or decimals, and each
  such row would count as new. **To repair the file and keep its vintages,**
  read it with `pandas.read_csv(path, dtype=str, keep_default_na=False)`, remove
  the ending from that column with `.str.removesuffix(".0")`, write it with
  `write_frame` and update again. When a file without vintages holds the same
  rows under both spellings, nothing shows which are newer: fetch the data into
  a new file. The error says which of the two applies.
- `import_vintages` keeps a row that repeats the value before it. It dropped
  such rows, so correcting an earlier vintage in a later call brought a wrong
  value back. `as_of` may now show a later vintage for an unchanged value.
  **Files already imported lack those rows:** import the full history again.
- A vintage given as a number, a year, a month or an unclear text raises
  `ValueError`, also as the cut-off of `as_of`. `20240215` was stored as 1970
  and `"201201"` as 20 December 2001. A column of dates is stored as dates, not
  as midnight UTC. **To repair a file,** import the vintages again as dates.
  First delete `published` rows whose vintage begins with `1970`, or falls on
  the 20th of a month in 2001–2012 and is not a real date of publication.
- With the default `revisions="replace"`, a data column called `vintage` is
  compared and updated like any other. Its changes were ignored. The next update
  corrects the file.
- An update with `revisions="keep"` raises `ValueError` when the new rows hold
  several vintages of one key. It kept the last one only. Use `import_vintages`.
- `last_date(by=...)` counts series with a blank key, and returns a time marked
  UTC when the stored times have an offset.
- Dates and cut-offs work in zones whose clocks change at midnight, and
  `9999-12-31` means every vintage. `upsert`, `update_frame` and
  `revision_report` take `tz`, as `as_of` does.
- Local times on both sides of a clock change, offsets with seconds, years such
  as `1600`, and days outside 1677–2262 beside other dates no longer make an
  update fail. Years before 1000 are written with four digits; pandas 2 wrote
  `900-01-01`, which the next update refused. Such files are corrected when they
  are next written. Add the zeros by hand to years of one or two digits.
- With pandas 2, a time such as `0001-01-01T00:00:00+01:00` is no longer read as
  a date in 1972 or 1973.
- `-0.0` is no longer stored as a revision of `0`.
- The rows that 0.11.9 says how to drop from a file of kept vintages, under
  "Rows with repeated labels", need another way now, because `import_vintages`
  keeps them. They are harmless: `as_of`, `revision_report` and later updates
  read past them. To drop them from a table without published vintages, keep a
  copy of the file, read it with `read_existing`, sort it with `ordered =
  stored.sort_values("vintage", kind="stable", na_position="first")`, take
  `values = ordered[value_cols].astype("string").fillna("")` and `before =
  values.groupby([ordered[key] for key in key_cols], dropna=False).shift()`,
  then `repeated = values.eq(before).fillna(False).all(axis=1)`, and write
  `stored.drop(index=repeated.index[repeated])` with `write_frame`.
- Observations of one series whose period label was not recognised (`2024-T1`,
  `2024-01-01T01:00:00`) all got a blank date, so `sdmx.to_wide` and any update
  by key and date kept only one of them. `sdmx.with_dates` and
  `sdmx.typed_frame` now date SDMX's trimesters, days of the year, times and
  ranges. A time with a zone is dated in UTC, so it can fall on the day before.
  Such labels are still refused as the start or end of a query, since "T2" often
  means the second quarter. Delete a stored file with blank dates and fetch it
  again.
- Period labels that are still unknown leave the date blank, and the log of
  `wrapkit.sdmx` now names them. `sdmx.to_tidy` and `sdmx.to_wide` raise a
  `ValueError` when a series has several, instead of returning rows that cannot
  be told apart. An update of a long file by key and date still keeps only one
  of them per series.
- Two periods of one series that start on the same day (`2024-Q1` and `2024-T1`)
  now raise a `ValueError` when one of them is a trimester, a day of the year, a
  time or a range, since a table by date would lose one.
- With pandas 2, `sdmx.typed_frame` and `sdmx.with_dates` misread the last digit
  of about one long decimal in eight. They now read decimals exactly; the first
  update may report such stored values as revised once.
- One period outside the years 1678 to 2261 failed a whole SDMX-CSV answer. The
  dates of such an answer now have microsecond resolution.
- When several attribute rows described the same series, only the last one was
  used. They are now joined.
- An SDMX-CSV answer without labels whose component ids are not in capitals lost
  every second column, and its series were merged. It is now read whole. Delete
  a file stored from such an answer and fetch it again.
- The measure dimension was left out of the key, and dimensions were sorted by
  their stated positions. Dimensions now follow the order of the message, as
  SDMX defines.
- `Availability` used one region of a constraint in SDMX-JSON, counted excluded
  codes as available and read `2024-M06` as 1 January. It now joins the included
  regions, leaves out excluded codes and reads period labels.
- `parse_structure_xml` and `parse_structure_json` returned the first version
  sent, whatever version was asked for. They now return that version or raise.
- A deletion of a whole series was dropped, and its text could fill an attribute
  of live rows. `sdmx.deleted` now returns it. A deletion that fills an
  attribute is about that attribute only.
- `end="9999"` with a start raised an error about the year 10000. It is now
  accepted.
- A web page or an answer that ends inside a quoted cell raised a pandas error,
  and an SDMX error message sent with status 200 gave an empty list. All raise
  the wrapper's own error with the service's text, which `statsuite.error_text`
  now reads too.
- A dimension called `UNIT`, `VALUE`, `DATE` or `KEY` raised. Its column now has
  an underscore after the name (`unit_`). A component called `ACTION` whose
  codes cannot be told from the marks of deleted observations raises a clear
  error instead of deleting rows.
- `FlowRef.text` with a version and no agency named another dataflow;
  `unit_label` gave `USD x 10^6.0` for a multiplier read back as `6.0`;
  `build_key` turned missing values and `5.0` into wrong keys; a code list set
  on the concept was reported as free text; text observations disappeared
  without a word. All five are fixed.
- `write_frame` without `record` left an old provenance record beside the new
  file without a word. It now logs a warning. To replace the record, write the
  file with `record=` or call `write_record` after it; or delete the record.
- `write_frame` and `write_record` failed at once when another program had the
  file open. They now try for up to a second, then raise a `PermissionError`
  that says so, and the file that could not be replaced stays as it was. If only
  the record is open, `write_frame(record=...)` has already written the new data
  file.
- On Windows, both could hang in a folder that refuses new files. They now raise
  a clear `PermissionError` at once.
- On Windows, a file from `write_frame` could be opened only by its owner and
  administrators, also when it replaced a file that others could open. New and
  rewritten files now have the access rights of their folder. Files written
  before get them when they are written again. Rights given by hand to a single
  file are not kept: give them to the folder.
- On Linux and macOS, a file that `write_frame` writes again keeps its mode, and
  a provenance record can be read by those who can read its data file. Records
  were readable by their owner only.
- `formula_guard` and its warning missed formulas after spaces, a byte order
  mark or a line break, with full-width signs, and in some columns and headers.
  They now find them, and no longer mark numbers such as `-1,234.5` or `-3%`.
  Write files meant for a spreadsheet again. A formula after a semicolon is
  still not found, which matters where Excel splits CSV files at semicolons:
  write an `.xlsx` file there.
- Excel files with repeated column names, or with dates before 1900 or in
  several time zones, failed or held wrong cells. Early dates and times of
  several zones are now text. Write these files again.
- Parquet files of the same data differed between runs, because they held the
  time and the source of each request. They no longer do, and change once. The
  provenance record beside the file has both. **A frame read back from such a
  Parquet file has no access dates**, so a record made from it with
  `record=True` lacks them, and a warning says so. Pass
  `record=read_record("data.parquet").retrievals` instead. wrapkit 0.11.9 and
  older cannot read requests without a time.
- `.zip` and `.tar.gz` files held the time of writing. They no longer do, and
  change once.
- `data.json.gz` held CSV. It now holds JSON, as do the other compressed `.json`
  names. Rename older files to `.csv.gz` or write them again. A compressed Excel
  or Parquet name, such as `data.xlsx.gz` or `data.parquet.gz`, is now an error;
  `fmt="parquet"` still allows the latter.
- Files named `.TAR.BZ2` or `.TAR.XZ` in capitals were not compressed. They now
  are.
- After `Recorder.clear()`, an earlier `mark()` lost later requests. It now
  holds.
- `frame_digest` skipped most of an array of more than 1,000 values in a cell,
  so different data could have the same digest. Digests of such data change; all
  others stay. Its documentation now says how to read a CSV back so that the
  digest is the same.
- On pandas 2, durations not held in nanoseconds were wrong in JSON by a factor
  of 1,000 or more, and on every version durations of 292 years or more could be
  wrong. Both are now right. Write these files again.
- On pandas 2, dates before the year 1000 were written to CSV as `1-01-01`. They
  now have four digits. Write these files again.
- Two GET requests with different bodies, or one that follows redirects and one
  with `allow_redirects=False`, no longer share a cached or recorded answer.
  Their cached answers are fetched once more. A plain GET can still get such an
  older answer from the cache until it expires: delete the cache folder if your
  code sends both kinds. Snapshots recorded with wrapkit 0.11.9 or earlier still
  replay, but stop with `SnapshotMiss` where they show that the answer belongs
  to the other request; if the build makes two such requests, record it again
  into an empty folder.
- Numpy arrays, pandas Series and indexes, generators and `map` objects as
  parameter values no longer get another request's answer from the cache. The
  key was made of their printed text, which leaves out the middle of a long
  array, rounds decimals or is a memory address. **A cache used with such values
  may hold wrong answers: delete its folder.** Every cached request with an
  array, a Series, an index or a set of text is fetched once more; older
  snapshots of requests with arrays still replay. Keys of single values, and of
  lists and tuples of them, have not changed.
- The async client sends the same query as the sync one. It dropped the query of
  an address, such as a next-page link, when parameters were given too, sent
  `None` as an empty value and `True` as `true`. **Answers it cached or recorded
  for such requests may be the wrong page: delete the cache folder and record
  those snapshots again.** The provenance record now lists the parameters as
  sent. An async GET with a body no longer fails with `TypeError`.
- A request sent twice while recording a snapshot no longer loses an answer
  without a word. The last answer replaced the first, even when it was an error.
  A warning on the `wrapkit.snapshot` logger now says when the answers differ,
  and an error no longer replaces a good answer that the same Python process got
  before. If a build failed only on replay, record it again into an empty
  folder.
- The tokens of an OAuth answer are stored in a snapshot as `***`. **Snapshots
  recorded from a token request before may hold usable tokens: search them
  before you publish, and revoke any you find.**
- A snapshot replays without the key when the key was in the address, in a
  nested field or in a form given as pairs. Older snapshots of such requests
  still replay with the key they were recorded with; to replay them without it,
  record again in an empty folder.
- The key stays on its own host when a session's hooks were replaced after the
  client was made. Sessions whose hooks are one function, a tuple or empty no
  longer fail.
- A `.netrc` entry for the host no longer replaces a key sent in
  `Authorization`.
- A key with a line break or another character no header can hold gives a clear
  error that does not show the key.
- The key is masked in request names passed to hooks, and when it is the user
  name of the address.
- With `chain_transport_cause`, a request sent while another error was being
  handled named that error as a cause of its own, and could show a key it
  quoted. The chain now ends before it.
- A file sent as a request body was empty on a retry, and the answer looked
  good. Files are now rewound. A generator or a pipe that was already read is
  not sent again: the first answer or error is the result, with a warning. Check
  data uploaded or queried this way after a retry.
- Generators as parameters are sent whole: writing the log line used them up.
- On Windows a request could stop with `PermissionError` when another program
  had the daily count file open. The save is now tried again. If it still fails,
  the request goes ahead, a warning says so, and the quota holds only within
  that program until the file can be written. **Upgrade wrapkit in every
  environment that shares a daily quota:** next to a new version, 0.11.9 and
  older fail this way more often, and an idle program with an older version can
  still erase the count.
- An idle program could erase the daily count of another one. The file is now
  read again and merged before each save. Counts already lost cannot be
  recovered; they are correct again after 24 hours.
- Sync and async clients of one host, or async clients in several threads,
  exceeded the rate limit and the daily quota together, and a sync client's wait
  froze the async one's event loop. They now share one limit, and waiting for a
  turn no longer stops an event loop. Threads that start at the same time now
  share one endpoint limit too.
- A clock that was once wrong could block a daily quota for months. Times more
  than a day in the future are now ignored, so the longest block is about 48
  hours; such a file repairs itself.
- With a lowered quota, "the next request is allowed in ... h" named too early a
  time. It is now right.
- A damaged daily count file could stop every request with `OverflowError` or
  `RecursionError`. It is now replaced, like any other unreadable one.
- Two throttle keys that differ only in a character such as `/` share one count
  file and overwrote each other's count. The file now counts the requests of
  both.
- `Retry-After: 0` used up all retries at once. The normal backoff now applies.
- `ThrottledRetry` ignored a policy's own `wait()` for 429 and 503. It now uses
  it.
- `gate_session` dropped the retry policy, refused statuses and longest wait of
  a session wrapkit built. It now keeps them.
- `throttle_redirects` had no effect with `retries="wrapkit"`. It now paces and
  counts redirects there too.
- Requests sent while a certificate error was being handled were not retried.
  They are now, and so is `httpx.ProxyError`, as with `requests`.
- Very long retry series ended in `OverflowError`, and messages read "retry
  after Nones" or "900 secondss". Both are fixed.
- JSON that starts with a byte-order mark, or is in UTF-16 or UTF-32, was
  refused as "not JSON" by one or both clients, and an error message in it was
  lost. Both clients now read it.
- With `response_encoding = None`, an answer read back from the cache or a
  snapshot could give other text than the live one (`Brás` in windows-1252 came
  back garbled), and the async client forgot the `default_encoding` of the
  caller's `httpx` client. Stored answers now read as the original did. Existing
  caches and snapshots keep working; record a snapshot again only if it was made
  with a custom `default_encoding`.
- `response_encoding` had no effect on the JSON of the async client. It now
  means the same on both clients.
- An error answer such as `{"error": true, "reason": "..."}` was reported as
  "True". The message now shows the whole answer. An error answer without a body
  says "Not Found" on replay too, not "no details".
- A redirect or next-page link to a malformed address raised a bare
  `ValueError`, `UnicodeDecodeError`, `httpx.InvalidURL` or `urllib3` error. It
  now goes through `_transport_error`, so the wrapper's own error is raised,
  with the key masked.
- A connection cut while a streamed file was being read raised a raw `requests`
  error, and a cut error answer lost its HTTP status. Both now raise the
  wrapper's error, the second with the status.
- `resp.raw` of a streamed answer is no longer empty while a snapshot is
  recorded or replayed, and has the `stream` method and the headers of a live
  one. Files copied from it were empty: make them again.
- The async client failed with `UnicodeEncodeError` on a stored answer whose
  headers hold a non-ASCII character. It now reads it; nothing has to be fetched
  again.
- An answer in a compression `httpx` cannot undo came back from the cache or a
  snapshot without the `Content-Encoding` header that says so. The header is now
  kept.
- A form body with a date, a `Decimal` or a numpy number can be cached and
  recorded. An unusable body is refused before the request is sent, not after.
- Deleting the cache folder while a client is open no longer makes its cached
  requests fail. The next answer makes the folder again.
- `python -m wrapkit.snapshot verify` and `list` fail for a folder that holds no
  entry, such as the one above a snapshot. `verify` said `OK: 0 entries`.
  Redirected output on Windows no longer stops at a letter outside the code
  page.
- The digest of a snapshot whose namespaces mix capitals and small letters is
  the same on every system. Published digests computed on Windows are still
  accepted.
- On Windows, a cache key no longer gets the answer of one that differs only in
  letter case, and recording no longer writes through a junction. A file of
  deeply nested JSON counts as unreadable instead of raising `RecursionError`.
- On Windows, storing an answer in a folder that refuses new files fails at
  once; it never returned. An entry that is read-only, or a folder at its name,
  no longer costs up to a second per answer. Ctrl+C while an answer is stored no
  longer leaves a `.tmp` file in the cache or the snapshot; those already there
  can be deleted.
- `ckan.parse_datastore`, `opendatasoft.parse_records`,
  `opendatasoft.parse_export` and `odata.to_frame` keep long whole numbers exact
  when the column has an empty cell. `ckan.parse_datastore` also keeps them in
  columns declared `numeric`, with or without an empty cell. Numbers above
  `2**53` (about 16 digits) were rounded, so two close ids could become equal
  and an update keyed on them dropped a row. A column that holds such a number
  is now `Int64` instead of `float64`, if it is declared `numeric` or has no
  declared type and a gap. **Files already written may hold rounded ids or lack
  rows:** if a column has numbers of 16 digits or more, and gaps or the type
  `numeric`, delete the file and fetch it again.
- Three limits remain for such numbers. Pages parsed one by one can still be
  rounded when they are joined, if the column is `float64` in one page (small
  numbers with a gap, decimals, or small `numeric` values) and `Int64` in
  another: parse the rows of all pages in one call, or declare the column `int`
  in `wrapkit.opendatasoft`. In a column with no declared type and a gap,
  numbers of `2**63` or more are now Python integers: CSV and JSON keep them
  exactly, but they can no longer be written to Parquet, which 0.11.8 did with
  rounded values. In a CKAN `numeric` column, numbers of `2**63` or more are
  still rounded.
- The same parsers, `ckan.packages_frame` and `ckan.resources_frame` read dates
  before 1677 or after 2262, such as `9999-12-31` for "no end date", with pandas
  2. One such date made the whole page unreadable. The column is then
  `datetime64[us]`; other dates are read as before. With pandas 2, a page with
  such a date still cannot be joined with a page of ordinary dates
  (`OutOfBoundsDatetime`): parse the rows of both in one call, convert the
  ordinary column with `.dt.as_unit("us")` first, or use pandas 3.
- `odata.to_frame` no longer fails at random with `FloatingPointError` on a
  column of `/Date(...)/` values with gaps with pandas 2. It happened mostly for
  dates from 1967 to 1969, and the same page could be read on a second try.
- `opendatasoft.needs_export` and `opendatasoft.pages` no longer take the
  `total_count` of a query with a `group_by` for the number of all groups. A
  portal may count only the groups in the answer, so groups could be left out
  without a warning. With `grouped=True`, `needs_export` is now always `True`
  and `pages` raises `ValueError`: use the exports endpoint, which returns every
  group. Run again grouped queries that were paged this way.
- `ckan.sql_literal` writes a NumPy number as `2.5`, not `np.float64(2.5)`,
  accepts `Decimal`, and refuses a missing date (`NaT`), which it wrote as the
  text `'NaT'`.
- A next-page link with a bad port or a broken host raises the caller's error
  class in `odata.parse_page` and `ckan.parse_datastore`, not a bare
  `ValueError`.
- `ckan.parse_datastore` reads the text `"NaN"` in a number column as a missing
  value, and whole numbers sent as text beside an empty cell with pandas 3. Both
  made the page unreadable. A number too large for its column raises the
  caller's error class instead of `OverflowError`; so it does in
  `wrapkit.opendatasoft`.
- `ckan.parse_datastore` refuses a SQL result with two columns of one name, as a
  join returns. It failed with `AttributeError` or showed one column's values
  twice. Rename one with `AS`.
- `ckan.packages_frame` and `ckan.resources_frame` keep titles and descriptions
  sent as one text per language; they came back empty. A size, count, flag or
  time that cannot be read raises the caller's error class with the field's name
  and the `id` of the resource or package, and empty text there is a missing
  value.
- `odata.to_frame` no longer uses a pandas rule that a later version removes.
- A key pasted over two lines was printed in full by the error it caused,
  because the HTTP library quotes it with the break written as `\n`. Secrets are
  now also masked with the escapes Python's `repr` and JSON write (`\n`, `\x2f`,
  `\u200b`), with HTML references (`&#x2F;`, `&#43;`, `&amp;`) as an error page
  writes them, and where the accents of a key were misread. **A snapshot
  recorded from such an answer before this release may hold the key** in one of
  these spellings, where a search for the key as you type it finds nothing.
  Record it again before publishing it, or search it for the longest run of
  letters and digits in the key.
- Over HTTP/2, the `hpack` library logged the key header at DEBUG in clear. Its
  loggers are now in `HTTP_LOGGERS`, and a `RedactFilter` with a parameter name
  or a registered secret shows the compressed header blocks, from which the key
  can be read back, by their size only. **Log files written at DEBUG over HTTP/2
  before this release may hold the key:** delete them, or replace the key if
  they were shared.
- A secret made only of digits, such as a client number, was masked inside
  longer numbers, so `9120250331.5` was stored in a snapshot as `91***.5`. It is
  now masked only where it stands by itself or is padded with zeros. A snapshot
  damaged this way must be recorded again.
- A registered secret that holds `&`, a quote or a space was cut after
  `api_key=`, and its end stayed in the log line. It is now masked whole.
- `RedactFilter` never matched a parameter name that starts with a symbol, such
  as `$$app_token`. It now does, also percent-encoded as `%24%24app_token`.
- A log call with the wrong number of arguments stopped the program once a
  `RedactFilter` was installed. `logging` now reports it on stderr and the
  program goes on, as without the filter; secrets in the reported arguments are
  masked.
- With more than 256 secrets registered in one filter, every log line took about
  a second. It no longer does.
- The documentation now says that a key shorter than eight characters is not
  looked for in the answers a snapshot stores, and which spellings of a key are
  not recognised (base64, UTF-16, a `+` read back as a space).
- The layout checker no longer crashes on Windows when its output is redirected
  and a message quotes a character outside the code page (an emoji, a Greek or a
  Polish letter). The report was lost and the exit code was 1 even for warnings.
  Such a character is now written as an escape (`\U0001f41b`); other output is
  unchanged.
- The layout checker reads files saved with a byte-order mark. It skipped such a
  Python file, so its violations passed, and reported a correct `__init__.py` or
  CHANGELOG.
- The layout checker finds violations it used to miss. **A repository with one of
  these now gets a finding:**
  - a release badge that shows another repository (G1);
  - settings attributes on the API page when `BaseClient` is imported under
    another name or the page uses `automodule` (H1, H2);
  - an exception class outside `exceptions.py` that has the name of a built-in
    one or derives from one imported under another name (B2);
  - imports of wrapkit's private modules (B7);
  - a README section that exists only as a comment in a code block (K2);
  - Dependabot entries, Python versions and calls of `wrapper-ci.yml` that are
    commented out (A7, I8, J1).
- The layout checker no longer reports these valid forms:
  - `include-group` in the `dev` group, and a dependency such as `pandas<3.0` in
    a CI command;
  - a list of Python versions or a command written over several lines, also with
    a backslash;
  - `"permissions":` in quotes and `persist-credentials: "false"`;
  - a comment after a Dependabot entry, and a `##` line in a CHANGELOG code
    block;
  - an annotated `__version__`, and `-m "not (live or slow)"`;
  - an exception that only `--release` needs, which it called stale (X1).
- The README and the `wrapkit.client` docstring say which answers are recorded
  for provenance. An answer raised as an error is not, and a streamed download is
  recorded only when a snapshot records or replays it. The code is unchanged.

### Changed

- The layout checker accepts a wrapkit range that starts at a patch release,
  `wrapkit>=0.11.6,<0.12`, besides `wrapkit>=0.11,<0.12`, and a ceiling written
  `<0.12.0` (D1). `uv.lock` and the running wrapkit must then be at or above that
  release (D2, D4), and the docs must state the range as `pyproject.toml` writes
  it (D3).

## [0.11.9] - 2026-12-26

### Fixed

- Updating a file of kept vintages without `revisions="keep"` no longer deletes
  its history. `update_frame` and `upsert` used the default, `"replace"`, kept
  the last row of every key and dropped the older vintages. They now raise
  `ValueError` and write nothing, on a dry run too, unless the vintage is a key
  column. That holds for a file kept under another `vintage_col` than the one
  given, and for a file of wrapkit 0.10.1 or earlier (which has no
  `<vintage_col>_kind` column) if `vintage_col` is right and the new rows have
  no column of that name. The message says how to start a file of the latest
  values only. **Files already updated this way have lost vintages.** Such an
  update left `vintage` empty in every row it fetched. So if a file was updated
  with `revisions="keep"` from its first run and has rows without a vintage,
  restore it from a copy made before, as the source may no longer publish the
  old values. (In a file that was started without `"keep"`, the first rows never
  had a vintage.)
- Rows with repeated labels, such as those of `pd.concat([a, b])` without
  `ignore_index=True`, no longer store false revisions. With
  `revisions="keep"`, one changed row brought along every row with the same
  label; `as_of` returned superseded values next to the current ones, and
  `revision_report` listed revisions that never happened. In replace mode the
  file was right, but `changes`, `new` and `revised` were not. Row labels no
  longer change a result in `wrapkit.incremental`. **Files of kept vintages may
  hold such rows.** To drop the rows that repeat their key's previous values,
  keep a copy of the file, read it with `read_existing`, pass the result to
  `import_vintages(stored, stored.iloc[:0], key_cols)` with the `value_cols`,
  `date_cols` and `vintage_col` of the updates, and write what it returns with
  `write_frame`.
- A column called `index`, or a frame whose row index has a name, no longer
  makes a later update fail with `KeyError`. The same holds for `_merge` and
  other names the module used for itself. `import_vintages` no longer drops
  rows when a key column is called `_v`.
- `import_vintages` keeps stored rows that share a key and a vintage, such as
  two updates of one day kept with a date as vintage. It dropped all but the
  last, although no imported row replaced them.
- `AsyncBaseClient` reads back answers the server compressed. The first call
  worked, but every later one from the cache, and every replay from a snapshot,
  raised `httpx.DecodingError`, because the stored body was decompressed a
  second time. The rebuilt answer no longer carries `Content-Encoding` and
  `Transfer-Encoding`, and its `Content-Length` is the size of the stored body
  (an empty body has none).
  Caches and snapshots already written become readable; nothing has to be
  fetched or recorded again.
- Two requests that differ only in their own `Accept` or `Accept-Language`
  header no longer share one cache entry and one snapshot entry. The cache
  returned the first format for both, and a replay the last one recorded,
  without an error. The two headers are now part of the key when they are given
  in the `headers` argument of `_send`; requests without them keep their
  entries, and headers set on the session do not count. A cached answer to a
  request with such a header is fetched once more. **Snapshots already recorded
  may lack a format:** they still replay, and an INFO line says when an answer
  comes from such a snapshot, but they hold only the last format recorded for
  each address. If a build asks for one address in two formats or languages,
  record the snapshot again, into an empty folder: the old answers stay in a
  folder that is recorded into again. Replay a snapshot with the version that
  recorded it or a later one. wrapkit 0.11.8 and earlier do not find the answers
  this version records for requests with these headers: they stop with
  `SnapshotMiss`, or return the old answer if the folder still holds one.
- On Windows, threads or programs that share a cache folder or a snapshot no
  longer lose answers to `PermissionError`. Windows refuses to replace a file
  that is open elsewhere, even for reading, and the request then failed although
  its answer had arrived. The replacement is now tried again for up to a second.
  If the cache still cannot store an answer, on any system and for any file
  error (a full disk, say), a warning says so and the answer is returned. A
  recording still raises, unless the stored file already holds the same bytes.
  `DiskCache.put` still raises when called directly.
- On Windows, replaying a snapshot while another program records into it no
  longer reports a stored answer as missing (`SnapshotMiss`) or an entry as
  unreadable.
- A snapshot committed to git keeps its answers byte for byte. Git for Windows
  usually converts line endings, and so does a `* text=auto` rule; the answers
  then no longer matched their hashes, and replay stopped with "the snapshot is
  damaged". Recording now writes a `.gitattributes` into the snapshot folder
  that switches the conversion off for the stored answers. A file already there
  is left alone, with a warning if it does not do so. Commit it with the
  snapshot. Digests do not change. **Snapshots
  already in git may be damaged:** run `python -m wrapkit.snapshot verify` on a
  fresh clone. The README ("Replaying a build offline") gives the commands that
  repair it, and says when an answer has to be recorded again.
- JSON files hold numbers and times in full. `write_frame` to `.json` rounded
  numbers to 10 decimals, so a share of `3.3e-11` was written as `0.0`, and cut
  times to milliseconds, without a warning. The provenance record's
  `data_sha256` then described data the file did not hold. A number now reads
  back with `json.loads` as the same float, and a time has six or nine digits
  after the seconds when it needs them. (An infinity is still written as
  `null`.) **JSON files with such values change
  once**, when they are next written; all other JSON files keep their bytes.
  Digits missing from a file already written cannot be recovered from it: fetch
  the data again. To read long numbers exactly with pandas, call
  `pandas.read_json(path, precise_float=True)`; without the option pandas
  changes their last digits.

### Added

- `StoredAnswer` has a `request` field: the description of the request stored
  with the answer.

## [0.11.8] - 2026-12-24

### Fixed

- `update_frame`, `upsert`, `select_new` and `last_date` read dates that
  nanosecond timestamps cannot hold: before September 1677 or after April
  2262. With pandas 2, updating or reading a CSV with such a date raised
  `OutOfBoundsDatetime`; with pandas 3, so did an update whose fresh dates were
  `datetime64[ns]`. The date columns of those rows are now `datetime64[us]`.
  Dates within the range are read as before.

## [0.11.7] - 2026-12-23

### Fixed

- Updating a file no longer deletes rows whose text codes differ only in
  trailing zeros. Some classifications use such codes for their levels (`12`,
  `12.0` and `12.00` in Statistics Norway's industry tables), but
  `update_frame`, `upsert` and `select_new` took them for one key and kept the
  last row only. So did `as_of`, `revision_report` and `import_vintages`. A key
  column that holds only text, in the fresh and in the stored rows, is now
  compared exactly as it is spelled. One that holds numbers still matches `110`
  with `110.0`. **Files already written may lack rows:** if a key column has
  such codes, delete the file and fetch it again.
- A key fetched as the number `110.0` in one run and as the text `"110"` in the
  next no longer matches: the stored row stays next to the new one. A column
  read as integers in one run and as decimals in the next matches as before.
  A wrapper should therefore pass number keys as numbers: turned into text
  first, they no longer match a file written with `110.0`.
- With `revisions="keep"`, a number key is written with one spelling (`110`)
  when the stored rows and the fresh ones spell it differently, so `as_of`
  finds one key when the CSV is read back as text.

### Added

- `key_strings(..., text_cols=[...])` keeps the named columns as they are
  spelled. Without it, the function writes `"12.0"` as `"12"`, as before.

## [0.11.6] - 2026-12-23

### Security

- The key header goes only to the origin of `base_url`. Before, a full URL on
  another host given to `_send` got the key too. The request is still sent,
  without the key, and an INFO line says so. A client without a `base_url`
  sends the key to every URL, as before. A wrapper that sends its key to
  several hosts under one `base_url` must override `_key_header_for`, which
  decides alone when overridden; `super()._key_header_for(path_or_url)` keeps
  the check.
- A redirect that repeats the request's body on another origin (307 and 308;
  with `httpx`, also the 301 of a PUT, PATCH or DELETE) is refused with a
  `requests.RequestException` or `httpx.RequestError` when the body holds a
  registered secret or a field named in `key_params`. Before, a key sent in a
  POST body followed the redirect.
- A next-page link such as `https://other.host\@api.example.org/` is refused
  by `odata.parse_page` and the CKAN DataStore parser: Python reads its host as
  `api.example.org`, but `requests` connects to `other.host`. So are links with
  control characters or with a user name or password the request did not have.
- Secrets are also masked where they are percent-encoded or JSON-escaped
  (`\/`, `\u002f`), in log lines, errors, provenance records and snapshots.
  Before, a key holding `/`, `+` or `=` could show in those forms.
- A `user:password@` in `base_url` is left out of provenance records, cached
  answers and snapshots, and the password is masked in log lines and errors.
- Releases are built with the hatchling version in `uv.lock`, not the newest
  one, and the docs with Python 3.13, whose Sphinx accepts the docutils release
  that fixes GHSA-c3cf-rq9c-2hg9 and GHSA-v94f-35v7-v735.
- `SECURITY.md` says how to report a vulnerability in private.

### Fixed

- `frames.snake(name, acronyms=True)` takes time proportional to the length of
  the name; 20,000 capital letters took 10 seconds. The names are the same.
- JSON nested past Python's recursion limit no longer raises `RecursionError`
  in `client.error_text` (and so in `_check`), `statsuite.error_text` and
  `sdmx.parse_json`.
- `io.write_frame` writes a CSV of a table with a text column and no rows
  again. Since 0.11.4 it raised `TypeError: Cannot perform reduction 'any' with
  string dtype` with pandas 3.
- A client can be built while a test replaces `requests.Session` or
  `httpx.AsyncClient` with a function that returns a stand-in. Since 0.11.3 it
  raised `TypeError: isinstance() arg 2 must be a type`.

## [0.11.5] - 2026-12-20

### Security

- `publish.yml` builds in one job and uploads in another. Only the upload
  job, which runs no code from the repository, can request the OIDC token
  PyPI exchanges for an upload token; the build backend no longer runs where
  that token can be minted. Neither job reads the setup-uv cache.
- The Docs workflow and the reusable `wrapper-docs.yml` install with
  `uv sync --locked --group docs`, so a docs build fails on a lock file that
  is out of date instead of resolving packages afresh. A wrapper whose
  `uv.lock` no longer matches its `pyproject.toml` must run `uv lock` before
  its docs build passes; `wrapper-ci.yml` already required this.
- The layout checker runs `git ls-files` with `core.fsmonitor` turned off: a
  repository's own `.git/config` (one unpacked from an archive, say) could
  name a command for git to run there.
- A snapshot in record mode refuses to write through a folder inside it
  (`entries/<namespace>`, `objects/<xx>`) that is a symlink or not a folder,
  with a `ValueError`; before, `put` followed the link and wrote outside the
  snapshot.
- `python -m wrapkit.snapshot list` prints control characters in a stored URL
  or time escaped (`\x1b`), so a URL cannot move the cursor or recolour the
  terminal.

### Fixed

- An SDMX key of dots only (`.`, `..`, an all-wildcard key for one to three
  dimensions) becomes `all`. Sent as is, it was a dot segment that requests
  and httpx drop from the path, so `.../data/FLOW/..` asked for
  `.../data/`.
- JSON nested past Python's recursion limit raises the caller's error
  rather than `RecursionError`: in `BaseClient._decode_json`, in
  `odata.parse_page` and in `ckan.unwrap`. `odata.strip_metadata` strips
  metadata down to 50 levels and keeps deeper values as sent.
- A cache key (and so a snapshot namespace or key) that is a Windows device
  name before its first dot, such as `CON`, `nul` or `COM1.json`, is refused
  with a `ValueError`: on Windows such a file is the device, not a file.

## [0.11.4] - 2026-12-20

### Security

- A `ThrottledRetry` without a policy (built by `from_args`, by
  `adapter_session(retry_args=...)`, by a client's `adapter_retry_args`, or
  installed by `gate_session`) no longer waits out any `Retry-After` urllib3
  accepts, up to 6 hours per retry (unbounded on older urllib3). One longer
  than its new `max_retry_after` (600 s by default) ends the retries, as a
  policy's `max_retry_after` already did: the answer is returned, or
  `requests` raises `RetryError` with `raise_on_status`. Pass
  `max_retry_after` in `retry_args` (or to `gate_session`) to allow longer
  waits. A `Retry-After` of up to 600 s is still waited out in full.
- An error answer that quotes the key is masked before its text is cut.
  `error_text` cut the message to 300 characters first, so a key straddling
  the cut no longer matched and its first part showed in the client's
  error; `_decode_json` did the same at 200 characters. `error_text` takes
  a new `redact` argument, applied before the cut, and `_check` and
  `_decode_json` mask first.
- `write_frame` logs a warning on the `wrapkit.io` logger when a CSV it
  writes holds text a spreadsheet would run as a formula: a cell or header
  starting with `=`, `+`, `-`, `@`, a tab or a carriage return, numbers such
  as `-1.5` and dash-only cells aside. This covers `update_frame` too. The
  text is still written as sent, so the bytes and `frame_digest` of a CSV are
  unchanged. A new `formula_guard=True` option writes those cells with a
  leading `'` instead, for files meant to be opened in a spreadsheet.
- A snapshot can be checked against a published value. A snapshot entry was
  only checked against the hash in its own entry file, so an answer edited
  together with that hash passed both replay and `verify`.
  `Snapshot.digest()` is one SHA-256 over every entry (names, status, URL,
  headers, retrieval time and the hash of the answer's bytes). `Snapshot`
  takes a new `digest` option, read from the new `WRAPKIT_SNAPSHOT_DIGEST`
  variable (`ENV_DIGEST`) by `Snapshot.from_env`, and refuses to replay a
  folder whose digest differs. `python -m wrapkit.snapshot verify` prints a
  second line, `Digest: <hex>`, after `OK: N entries`, and takes
  `--digest HEX` to fail on a different digest.

## [0.11.3] - 2026-12-20

### Security

- A key sent in a header no longer follows a redirect to another origin.
  `requests` and `httpx` drop only `Authorization` when a redirect leaves the
  host, so a key under `X-API-Key` or any other `key_header` went on to the
  new host. Each client now attaches a response hook to its session (a
  `requests` hook, or an `httpx` event hook) that removes the key header, and
  any header whose value holds a registered secret, when a redirect leaves the
  origin: another host or port, or `https` to `http`. An info line names the
  headers and hosts. A session passed in or assigned gets this hook too;
  nothing else about it changes.
- `odata.parse_page` and `ckan.parse_datastore` refuse a next-page link on
  another host than the one requested (with `error`), since a wrapper sends
  the next request with its key. A link on the same host that drops `https`
  for `http` is moved back to `https`.
- An answer stored in a snapshot no longer keeps the API key or another
  registered secret it quotes, in its body or headers: each one, as sent or
  percent-encoded, is replaced by `***`, with a warning. Snapshots are meant
  to be published, and error answers (stored before the status is checked)
  or APIs that echo their request could quote the key.

### Fixed

- `statsuite.error_text` searched an HTML error page for its title with a
  pattern that took quadratic time on unclosed `<title>` tags: a few hundred
  KB of them hung the call for minutes. The search is now bounded (a title of
  up to 500 characters) and linear.

## [0.11.2] - 2026-12-20

### Fixed

- `update_frame` on a CSV that holds only a header, in other columns than
  the fresh rows, raised `KeyError` (on the first key column) instead of
  `SchemaChangeError`. A header-only file counted as a first run, which
  skipped the column check. The check now runs on it too, so the call raises
  `SchemaChangeError` and leaves the file as it is; with
  `allow_schema_change=True` the fresh rows are written, with the header's
  other columns kept empty.

## [0.11.1] - 2026-12-19

### Fixed

- The `wrapkit_sleeps` fake clock now starts on the next whole second of the
  real monotonic and wall-clock times. From a fractional start, rounding could
  leave a throttle a leftover wait of a few femtoseconds after a retry's
  backoff (`[1.0, 1.0, 8e-16]` instead of `[1.0, 1.0]`), so tests that compare
  recorded waits exactly failed at random, depending on the machine's clock.

## [0.11.0] - 2026-12-19

### Added

- `wrapkit.incremental.update_frame(path, fresh, key_cols, ...)` performs the
  whole update of a CSV that each wrapper's `update_csv` has written for
  itself:
  - It reads the stored rows; a missing, empty or header-only file is a first
    run.
  - It refuses fresh rows whose columns differ from the stored ones with
    `SchemaChangeError` (a `ValueError`), unless `allow_schema_change=True`.
  - It finds the new and revised rows (compared as text), merges them with
    `upsert`, and writes the file with `write_frame` (reproducible bytes,
    optional provenance `record`). A file nothing changed is not rewritten.
  - `dry_run=True` counts the changes and writes nothing.
  - It returns an `UpdateResult` with the changed rows, the `new`, `revised`
    and `rows` counts, and `summary()`, the one-line status a wrapper's
    `update-csv` command prints (`Added 3 new and 1 revised rows -> path (412
    rows)`).
  - Each run, including one that changed nothing, can be appended to
    `<file>.updates.jsonl` (time, vintage, counts, file SHA-256); `log=None`,
    the default, logs with `revisions="keep"` only. `read_update_log` reads it.
- `wrapkit.incremental.lookback_start(last, spec)`: the date an update
  re-fetches from, with the window in days (`730`, `"730d"`) or in weeks,
  months, quarters or years (`"8w"`, `"18m"`, `"8q"`, `"2y"`).
  `last_date(path, date_col="date", by=())` gives the last stored date of the
  series that lags most.
- `wrapkit.incremental.import_vintages(existing, vintages, key_cols)` merges
  vintages a provider publishes (ALFRED's `realtime_start`, an SDMX query's
  history) into rows kept by `upsert(..., revisions="keep")`, in vintage order,
  so they may be older than vintages already stored. A row repeating its
  key's previous values is dropped, and a re-imported vintage replaces the
  stored one.
- `upsert(..., revisions="keep", value_cols=...)`: only these columns make a
  revision, so a status flag or label that changes alone adds no row.
- `as_of(..., tz="UTC")`: the time zone of date cut-offs and date vintages.
- `Vintage`, the type of a vintage or cut-off: a time, or a date.

### Changed

- `wrapkit.layout.STANDARD_BADGES` adds a `Downloads` badge (pepy.tech
  monthly downloads, linking to `https://pepy.tech/projects/<dist>`) and a
  `GitHub release` badge (linking to `<repository>/releases`), after `PyPI`
  and before `CI`. A wrapper README without them now gets two G2 warnings
  until they are added. `Badge` has a new `pypi` field: the `PyPI` and
  `Downloads` badges are left out of the expected set where `pypi = false`.
  Rule G1 also flags a pepy.tech badge for another project.
- In `revisions="keep"` mode, rows carry a `<vintage_col>_kind` column (by
  default `vintage_kind`): `backfilled` for the rows of the first fetch,
  `fetched` for rows added later, `published` for rows from
  `import_vintages`. Stored rows from 0.10.1 have none; it stays missing for
  them.
- A vintage given as a date (`datetime.date` or `"YYYY-MM-DD"`) is now stored
  as that date instead of as midnight UTC (`2024-04-30`, not
  `2024-04-30T00:00:00Z`). A date vintage counts from the start of its day in
  `as_of`'s `tz`, and a date cut-off in `as_of` now covers the whole day, so
  a value fetched during that day is known.

## [0.10.2] - 2026-12-19

### Fixed

- `write_frame` to a folder that does not exist raises `OSError` with
  pandas' message again (`Cannot save file into a non-existent directory:
  '<folder>'`). Since 0.10 it raised a `FileNotFoundError` naming the
  temporary folder it writes through, which changed the error wrappers show
  their users and broke tests that expect pandas' message.

## [0.10.1] - 2026-12-19

### Added

- `wrapkit.incremental` keeps revisions for vintage (real-time) datasets:
  - `upsert(..., revisions="keep", vintage=None, vintage_col="vintage")`
    never replaces a stored row. It adds a fresh row only when its key is
    new or its values differ from the key's latest stored row (compared as
    text, so a CSV round trip is no revision), stamped with the vintage
    (`YYYY-MM-DDTHH:MM:SSZ`, now by default). Stored rows without a vintage
    count as the oldest. A vintage earlier than one already stored raises
    `ValueError`. The default, `revisions="replace"`, behaves as before.
  - `as_of(frame, key_cols, when=None)`: each key's latest row as known at
    `when`.
  - `revision_report(frame, key_cols, value_col="value")`: one row per
    revision with the key, the vintage, `previous`, `revised` and `change`.
  - `VINTAGE`, the default vintage column name.

## [0.10.0] - 2026-12-19

Reproducible data builds: every answer a client receives is recorded with its
time and hashes, a dataset can be written with a provenance record beside it,
and a snapshot archives the raw answers so a replication package can rerun
without the network or an API key. With no snapshot variables set and no new
options passed, a 0.9 client sends the same requests as before.

### Added

- `wrapkit.provenance`: `Retrieval` (one answer: method, URL and parameters
  without the key parameters and with secrets masked, request-body hash,
  status, retrieval time in UTC, SHA-256 and size of the body,
  `Last-Modified`, `ETag`, source `"network"`, `"cache"` or `"snapshot"`, and
  the client's distribution and version), `retrieval`, `utc_now`, `Recorder`
  (a thread-safe log with `mark` / `since`), `session_recorder` (the log
  every client in the process writes to), `attach` / `retrievals_of`
  (records kept in `frame.attrs`), `write_record` / `read_record` / `Record`
  / `record_path` (the `<data file>.provenance.json` written next to a
  dataset: file and content hashes, rows, column types, retrievals and the
  Python and package versions) and `environment`.
- `wrapkit.snapshot`: `Snapshot`, an archive of raw answers in a folder
  (content-addressed `objects/` and one JSON entry per request under
  `entries/<distribution>/`), in `"record"` or `"replay"` mode, chosen by
  `WRAPKIT_SNAPSHOT` and `WRAPKIT_SNAPSHOT_DIR` (`Snapshot.from_env`);
  `StoredAnswer`; `SnapshotMiss` for a request a replayed snapshot does not
  hold; `python -m wrapkit.snapshot list DIR` and `verify DIR`.
- `BaseClient` and `AsyncBaseClient`:
  - Every answer that passes `_check` is recorded in the client's
    `recorder` (new read-only property; the `recorder` option shares one
    between clients, `None` keeps none) and in `session_recorder()`. A
    cached answer keeps the time it was fetched (from the cache entry, or
    its file time for an entry written by an earlier wrapkit). A streamed
    answer is recorded only while a snapshot records it, because only then
    is its body read.
  - `snapshot` option and read-only property. When the option is absent the
    environment variables decide. While recording, the cache is not read
    and each answer is archived before `_check`, so a replay raises the
    same errors. While replaying, nothing is sent, no throttle is waited
    on, and `_require_key` returns `REPLAY_KEY` when there is no key
    (`key_required` included), so a replicator needs none.
  - Cache entries also store `retrieved_at`.
- `wrapkit.io.frame_digest`: a SHA-256 of a frame's content that ignores file
  format, row order, column order and the dtype changes a CSV round trip
  causes.
- `wrapkit.io.write_frame(..., record=...)`: also write the provenance record
  next to the file; `True` uses the records attached to the frame, or pass
  the retrievals.

### Changed

- `write_frame` output is the same bytes for the same data on every run and
  operating system: CSV is UTF-8 with `\n` line endings (on Windows it used
  `\r\n` before), a `.gz` file has a zero time in its gzip header, and Excel
  files carry fixed document times and zip member dates, in a fixed order.
  JSON and Parquet output were already stable and are unchanged; Parquet
  bytes still depend on the pyarrow and pandas versions, and Excel bytes on
  the openpyxl version. Every write goes through a temporary folder next to
  the destination, so an interrupted write leaves the previous file in
  place.
- `frame_digest` raises `ValueError` for a frame with duplicate column names,
  and so does `write_frame` with `record`, before anything is written.

## [0.9.1] - 2026-12-18

### Changed

- Every import line carries a comment saying what the module uses it for, and
  every docstring's summary line starts with "This module", "This class",
  "This method" or "This function". Only comments and docstrings change.

## [0.9.0] - 2026-12-18

Wrappers that still kept their own retry loops, throttle tables or urllib3
setup can now declare them: a urllib3 adapter mode for `BaseClient`, rate limits
per endpoint, a separate budget for retries a client asks for after reading an
answer, and small hooks for the answer line, the key's name in `repr` and
transport retries. Shared CI and docs workflows and a layout checker
(`python -m wrapkit.layout`) keep the wrappers' repositories alike. With default
settings a 0.8 subclass behaves as before, except where "Changed" says so.

### Added

- Two reusable GitHub Actions workflows in the repository (not the
  package) for the wrappers to call, pinned to a commit
  (`uses: hmorao95/wrapkit/.github/workflows/wrapper-ci.yml@<sha> # v0.9.0`),
  so their steps and the Actions they pin are kept, and updated, in one
  place. A private repository may call them. See "Shared workflows" in the
  README.
  - `wrapper-ci.yml`: the wrappers' quality gate (`uv sync --locked`, ruff
    check, ruff format, codespell, deptry, interrogate, mypy, ty, pytest),
    each check its own step, with `contents: read` and no secrets. Inputs:
    `python-versions` (a JSON list, default `'["3.12"]'`; one job per
    version with `UV_PYTHON` set to it), `codespell-paths` (default
    `"src tests docs README.md CHANGELOG.md"`; paths that don't exist are
    left out), `ty` and `interrogate` (default `true`), `layout-check`
    (default `false`; runs `python -m wrapkit.layout check`) and `extras`
    (default `false`; adds `--all-extras`).
  - `wrapper-docs.yml`: builds the Sphinx site with `-W --keep-going`;
    with `deploy` (default `false`) a push to the default branch of a
    public repository also publishes it to GitHub Pages, from a separate
    job that alone has the `pages` and `id-token` permissions.
    `python-version` (default `"3.12"`) picks the interpreter. It never
    switches Pages on.
- A `retries="adapter"` mode on `BaseClient`, for wrappers whose session
  retries inside urllib3 and which used to mount that retry by hand. As with
  `"session"`, `_send` sends each request once; in addition the constructor
  mounts a throttled urllib3 retry on `https://` and `http://` of a session
  it creates. A session passed in, or assigned later, is left as it is unless
  `caller_session = "gate"`. `AsyncBaseClient` raises `ValueError` for
  `"adapter"`. Settings, all inert in the other modes:
  - `adapter_retry_args`: urllib3 `Retry` keyword arguments; the retry then
    follows urllib3's own rules (no wait before the first retry, then
    `backoff_factor * 2 ** (n - 1)`; `Retry-After` in whole seconds or as an
    HTTP date on any retried answer; `RetryError` when retries run out). The
    `max_retries` option replaces their `total`. `None` (the default) builds
    the retry from the retry policy instead, with `retry_methods` (default
    urllib3's idempotent methods) and `adapter_raise_on_status` (default
    `False`).
  - `retry_class` (default `ThrottledRetry`), `refused_statuses` (statuses
    never retried, even with a `Retry-After`), `throttle_redirects` (wait on
    the throttle before following a redirect).
  - `caller_session`: `"leave"` (default) or `"gate"`, which runs
    `gate_session` on a session passed in or assigned.
  - Hook `_adapter_throttle()`: the throttle urllib3's retries wait on;
    `self._throttle` by default. It does not call `_throttle_for`, which
    wrappers override to return an attribute they set after
    `super().__init__`.
- `session_headers` client setting (`BaseClient` and `AsyncBaseClient`):
  headers set on a session the client creates, such as
  `Accept: application/json`, in any retry mode.
- `wrapkit.http.ThrottledRetry`:
  - `refused` keyword and attribute: statuses never retried, checked before
    anything else in `is_retry` and carried by `new()`.
  - `from_args(throttle, /, *, refused=frozenset(), **retry_kwargs)`: urllib3's
    own rules from `Retry` arguments, plus the throttle.
  - `from_policy` gains `raise_on_status` (default `False`) and `refused`.
  - Its docstring now says what a retry built without a policy does: it
    follows urllib3's rules, waits on the throttle, and raises a failed
    certificate check at once (it is not quite a plain `Retry`).
- `wrapkit.http.RedirectGate(throttle)`: a `requests` response hook that waits
  on the throttle before a redirect is followed.
- `wrapkit.http.gate_session(session, throttle, *, refused, retry_class,
  throttle_redirects=True)`: make the urllib3 retries of a session someone
  else built wait on a throttle, keeping their settings and counts, and
  replace any earlier `RedirectGate` with a new one.
- `wrapkit.http.adapter_session` gains `retry_args`, `headers`, `refused`,
  `raise_on_status` and `throttle_redirects`, so a wrapper's public
  `build_session()` is one call.
- `wrapkit.testing`:
  - `wrapkit_sleeps` also records the waits of urllib3's `Retry` (and so of
    `ThrottledRetry`) on its fake clock, and urllib3 reads an HTTP-date
    `Retry-After` against that clock, so an adapter-mode test asserts exact
    waits. What it records for the other paths is unchanged.
  - `wrapkit_http_server` fixture: a `ScriptedServer` on `127.0.0.1` (a free
    port) that answers any method from a script queued with
    `reply(status, body=b"", headers=None)`, repeating the last answer, and
    records each request as a `ReceivedRequest` (method, path, query,
    headers, body) in `requests`. It is shut down after the test.
- Rate limits declared per endpoint, for APIs that publish different limits
  for different hosts, paths or named calls:
  - `wrapkit.http.EndpointLimit(limit, key=None, within=False, match=True)`,
    a frozen dataclass: one endpoint's `RateLimit`, the throttle key its
    budget is shared under (derived from its name when `None`), whether its
    requests also count against the client's default throttle (`within`),
    and whether it is chosen by URL (`match=False`: by name only).
  - `rate_limits` client setting (empty by default): a mapping from an
    absolute URL prefix (`"https://files.example.org/"`), a path below the
    base URL (`"datasets/abc"`) or, with `match=False`, any name, to a
    `RateLimit` or an `EndpointLimit`. The default `_throttle_for` picks the
    longest entry that is a prefix of the request's URL ending at a boundary
    (end, `/`, `?` or `#`), case-insensitively, without the query; requests
    matching no entry wait on the default throttle as before. A path entry's
    key is `<throttle key>/<path>`, a host entry's the host, a longer URL's
    the host and path; two entries of one key must state one limit
    (`ValueError` at construction). Each entry's throttle is built on first
    use and kept for the client's life; the caller's `requests_per_second`
    still has to respect the default limit, and applies to an entry only
    when it is no faster than the entry's limit. With `retries="session"` the
    urllib3 retries wait on the adapter's one throttle, so entries pace
    first attempts only.
  - `_rate_limits()` client hook (returns `rate_limits`), called once at
    construction after the key is resolved, for tables that depend on the
    key or on the instance.
  - `_send(throttle="name")` waits on the named entry's throttle (how
    `match=False` entries are used); an unknown name raises `KeyError`
    listing the entries. A `Throttle` instance still wins over everything.
  - `_endpoint_throttle(name)` client helper: an entry's throttle, for a
    subclass that overrides `_throttle_for` (to normalise paths, say) and
    still wants the declared entries.
- `Throttle` and `AsyncThrottle` take `within=`, an outer throttle every
  request also waits on, after its own: the outer slot is taken closest to
  the send, a used-up inner quota takes no outer slot or daily count, and a
  used-up outer quota is raised before the inner one counts a request.
- `wrapkit.http.AnswerRetry(wait, restart=False)`, a frozen dataclass that
  `retry_answer` (and the client hook `_retry_answer`) may return instead of
  a number of seconds. `AnswerRetry(s)` means what `s` does; with
  `restart=True` the request carries on after the wait as if it were sent
  anew: the attempt number given to the callbacks, the backoff and the
  "attempt n/N" count are back at 1, and the whole of `max_retries` is left
  for status and transport retries. The retries `retry_answer` asks for are
  still counted over the whole request, so a request cannot start over
  without end.
- `RetryPolicy.answer_retries` (default `None`): a budget of its own for
  the retries `retry_answer` asks for. They then no longer use up
  `max_retries` (nor move its backoff or numbering on), and once the budget
  is used `retry_answer` is no longer asked: the answer goes through the
  status rules, then `_check`. `None` keeps the shared budget.
- `RetryEvent.kind` (`"status"`, `"transport"` or `"answer"`, defaulted,
  left out of `==`) and the type alias `wrapkit.http.RetryKind`. A retry
  counted in `answer_retries` is numbered in that budget
  (`attempt`/`attempts`).
- `announce_retry_kinds` client setting (default empty): retry kinds, such as
  `frozenset({"answer"})`, before whose retries the request line is logged
  again, after the throttle wait; it is still logged once before the first
  attempt. `announce_each_attempt` is unchanged and wins when set.
- `RetryPolicy.transport_exclude` (default `()`): transport errors never
  retried, checked before `transport_errors`, for a subclass of a type that
  is retried (`requests.exceptions.SSLError` under
  `requests.ConnectionError`, say).
- Keyword arguments of `request_with_retries`, `get_with_retries`,
  `arequest_with_retries` and `aget_with_retries`, `None` by default:
  - `describe_answer(resp, label, seconds)`: the text of the DEBUG line
    logged for each answer instead of `HTTP <status> for <label> in
    <seconds>s` (same logger, same level); `None` from it logs no line.
  - `retry_error(exc, attempt)`: asked once the policy's types would retry a
    transport error and a retry is left; `False` raises the error at once.
- `GiveUpEvent.last` (default `False`) and a `give_up_on_last` argument of the
  four retry functions (default `False`): with it, `on_give_up` is also called
  for a `Retry-After` above `max_retry_after` on the last attempt, with
  `last=True`, so a client that words that error need not recompute
  `gives_up()` in `_check`. No warning is logged for it. The clients' setting
  of the same name passes it; off by default, so a 0.8 `_on_give_up` override
  or callback is called exactly as before.
- `BaseClient` / `AsyncBaseClient` hooks:
  - `_describe_answer(resp, label, seconds)`, passed to the retry functions
    by `_send`; the default returns the same text as before.
  - `_retry_error(exc, attempt)`, passed by `_send`; `True` by default.
- `BaseClient` / `AsyncBaseClient` settings, all off by default:
  - `chain_transport_cause`: `_send` raises a transport error (or what
    `_transport_error` returns) from a chain of `wrapkit.client.TransportCause`
    objects, masked copies of the original's causes (urllib3's
    `MaxRetryError`, then its `NewConnectionError`, say, at most five deep),
    instead of `from None`. Each holds only the class name and the message
    with the secrets masked, no reference to the original error, its
    traceback, request or answer.
  - `key_repr_name` (default `"api_key"`): the name of the key's
    `set`/`unset` field in `repr`, for a wrapper whose public parameter is
    named otherwise (`token`, say).
  - `session_user_agent`: put the client's User-Agent in the headers of a
    session the client creates (the `httpx` client's default headers for
    `AsyncBaseClient`), so code that uses `session` directly sends it too.
    A caller's session is never changed.
  - `live_retry_policy`: `_send` builds the retry rules with `_retry_policy`
    for each request (the `max_retries` and `retries` options applied), so
    a wrapper whose `max_retries` or `backoff` attributes can be changed
    after construction need not pass `retry_policy=self._retry_policy()` to
    every `_send`. A `retry_policy` given to `_send` still wins; `_policy`
    keeps the rules built at construction.
- `wrapkit.layout`, a checker for the layout the wrappers share, run as
  `python -m wrapkit.layout check [PATH]`. It reads the files `git ls-files`
  lists (`--no-git` walks the tree instead), uses the standard library only
  and never imports the checked package. Its rules (`RULES`, listed with
  `--list-rules` and on the docs' layout page) cover the files every
  repository has, the package modules, the README layout section and its file
  tree, the wrapkit range in `pyproject.toml`, `uv.lock` and the docs, the
  versions in `pyproject.toml`, `__version__`, `CITATION.cff` and the
  CHANGELOG, CHANGELOG headings and compare links, README badges against
  `STANDARD_BADGES`, the client's `:exclude-members:` line, pyproject
  settings, CI, workflows and pre-commit hooks. Options: `--select` /
  `--ignore` (rule IDs or group letters), `--strict`, `--release [VERSION]`,
  `--format text|json|github`, `--explain RULE`. Exit codes: 0 without
  errors, 1 with errors (or warnings under `--strict`), 2 for a usage or
  configuration problem. A repository sets `ignore`, `kind = "tool"`,
  `wrapkit = false`, `pypi = false`, `coverage-floor` and per-path
  exceptions (each with a `reason`; one that matches nothing is reported) in
  `[tool.wrapkit.layout]`. `check()` runs it from Python.
- `wrapkit.client.SETTINGS_ATTRIBUTES`: the names of the settings attributes
  of `BaseClient` and `AsyncBaseClient`, in the order of the
  `:exclude-members:` line the module docstring recommends. The docstring's
  line is now built from it.

### Changed

- `BaseClient`'s `ValueError` for an unknown `retries` value now lists
  `'adapter'` among the accepted values, since it is one; the type is the
  same and `AsyncBaseClient`'s message is unchanged.
- `RetryPolicy` accepts a `growth` between 0 and 1, for a backoff that
  shrinks (`0.5` halves each wait); it still rejects a `growth` of 0 or
  less, NaN and a negative `backoff`. Some clients' backoff bases are below
  1, and 0.8 refused them.

### Security

- `_send` raises a transport error after leaving its `except` block, so the
  original error, whose message can quote the URL and the key, is no longer
  kept as the raised error's `__context__` (it was hidden from tracebacks by
  `from None`, but reachable). With `chain_transport_cause` the context is
  empty too and the cause is the masked chain.
- A transport error raised by `BaseClient` no longer carries the original
  request (whose URL, headers or body may hold the key) or the response: its
  `request` now holds only the method and the masked URL, and its `response` is
  `None`. `AsyncBaseClient` already kept neither.

### Fixed

- A cache entry that is not an answer as `BaseClient` / `AsyncBaseClient`
  store one (a JSON object a wrapper wrote in its own format under the same
  folder and key, or one with fields of the wrong type) is a miss, logged at
  DEBUG, and the next answer stored replaces it. It used to fail with
  `KeyError('status')` while the answer was rebuilt.
- `_send` (and `_url`) keep a full URL whose scheme is not in lower case
  (`HTTPS://...`) as it is, rather than joining it to the base URL.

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

[Unreleased]: https://github.com/hmorao95/wrapkit/compare/v0.11.11...HEAD
[0.11.11]: https://github.com/hmorao95/wrapkit/compare/v0.11.10...v0.11.11
[0.11.10]: https://github.com/hmorao95/wrapkit/compare/v0.11.9...v0.11.10
[0.11.9]: https://github.com/hmorao95/wrapkit/compare/v0.11.8...v0.11.9
[0.11.8]: https://github.com/hmorao95/wrapkit/compare/v0.11.7...v0.11.8
[0.11.7]: https://github.com/hmorao95/wrapkit/compare/v0.11.6...v0.11.7
[0.11.6]: https://github.com/hmorao95/wrapkit/compare/v0.11.5...v0.11.6
[0.11.5]: https://github.com/hmorao95/wrapkit/compare/v0.11.4...v0.11.5
[0.11.4]: https://github.com/hmorao95/wrapkit/compare/v0.11.3...v0.11.4
[0.11.3]: https://github.com/hmorao95/wrapkit/compare/v0.11.2...v0.11.3
[0.11.2]: https://github.com/hmorao95/wrapkit/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/hmorao95/wrapkit/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/hmorao95/wrapkit/compare/v0.10.2...v0.11.0
[0.10.2]: https://github.com/hmorao95/wrapkit/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/hmorao95/wrapkit/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/hmorao95/wrapkit/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/hmorao95/wrapkit/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/hmorao95/wrapkit/compare/v0.8.0...v0.9.0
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
