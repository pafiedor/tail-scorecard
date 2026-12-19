# Deviations

## 2026-12-19: pyarrow added to the dependencies

The fixed dependency list has no parquet engine, and the cache is written as parquet
(`<cache_dir>/<key>.parquet`). `pyarrow` is added to the dependencies in `pyproject.toml` so that pandas can
write and read those files. Nothing else about the cache changes.

## 2026-12-19: FRED endpoints checked against the documentation

The endpoints and parameters in `tail_scorecard.sources` were checked on 2026-12-19 against the FRED API
documentation (`fred/series`, `fred/series/observations`, the real-time period page and the error page) and
match the plan: no difference in endpoint, in `realtime_start=1776-07-04`, `realtime_end=9999-12-31`,
`file_type=json`, or in paging by `limit` (at most 100000, the value used) and `offset`.

Two points the documentation adds, neither a change of method:

- The observations page gives limits on the number of vintage dates in one request (2000 for JSON), stated
  for the `vintage_dates` parameter. It does not say whether a request over the full real-time range of a
  series with more vintage dates than that is refused. The code does not split the real-time range. If FRED
  refuses such a request, `fetch_all` reports FRED's message for that series and leaves its cache file as it
  was; splitting the range would then be a further change, to be recorded here.
- Errors come back as JSON with `error_code` and `error_message`; the documented statuses are 400, 404, 423,
  429 and 500, with 429 served above 120 requests a minute. The code retries 429, any 5xx status and a failed
  connection, up to 5 attempts with waits of 2, 4, 8 and 16 seconds; any other status fails at once.

## 2026-12-19: construction earnings series is AHECONS

The registry's candidate FRED code for `ahe_construction`, `CEU2000000008`, does not exist: the live series
check (`tail-scorecard check-series`, run on 2026-12-19) got HTTP 400 from FRED with "The series does not
exist". A FRED API series search for the described series returned exactly one monthly, not seasonally
adjusted series with the matching title: `AHECONS`, "Average Hourly Earnings of Production and Nonsupervisory
Employees, Construction", with observations from 1947-01-01. The registry code of `ahe_construction` is
changed from `CEU2000000008` to `AHECONS`; nothing else in its row changes. The same search found the
seasonally adjusted sibling, `CES2000000008`, which was not chosen because the design asks for not seasonally
adjusted series. The other seven FRED codes passed the check.
