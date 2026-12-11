# DVT monitor

Runs a suite of DVT checks as one monitored run, for scheduled freshness,
completeness and integrity checks from outside the pipeline's orchestrator
(e.g. a Kubernetes CronJob).

DVT itself exits 0 when a validation completes with `validation_status`
`fail`. The monitor adds what a scheduled check needs:

- one `{cutoff}` timestamp (now minus `cutoff`) shared by every check, so
  source and target filter on the same literal;
- a verdict from every result row (`--format csv` is forced), with ChunkHash
  reported as one line per table;
- ChunkHash diff files (`{diff_dir}`) exported to `diff.url` through fsspec;
- one Apprise notification per run listing failures and errors;
- exit code 1 when anything failed or errored, so the Job fails too.

## Usage

```bash
python monitor/dvt_monitor.py monitor/examples/sales.yaml --dry-run  # print commands
python monitor/dvt_monitor.py monitor/examples/sales.yaml
```

The repo's root `Dockerfile` builds the image: DVT from source plus the
monitor as the entrypoint (`docker run IMAGE /suites/sales.yaml`). For plain
DVT commands use `docker run --entrypoint data-validation IMAGE ...`. See
[examples/sales.yaml](examples/sales.yaml) for every setting and
[examples/cronjob.yaml](examples/cronjob.yaml) for a CronJob.

## Settings

Settings load from the suite YAML; environment variables override them.
Variables are `DVT_MONITOR_<KEY>`, nested keys joined with `__`, complex
values as JSON. Keep secrets out of the YAML and set them in env:

| Setting | Env variable |
|---|---|
| Apprise URLs | `DVT_MONITOR_NOTIFY__URLS='["slack://...", "mailto://..."]'` |
| A connection password | `DVT_MONITOR_CONNECTIONS__SRC__PASSWORD=...` |
| fsspec credentials | `DVT_MONITOR_DIFF__STORAGE_OPTIONS='{"token": "..."}'` |

Env values merge into the YAML, so a connection can keep its host in the
YAML and its password in env. Unknown keys and bad values fail at startup.

**Connections**: `connections` is required and is the only place DVT
connections come from. Each entry uses DVT's own connection-file format, the
fields `data-validation connections add` stores. The monitor writes them to
a private temp directory (files mode 0600) and always points DVT's
`PSO_DV_CONN_HOME` there, ignoring any outside value. Every `-sc`/`-tc` used
by a check must be defined, or the suite fails at startup.

**Diff files**: `diff.url` is any fsspec URL; files go to
`<url>/<suite>/<run>/`. The image ships fsspec's built-in backends only
(`file://` and the like); add `gcsfs` or `s3fs` to `requirements.txt` for
`gs://` or `s3://`. Without `diff.url`, the files stay in the container's
temp directory and the notification shows that path.

Placeholders in `run`: `{cutoff}` and `{diff_dir}`. Other braces, such as
ChunkHash's `{table}`, pass through to DVT unchanged.

## Caveats

- If the CronJob itself stops running, nothing notifies. Write results with
  DVT's `-rh` and alert on "no recent rows" in the results table as a
  heartbeat.
- Windowed ChunkHash on tables with updates: a source row updated after the
  cutoff leaves the source window while the target's stale copy stays in it,
  so it shows as a difference until the next sync. Filter on `created_at`, or
  run integrity suites at a known sync point.
