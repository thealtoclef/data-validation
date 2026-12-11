"""Run a suite of DVT checks, notify on failures, exit non-zero if any failed.

DVT exits 0 when a validation completes with validation_status "fail"; only
errors exit non-zero. This wrapper turns a suite of DVT CLI commands into one
monitored run: a shared {cutoff} timestamp, a pass/fail verdict per result
row, ChunkHash diff files exported through fsspec, and a single Apprise
notification.

Settings come from the suite YAML, overridden by DVT_MONITOR_* environment
variables (nested keys joined with "__"), so secrets can stay in env.

Usage: python monitor/dvt_monitor.py SUITE.yaml [--dry-run]
"""

import argparse
import csv
import datetime
import io
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

STATUS_COLUMN = "validation_status"
FAIL = "fail"
MAX_LINES = 30
CONN_HOME_VAR = "PSO_DV_CONN_HOME"  # DVT's connection directory env var
_CONN_FLAGS = ("-sc", "--source-conn", "-tc", "--target-conn")
_DURATION = re.compile(r"^(\d+)([smhd])$")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


def parse_duration(value):
    """'2h' -> timedelta(hours=2). Units: s, m, h, d."""
    match = _DURATION.match(str(value).strip())
    if not match:
        raise ValueError(f"invalid duration {value!r}, expected e.g. 30m, 2h, 1d")
    return datetime.timedelta(**{_UNITS[match.group(2)]: int(match.group(1))})


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Check(_Model):
    name: str
    run: str


class Notify(_Model):
    when: Literal["fail", "always"] = "fail"  # not "on": YAML reads it as true
    urls: List[SecretStr] = []  # Apprise URLs; set via env, they hold tokens


class Diff(_Model):
    # Any fsspec URL (file:///mnt/diffs, gs://..., s3://...); the matching
    # fsspec backend must be installed. Unset: files stay in a local temp dir.
    url: Optional[str] = None
    storage_options: Dict[str, Any] = Field(default_factory=dict, repr=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DVT_MONITOR_", env_nested_delimiter="__", extra="forbid"
    )

    name: str
    cutoff: Optional[datetime.timedelta] = None
    timeout_seconds: Optional[int] = None
    notify: Notify = Notify()
    diff: Diff = Diff()
    # DVT connections by name, in DVT's connection-file format (the fields
    # `data-validation connections add` stores). The only connection source:
    # DVT always reads these, never an outside PSO_DV_CONN_HOME.
    connections: Dict[str, Dict[str, Any]] = Field(min_length=1, repr=False)
    checks: List[Check] = Field(min_length=1)

    @field_validator("cutoff", mode="before")
    @classmethod
    def _cutoff(cls, value):
        return parse_duration(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _connections_defined(self):
        for check in self.checks:
            missing = sorted(set(connection_names(check.run)) - set(self.connections))
            if missing:
                raise ValueError(
                    f"check {check.name!r} uses undefined connection(s): "
                    f"{', '.join(missing)}"
                )
        return self

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings, **_unused_sources
    ):
        # Precedence: explicit kwargs > env > suite YAML.
        return init_settings, env_settings, YamlConfigSettingsSource(settings_cls)


def connection_names(command):
    """Connection names a DVT command uses via -sc/-tc (or --source/target-conn)."""
    argv = shlex.split(command)
    names = []
    for i, arg in enumerate(argv):
        flag, _, value = arg.partition("=")
        if flag in _CONN_FLAGS:
            if value:
                names.append(value)
            elif i + 1 < len(argv):
                names.append(argv[i + 1])
    return names


def load_settings(path):
    """Settings from the suite YAML at path, with DVT_MONITOR_* env overrides."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"suite file not found: {path}")

    class SuiteSettings(Settings):
        model_config = SettingsConfigDict(yaml_file=path)

    return SuiteSettings()


def render(command, placeholders):
    """Substitute {cutoff} and {diff_dir}; other braces (e.g. {table}) pass through."""
    for key, value in placeholders.items():
        command = command.replace("{" + key + "}", value)
    return command


def build_argv(command):
    """DVT argv with CSV output forced, so results are machine readable."""
    argv = shlex.split(command)
    if argv and argv[0] == "data-validation":
        argv = argv[1:]
    argv = [a for i, a in enumerate(argv) if not _is_format_arg(argv, i)]
    return ["data-validation", *argv, "--format", "csv"]


def _is_format_arg(argv, i):
    if argv[i] in ("--format", "-fmt") or argv[i].startswith("--format="):
        return True
    return i > 0 and argv[i - 1] in ("--format", "-fmt")


def parse_results(stdout):
    """Parse DVT CSV output; multi-table runs print one header per table."""
    rows, header = [], None
    for record in csv.reader(io.StringIO(stdout)):
        if not record:
            continue
        if STATUS_COLUMN in record:
            header = record
            continue
        if header and len(record) == len(header):
            rows.append(dict(zip(header, record)))
    return rows


def _table(row):
    return row.get("target_table_name") or row.get("source_table_name") or "?"


def failed_rows(rows):
    """Failing rows, with ChunkHash per-chunk rows folded into the table summary.

    ChunkHash prints one row per differing chunk (chunk_start set) plus one
    summary row per table; report the summary, or the chunks if it is missing.
    """
    failed = [r for r in rows if r[STATUS_COLUMN] == FAIL]
    summarised = {_table(r) for r in failed if not r.get("chunk_start")}
    return [
        r for r in failed if not r.get("chunk_start") or _table(r) not in summarised
    ]


def describe(row):
    table = _table(row)
    name = row.get("validation_name") or "?"
    if row.get("validation_type") == "ChunkHash" and not row.get("chunk_start"):
        return (
            f"{table} ChunkHash {row.get('difference')} differing row(s) "
            f"(rows: source={row.get('source_agg_value')} "
            f"target={row.get('target_agg_value')})"
        )
    parts = [f"{table} {name}"]
    if row.get("difference"):
        parts.append(f"difference={row['difference']}")
    if row.get("source_agg_value") or row.get("target_agg_value"):
        parts.append(
            f"source={row.get('source_agg_value')} target={row.get('target_agg_value')}"
        )
    return " ".join(parts)


def write_connections(connections, conn_home):
    """Write each connection as DVT's <name>.connection.json, readable by owner only."""
    for name, config in connections.items():
        path = os.path.join(conn_home, f"{name}.connection.json")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(config, f)


def run_check(check, placeholders, timeout, env):
    """Run one check; return (failure lines, result row count)."""
    argv = build_argv(render(check.run, placeholders))
    logging.info("check %s: %s", check.name, shlex.join(argv))
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, env=env, check=False
        )
    except subprocess.TimeoutExpired:
        return [f"{check.name}: ERROR timed out after {timeout}s"], 0
    sys.stdout.write(proc.stdout)
    rows = parse_results(proc.stdout)
    failures = [f"{check.name}: FAIL {describe(r)}" for r in failed_rows(rows)]
    if proc.returncode != 0:
        tail = (proc.stderr.strip().splitlines() or ["no stderr"])[-1]
        failures.append(f"{check.name}: ERROR exit {proc.returncode}: {tail}")
    elif not rows:
        failures.append(f"{check.name}: ERROR no results parsed from DVT output")
    return failures, len(rows)


def export_diffs(diff_dir, url, storage_options, suite_name, run_ts):
    """Copy non-empty diff files to <url>/<suite>/<run_ts>/ via fsspec."""
    files = [
        os.path.join(root, f)
        for root, _, names in os.walk(diff_dir)
        for f in names
        if os.path.getsize(os.path.join(root, f)) > 0
    ]
    if not files:
        return None
    import fsspec

    destination = f"{url.rstrip('/')}/{suite_name}/{run_ts}"
    fs, root = fsspec.core.url_to_fs(destination, **storage_options)
    fs.makedirs(root, exist_ok=True)
    for path in files:
        fs.put_file(path, f"{root}/{os.path.relpath(path, diff_dir)}")
    return destination + "/"


def notify(urls, title, body):
    if not urls:
        logging.warning("no notification URLs configured; skipping notification")
        return
    import apprise

    sender = apprise.Apprise()
    for url in urls:
        sender.add(url)
    if not sender.notify(title=title, body=body):
        logging.error("notification failed for at least one URL")


def run_suite(settings, now=None, dry_run=False):
    """Run every check in the suite; return the process exit code."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    run_ts = now.strftime("%Y%m%dT%H%M%SZ")
    diff_dir = tempfile.mkdtemp(prefix="dvt-diff-")
    placeholders = {"diff_dir": diff_dir}
    if settings.cutoff:
        cutoff = now - settings.cutoff
        placeholders["cutoff"] = cutoff.strftime("%Y-%m-%d %H:%M:%S")

    if dry_run:
        for check in settings.checks:
            print(shlex.join(build_argv(render(check.run, placeholders))))
        return 0

    env = dict(os.environ)
    env[CONN_HOME_VAR] = tempfile.mkdtemp(prefix="dvt-conn-")
    write_connections(settings.connections, env[CONN_HOME_VAR])

    failures, total = [], 0
    for check in settings.checks:
        check_failures, count = run_check(
            check, placeholders, settings.timeout_seconds, env
        )
        failures += check_failures
        total += count

    diff_location = None
    if settings.diff.url:
        try:
            diff_location = export_diffs(
                diff_dir,
                settings.diff.url,
                settings.diff.storage_options,
                settings.name,
                run_ts,
            )
        except Exception as e:  # report, but never mask the check results
            failures.append(f"diff export: ERROR {e}")
    elif any(files for _, _, files in os.walk(diff_dir)):
        diff_location = diff_dir

    if failures or settings.notify.when == "always":
        status = f"{len(failures)} problem(s)" if failures else "all passed"
        title = f"DVT {settings.name}: {status}"
        lines = failures[:MAX_LINES]
        if len(failures) > MAX_LINES:
            lines.append(f"... and {len(failures) - MAX_LINES} more")
        lines.append(f"{total} result row(s), run {run_ts}")
        if "cutoff" in placeholders:
            lines.append(f"cutoff {placeholders['cutoff']} UTC")
        if diff_location:
            lines.append(f"diff files: {diff_location}")
        urls = [u.get_secret_value() for u in settings.notify.urls]
        notify(urls, title, "\n".join(lines))
        logging.info("%s\n%s", title, "\n".join(lines))
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite", help="Path to the suite YAML file")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the DVT commands and exit"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    return run_suite(load_settings(args.suite), dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
