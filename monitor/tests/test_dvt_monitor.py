import datetime
import json
import os
import stat
import sys
import textwrap

import pydantic
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dvt_monitor  # noqa: E402

HEADER = (
    "validation_name,validation_type,target_table_name,difference,validation_status"
)
PASS_ROW = f"{HEADER}\ncount,Column,t1,0.0,success\n"
NOW = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("DVT_MONITOR_"):
            monkeypatch.delenv(key)


@pytest.fixture
def fake_dvt(tmp_path, monkeypatch):
    """Put a fake data-validation on PATH; it logs argv + conn home, plays a script."""

    def install(stdout="", exit_code=0, stderr="", diff_bytes=None):
        script = tmp_path / "bin" / "data-validation"
        script.parent.mkdir(exist_ok=True)
        script.write_text(textwrap.dedent(f"""\
                #!{sys.executable}
                import json, os, sys
                args = sys.argv[1:]
                with open({str(tmp_path / "calls.log")!r}, "a") as f:
                    f.write(json.dumps({{
                        "argv": args, "conn_home": os.environ.get("PSO_DV_CONN_HOME"),
                    }}) + "\\n")
                if {diff_bytes!r} is not None and "--emit-diff-file" in args:
                    path = args[args.index("--emit-diff-file") + 1].replace("{{table}}", "t")
                    with open(path, "w") as f:
                        f.write({diff_bytes!r})
                sys.stdout.write({stdout!r})
                sys.stderr.write({stderr!r})
                sys.exit({exit_code})
                """))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
        log = tmp_path / "calls.log"
        return lambda: [json.loads(line) for line in log.read_text().splitlines()]

    return install


@pytest.fixture
def sent(monkeypatch):
    messages = []
    monkeypatch.setattr(
        dvt_monitor,
        "notify",
        lambda urls, title, body: messages.append((urls, title, body)),
    )
    return messages


CONNECTIONS = {"src": {"source_type": "Postgres"}, "tgt": {"source_type": "Postgres"}}
CONN_YAML = "connections:\n  src: {source_type: Postgres}\n"


def _suite(*runs, **extra):
    extra.setdefault("connections", CONNECTIONS)
    return dvt_monitor.Settings(
        name="sales",
        checks=[{"name": f"c{i}", "run": run} for i, run in enumerate(runs)],
        **extra,
    )


def _write_suite(tmp_path, text):
    path = tmp_path / "suite.yaml"
    path.write_text(textwrap.dedent(text))
    return str(path)


# --- settings -------------------------------------------------------------


def test_parse_duration():
    assert dvt_monitor.parse_duration("2h") == datetime.timedelta(hours=2)
    assert dvt_monitor.parse_duration("30m") == datetime.timedelta(minutes=30)
    with pytest.raises(ValueError):
        dvt_monitor.parse_duration("2 hours")


def test_load_settings_from_yaml(tmp_path):
    path = _write_suite(
        tmp_path,
        """\
        name: sales
        cutoff: 2h
        connections:
          src: {source_type: Postgres}
        checks:
          - {name: x, run: validate column -sc src -tc src}
        """,
    )
    settings = dvt_monitor.load_settings(path)
    assert settings.name == "sales"
    assert settings.cutoff == datetime.timedelta(hours=2)
    assert settings.notify.when == "fail"
    assert settings.diff.url is None


def test_env_overrides_yaml_and_holds_secrets(tmp_path, monkeypatch):
    path = _write_suite(
        tmp_path,
        """\
        name: sales
        cutoff: 2h
        connections:
          src: {source_type: Postgres, host: db, port: 5432, user: dvt}
        checks:
          - {name: x, run: validate column}
        """,
    )
    monkeypatch.setenv("DVT_MONITOR_CUTOFF", "30m")
    monkeypatch.setenv("DVT_MONITOR_NOTIFY__URLS", '["slack://T/B/C"]')
    monkeypatch.setenv("DVT_MONITOR_CONNECTIONS__SRC__PASSWORD", "s3cret")
    monkeypatch.setenv("DVT_MONITOR_DIFF__STORAGE_OPTIONS", '{"token": "t0k"}')
    settings = dvt_monitor.load_settings(path)

    assert settings.cutoff == datetime.timedelta(minutes=30)
    assert [u.get_secret_value() for u in settings.notify.urls] == ["slack://T/B/C"]
    # The env secret merges into the YAML connection instead of replacing it.
    assert settings.connections["src"] == {
        "source_type": "Postgres",
        "host": "db",
        "port": 5432,
        "user": "dvt",
        "password": "s3cret",
    }
    assert settings.diff.storage_options == {"token": "t0k"}
    for secret in ("slack://T/B/C", "s3cret", "t0k"):
        assert secret not in repr(settings)


@pytest.mark.parametrize(
    "text, error",
    [
        (f"name: s\n{CONN_YAML}checks: []\n", "at least 1"),
        (f"name: s\n{CONN_YAML}checks:\n  - {{name: x}}\n", "run"),
        (
            f"name: s\n{CONN_YAML}cutoff: 2 hours\nchecks:\n  - {{name: x, run: y}}\n",
            "duration",
        ),
        (
            f"name: s\n{CONN_YAML}notify_env: X\nchecks:\n  - {{name: x, run: y}}\n",
            "notify_env",
        ),
        (
            f"name: s\n{CONN_YAML}notify: {{when: never}}\nchecks:\n  - {{name: x, run: y}}\n",
            "when",
        ),
        ("name: s\nchecks:\n  - {name: x, run: y}\n", "connections"),
        ("name: s\nconnections: {}\nchecks:\n  - {name: x, run: y}\n", "connections"),
        (
            f"name: s\n{CONN_YAML}checks:\n  - {{name: x, run: validate column -sc src -tc tgt}}\n",
            "check 'x' uses undefined connection\\(s\\): tgt",
        ),
    ],
)
def test_invalid_settings_fail_at_startup(tmp_path, text, error):
    with pytest.raises(pydantic.ValidationError, match=error):
        dvt_monitor.load_settings(_write_suite(tmp_path, text))


def test_missing_suite_file():
    with pytest.raises(FileNotFoundError):
        dvt_monitor.load_settings("/nonexistent/suite.yaml")


# --- command building and parsing -----------------------------------------


def test_render_keeps_other_braces():
    out = dvt_monitor.render(
        "--filters \"t < '{cutoff}'\" --emit-diff-file {diff_dir}/{table}.jsonl",
        {"cutoff": "2026-12-11 10:00:00", "diff_dir": "/tmp/d"},
    )
    assert (
        out
        == "--filters \"t < '2026-12-11 10:00:00'\" --emit-diff-file /tmp/d/{table}.jsonl"
    )


@pytest.mark.parametrize(
    "command",
    [
        "validate column -tbls a.b",
        "data-validation validate column -tbls a.b --format table",
        "validate column -fmt json -tbls a.b",
        "validate column --format=text -tbls a.b",
    ],
)
def test_build_argv_forces_csv(command):
    assert dvt_monitor.build_argv(command) == [
        "data-validation",
        "validate",
        "column",
        "-tbls",
        "a.b",
        "--format",
        "csv",
    ]


def test_parse_results_skips_repeated_headers():
    stdout = (
        f"{HEADER}\ncount,Column,t1,0.0,success\n{HEADER}\ncount,Column,t2,3.0,fail\n"
    )
    rows = dvt_monitor.parse_results(stdout)
    assert [r["target_table_name"] for r in rows] == ["t1", "t2"]
    assert rows[1]["validation_status"] == "fail"


CH_HEADER = (
    "validation_name,validation_type,target_table_name,source_agg_value,"
    "target_agg_value,difference,chunk_start,validation_status"
)


def test_chunk_hash_reports_the_table_summary_not_every_chunk():
    stdout = (
        f"{CH_HEADER}\n"
        "ChunkHash,ChunkHash,orders,156,156,2,1,fail\n"
        "ChunkHash,ChunkHash,orders,157,157,1,500,fail\n"
        "ChunkHash,ChunkHash,orders,5000,5000,3,,fail\n"
    )
    failed = dvt_monitor.failed_rows(dvt_monitor.parse_results(stdout))
    assert [dvt_monitor.describe(r) for r in failed] == [
        "orders ChunkHash 3 differing row(s) (rows: source=5000 target=5000)"
    ]


def test_chunk_rows_kept_when_summary_missing():
    stdout = f"{CH_HEADER}\nChunkHash,ChunkHash,orders,156,156,2,1,fail\n"
    assert len(dvt_monitor.failed_rows(dvt_monitor.parse_results(stdout))) == 1


# --- runs -------------------------------------------------------------------


def test_all_pass_exits_zero_without_notifying(fake_dvt, sent):
    fake_dvt(stdout=PASS_ROW)
    assert dvt_monitor.run_suite(_suite("validate column"), now=NOW) == 0
    assert sent == []


def test_notify_always_sends_on_success(fake_dvt, sent):
    fake_dvt(stdout=PASS_ROW)
    suite = _suite("validate column", notify={"when": "always", "urls": ["json://x"]})
    assert dvt_monitor.run_suite(suite, now=NOW) == 0
    urls, title, _ = sent[0]
    assert urls == ["json://x"]
    assert title == "DVT sales: all passed"


def test_fail_row_exits_one_and_notifies(fake_dvt, sent):
    fake_dvt(stdout=f"{HEADER}\nmax__updated_at,Column,orders,-5400.0,fail\n")
    assert dvt_monitor.run_suite(_suite("validate column"), now=NOW) == 1
    _, title, body = sent[0]
    assert title == "DVT sales: 1 problem(s)"
    assert "c0: FAIL orders max__updated_at difference=-5400.0" in body


def test_dvt_error_is_reported(fake_dvt, sent):
    fake_dvt(exit_code=1, stderr="Traceback\nConnectionError: refused\n")
    assert dvt_monitor.run_suite(_suite("validate column"), now=NOW) == 1
    assert "c0: ERROR exit 1: ConnectionError: refused" in sent[0][2]


def test_no_results_is_an_error(fake_dvt, sent):
    fake_dvt(stdout="")
    assert dvt_monitor.run_suite(_suite("validate column"), now=NOW) == 1
    assert "no results parsed" in sent[0][2]


def test_every_check_runs_with_the_same_cutoff(fake_dvt, sent):
    calls = fake_dvt(stdout=PASS_ROW)
    suite = _suite(
        "validate column --filters \"a < '{cutoff}'\"",
        "validate column --filters \"b < '{cutoff}'\"",
        cutoff="2h",
    )
    assert dvt_monitor.run_suite(suite, now=NOW) == 0
    argvs = [c["argv"] for c in calls()]
    assert len(argvs) == 2
    assert "a < '2026-12-11 10:00:00'" in argvs[0]
    assert "b < '2026-12-11 10:00:00'" in argvs[1]
    assert argvs[0][-2:] == ["--format", "csv"]


def test_timeout_is_an_error(fake_dvt, sent, monkeypatch):
    fake_dvt()

    def boom(*args, **kwargs):
        raise dvt_monitor.subprocess.TimeoutExpired(args[0], 5)

    monkeypatch.setattr(dvt_monitor.subprocess, "run", boom)
    suite = _suite("validate column", timeout_seconds=5)
    assert dvt_monitor.run_suite(suite, now=NOW) == 1
    assert "c0: ERROR timed out after 5s" in sent[0][2]


# --- connections --------------------------------------------------------------


def test_connections_are_written_for_dvt(fake_dvt, sent, monkeypatch):
    monkeypatch.setenv("PSO_DV_CONN_HOME", "/should/be/overridden")
    calls = fake_dvt(stdout=PASS_ROW)
    connection = {"source_type": "Postgres", "host": "db", "password": "pw"}
    suite = _suite("validate column -sc src", connections={"src": connection})
    assert dvt_monitor.run_suite(suite, now=NOW) == 0

    conn_home = calls()[0]["conn_home"]
    path = os.path.join(conn_home, "src.connection.json")
    with open(path) as f:
        assert json.load(f) == connection
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


@pytest.mark.parametrize(
    "command, names",
    [
        ("validate column -sc a -tc b", ["a", "b"]),
        ("validate column --source-conn a --target-conn=b", ["a", "b"]),
        ("validate column -tbls x", []),
    ],
)
def test_connection_names(command, names):
    assert dvt_monitor.connection_names(command) == names


# --- diff files -----------------------------------------------------------------

CHUNK_FAIL = f"{CH_HEADER}\nChunkHash,ChunkHash,t,10,10,1,,fail\n"
CHUNK_RUN = "validate chunk-hash --emit-diff-file {diff_dir}/{table}.jsonl"


def test_diff_files_exported_through_fsspec(fake_dvt, sent, tmp_path):
    fake_dvt(stdout=CHUNK_FAIL, diff_bytes='{"key": 1}\n')
    destination = tmp_path / "exported"
    suite = _suite(CHUNK_RUN, diff={"url": f"file://{destination}"})
    assert dvt_monitor.run_suite(suite, now=NOW) == 1

    exported = destination / "sales" / "20261211T120000Z" / "t.jsonl"
    assert exported.read_text() == '{"key": 1}\n'
    assert f"diff files: file://{destination}/sales/20261211T120000Z/" in sent[0][2]


def test_diff_files_stay_local_without_url(fake_dvt, sent):
    fake_dvt(stdout=CHUNK_FAIL, diff_bytes='{"key": 1}\n')
    assert dvt_monitor.run_suite(_suite(CHUNK_RUN), now=NOW) == 1
    line = [x for x in sent[0][2].splitlines() if x.startswith("diff files: ")][0]
    local_dir = line.removeprefix("diff files: ")
    assert os.listdir(local_dir) == ["t.jsonl"]


def test_empty_diff_files_are_not_exported(tmp_path):
    (tmp_path / "empty.jsonl").write_text("")
    assert (
        dvt_monitor.export_diffs(str(tmp_path), f"file://{tmp_path}/out", {}, "s", "R")
        is None
    )


def test_diff_export_failure_is_reported(fake_dvt, sent):
    fake_dvt(stdout=PASS_ROW, diff_bytes="x")
    suite = _suite(CHUNK_RUN, diff={"url": "nosuchproto://bucket/p"})
    assert dvt_monitor.run_suite(suite, now=NOW) == 1
    assert "diff export: ERROR" in sent[0][2]


# --- notification ---------------------------------------------------------------


def test_notify_uses_apprise(monkeypatch):
    calls = []

    class Fake:
        def add(self, url):
            calls.append(("add", url))

        def notify(self, title, body):
            calls.append(("notify", title))
            return True

    import apprise

    monkeypatch.setattr(apprise, "Apprise", Fake)
    dvt_monitor.notify(["json://localhost"], "t", "b")
    assert calls == [("add", "json://localhost"), ("notify", "t")]


def test_example_suite_is_valid():
    example = os.path.join(os.path.dirname(__file__), "..", "examples", "sales.yaml")
    settings = dvt_monitor.load_settings(example)
    assert [c.name for c in settings.checks] == [
        "freshness",
        "completeness",
        "integrity",
    ]
    assert settings.diff.url == "file:///diffs"
