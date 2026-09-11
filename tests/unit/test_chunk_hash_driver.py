# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end ChunkHash driver tests against an in-memory fake engine.

The SQL builders are replaced with structured query descriptors which a
FakeTable evaluates over Python rows, using the same canonical encoding and
hash arithmetic as the SQL (see test_chunk_hash_validation.py for the SQL
text itself). This exercises the real driver: bisection, boundaries, hash
refinement, batching, budget, classification, and diff emission.
"""

import hashlib
import inspect
import json
import threading

import pandas
import pytest

from data_validation import chunk_hash_validation as chv
from data_validation import consts, exceptions
from data_validation.data_validation import _chunk_hash_columns

_BUILDERS = {
    "count": "build_count_sql",
    "keyset": "build_keyset_checksum_sql",
    "grouped": "build_group_by_checksum_sql",
    "download": "build_bucket_download_sql",
    "sample": "build_boundary_sample_sql",
    "columnar": "build_columnar_boundaries_sql",
    "null": "build_null_key_count_sql",
    "minmax": "build_min_max_sql",
    "probe": "build_collation_probe_sql",
}


@pytest.fixture(autouse=True)
def structured_builders(monkeypatch):
    for kind, name in _BUILDERS.items():
        original = getattr(chv, name)
        sig = inspect.signature(original)

        def build(*args, _kind=kind, _sig=sig, **kwargs):
            bound = _sig.bind(*args, **kwargs)
            bound.apply_defaults()
            return {"kind": _kind, **bound.arguments}

        monkeypatch.setattr(chv, name, build)


def _hash_int(text):
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:15], 16)


def _canon(values):
    return "|".join(
        chv._canonical_parts(None, [None if v is None else v for v in values])
    )


def linguistic(value):
    """en_US-like collation: case-insensitive first, then case."""
    return (value.casefold(), value.swapcase())


class FakeTable(object):
    """One side's table. rows: list of dicts."""

    def __init__(
        self,
        name,
        rows,
        source_type=None,
        collation=None,
        collation_name="C",
        checksum_bias=0,
    ):
        self.name = name
        self._source_type = source_type
        self.rows = rows
        self.collation = collation
        self.collation_name = collation_name
        self.checksum_bias = checksum_bias
        self.log = []
        self.download_sizes = []
        self._lock = threading.Lock()

    # -- helpers -----------------------------------------------------------
    def _order(self, value, binary):
        if binary or self.collation is None or not isinstance(value, str):
            return value
        return self.collation(value)

    def _in_range(self, row, q):
        key = q.get("key_column") or q["primary_keys"][0]
        value = self._order(row[key], q.get("binary_key"))
        if q["start"] is not None and value < self._order(
            q["start"], q.get("binary_key")
        ):
            return False
        if q["end"] is not None:
            end = self._order(q["end"], q.get("binary_key"))
            if value > end or (value == end and not q["end_inclusive"]):
                return False
        return True

    @staticmethod
    def _bucket(row, keys, modulus):
        return _hash_int(_canon([row[k] for k in keys])) % modulus

    @staticmethod
    def _row_hash_cols(q):
        return chv._row_hash_columns(q["primary_keys"], q["comparison_columns"])

    def _bucket_frame(self, rows, q, modulus, seg_of=None):
        groups = {}
        for row in rows:
            seg = seg_of(row) if seg_of else None
            bucket = self._bucket(row, q["primary_keys"], modulus)
            cnt, ck = groups.get((seg, bucket), (0, 0))
            groups[(seg, bucket)] = (
                cnt + 1,
                ck + _hash_int(_canon([row[c] for c in self._row_hash_cols(q)])),
            )
        out = []
        for (seg, bucket), (cnt, ck) in groups.items():
            rec = {"bucket": bucket, "cnt": cnt, "checksum": ck + self.checksum_bias}
            if seg_of:
                rec["seg"] = seg
            out.append(rec)
        cols = (["seg"] if seg_of else []) + ["bucket", "cnt", "checksum"]
        return pandas.DataFrame(out, columns=cols)

    # -- executor ----------------------------------------------------------
    def __call__(self, q):
        with self._lock:
            self.log.append(q)
        kind = q["kind"]
        if kind == "null":
            n = sum(1 for r in self.rows if r[q["key_column"]] is None)
            return pandas.DataFrame({"cnt": [n]})
        if kind == "probe":
            return pandas.DataFrame({"coll": [self.collation_name]})
        if kind == "minmax":
            values = [r[q["key_column"]] for r in self.rows]
            return pandas.DataFrame(
                {
                    "kmin": [min(values) if values else None],
                    "kmax": [max(values) if values else None],
                }
            )
        rows = [r for r in self.rows if self._in_range(r, q)]
        if kind == "count":
            return pandas.DataFrame({"cnt": [len(rows)]})
        if kind == "sample":
            key = q["key_column"]
            ordered = sorted(rows, key=lambda r: self._order(r[key], q["binary_key"]))
            if q["offset"] >= len(ordered):
                return pandas.DataFrame({"b": []})
            return pandas.DataFrame({"b": [ordered[q["offset"]][key]]})
        if kind == "columnar":
            key = q["key_column"]
            ordered = sorted(rows, key=lambda r: self._order(r[key], q["binary_key"]))
            n = q["bisection_factor"]
            values = [
                ordered[len(ordered) * i // n][key] for i in range(1, n) if ordered
            ]
            return pandas.DataFrame({"b": values})
        if kind == "keyset":
            if q["parent_buckets"]:
                rows = [
                    r
                    for r in rows
                    if self._bucket(r, q["primary_keys"], q["parent_modulus"])
                    in set(q["parent_buckets"])
                ]
            return self._bucket_frame(rows, q, q["num_buckets"])
        if kind == "grouped":
            key = q["primary_keys"][0]
            bounds = [self._order(b, q["binary_key"]) for b in q["boundaries"]]

            def seg_of(row):
                value = self._order(row[key], q["binary_key"])
                for i, b in enumerate(bounds):
                    if value < b:
                        return i
                return len(bounds)

            return self._bucket_frame(rows, q, q["num_buckets"], seg_of)
        if kind == "download":
            if q["buckets"]:
                wanted = set(q["buckets"])
                rows = [
                    r
                    for r in rows
                    if self._bucket(r, q["primary_keys"], q["num_buckets"]) in wanted
                ]
            with self._lock:
                self.download_sizes.append(len(rows))
            out = []
            for r in rows:
                rec = {k: r[k] for k in q["primary_keys"]}
                rec["key_canon"] = _canon([r[k] for k in q["primary_keys"]])
                rec["row_hash"] = hashlib.md5(
                    _canon([r[c] for c in self._row_hash_cols(q)]).encode()
                ).hexdigest()
                out.append(rec)
            return pandas.DataFrame(
                out, columns=q["primary_keys"] + ["key_canon", "row_hash"]
            )
        raise AssertionError(f"unexpected query {kind}")

    def kinds(self):
        return [q["kind"] for q in self.log]


def _rows(keys, value="v", key="id"):
    return [{key: k, "a": value} for k in keys]


def _config(**overrides):
    defaults = dict(
        primary_keys=["id"],
        comparison_columns=["a"],
        bisection_factor=4,
        num_buckets=4,
        bisection_threshold=20,
        max_depth=6,
        max_parallelism=1,
    )
    defaults.update(overrides)
    return chv.ChunkHashConfig(**defaults)


def _run(src, tgt, cfg=None, diff_file=None, **kwargs):
    return chv.run_chunk_hash_validation(
        src,
        tgt,
        cfg or _config(),
        "run",
        "s",
        "t",
        source_executor=src,
        target_executor=tgt,
        diff_file=diff_file,
        **kwargs,
    )


def _diff_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


STRING_KEYS = [f"k{i:04d}" for i in range(300)]


def test_identical_tables_never_download():
    src = FakeTable("postgres", _rows(STRING_KEYS))
    tgt = FakeTable("spanner", _rows(STRING_KEYS))
    df = _run(src, tgt)
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_SUCCESS
    assert "download" not in src.kinds() + tgt.kinds()
    assert df["source_agg_value"].iloc[-1] == "300"


def test_every_difference_class_is_found_and_emitted(tmp_path):
    src_rows = _rows(STRING_KEYS)
    tgt_rows = [dict(r) for r in src_rows if r["id"] != "k0100"]  # only in source
    tgt_rows.append({"id": "zz-extra", "a": "v"})  # only in target, past source max
    tgt_rows.append({"id": "a-extra", "a": "v"})  # only in target, before source min
    for r in tgt_rows:
        if r["id"] == "k0200":
            r["a"] = "changed"  # mismatch
    path = tmp_path / "diff.jsonl"
    with open(path, "w") as fh:
        df = _run(
            FakeTable("postgres", src_rows), FakeTable("mysql", tgt_rows), diff_file=fh
        )
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert int(df["difference"].iloc[-1]) == 4
    lines = _diff_lines(path)
    found = {(r["class"], r["key"]["id"]) for r in lines if "key" in r}
    assert found == {
        ("only_in_source", "k0100"),
        ("only_in_target", "zz-extra"),
        ("only_in_target", "a-extra"),
        ("mismatch", "k0200"),
    }
    assert all(r["table"] == "s" for r in lines)
    assert lines[-1] == {"table": "s", "class": "complete", "differences": 4}


def test_null_versus_empty_string_is_a_difference():
    src = FakeTable("postgres", [{"id": "k1", "a": None}, {"id": "k2", "a": "x"}])
    tgt = FakeTable("mysql", [{"id": "k1", "a": ""}, {"id": "k2", "a": "x"}])
    df = _run(src, tgt)
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert any({"id": "k1"} in keys for keys in df["differing_keys"])


def test_duplicate_keys_fail_instead_of_passing(tmp_path):
    src_rows = _rows(STRING_KEYS[:50]) + [{"id": "k0007", "a": "v"}]
    tgt_rows = _rows(STRING_KEYS[:50])
    path = tmp_path / "diff.jsonl"
    with open(path, "w") as fh:
        df = _run(
            FakeTable("mysql", src_rows), FakeTable("spanner", tgt_rows), diff_file=fh
        )
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert {
        "class": "duplicate_in_source",
        "key": {"id": "k0007"},
        "table": "s",
    } in _diff_lines(path)


def test_checksum_mismatch_without_classified_rows_fails(tmp_path):
    """Data changing between queries (simulated by a biased checksum) must
    never be reported as success."""
    src = FakeTable("postgres", _rows(STRING_KEYS[:10]))
    tgt = FakeTable("mysql", _rows(STRING_KEYS[:10]), checksum_bias=1)
    path = tmp_path / "diff.jsonl"
    with open(path, "w") as fh:
        df = _run(src, tgt, diff_file=fh)
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert any(r["class"] == "unclassified" for r in _diff_lines(path))


MIXED_CASE_KEYS = ["Apple", "apple", "Banana", "banana", "B", "a", "Zed", "zed"] + [
    f"m{i:03d}" for i in range(60)
]


def _string_types():
    return {"id": chv.TYPE_STRING, "a": chv.TYPE_STRING}


def test_linguistic_collation_side_is_compared_in_binary_order(tmp_path):
    """PostgreSQL en_US orders 'a' < 'B'; Spanner orders 'B' < 'a'. Without a
    forced binary collation rows land in different segments on each side."""
    src_rows = _rows(MIXED_CASE_KEYS)
    tgt_rows = _rows(MIXED_CASE_KEYS) + [{"id": "Aardvark", "a": "v"}]
    src = FakeTable("spanner", src_rows)
    tgt = FakeTable(
        "postgres", tgt_rows, collation=linguistic, collation_name="en_US.UTF-8"
    )
    cfg = _config(
        bisection_threshold=4,
        source_types=_string_types(),
        target_types=_string_types(),
    )
    path = tmp_path / "diff.jsonl"
    with open(path, "w") as fh:
        df = _run(src, tgt, cfg, diff_file=fh)
    assert "probe" in tgt.kinds() and "probe" not in src.kinds()
    assert all(q.get("binary_key") for q in tgt.log if "binary_key" in q)
    keyed = [r for r in _diff_lines(path) if "key" in r]
    assert keyed == [
        {"table": "s", "class": "only_in_target", "key": {"id": "Aardvark"}}
    ]
    assert int(df["difference"].iloc[-1]) == 1


def test_binary_collation_side_keeps_native_ordering():
    tgt = FakeTable("postgres", _rows(MIXED_CASE_KEYS), collation_name="C")
    cfg = _config(source_types=_string_types(), target_types=_string_types())
    df = _run(FakeTable("spanner", _rows(MIXED_CASE_KEYS)), tgt, cfg)
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_SUCCESS
    assert not any(q.get("binary_key") for q in tgt.log)


def test_doris_is_never_probed_for_collation():
    tgt = FakeTable(
        "mysql", _rows(MIXED_CASE_KEYS), source_type=consts.SOURCE_TYPE_DORIS
    )
    cfg = _config(source_types=_string_types(), target_types=_string_types())
    _run(FakeTable("spanner", _rows(MIXED_CASE_KEYS)), tgt, cfg)
    assert "probe" not in tgt.kinds()


def _int_types():
    return {"id": chv.TYPE_INTEGER, "a": chv.TYPE_STRING}


def test_integer_keys_split_arithmetically_and_cover_both_extents():
    src_rows = _rows(range(1, 500))
    tgt_rows = _rows(range(1, 500)) + _rows([100000])  # far past the source max
    src, tgt = FakeTable("spanner", src_rows), FakeTable("mysql", tgt_rows)
    cfg = _config(source_types=_int_types(), target_types=_int_types())
    df = _run(src, tgt, cfg)
    assert "sample" not in src.kinds() + tgt.kinds()
    assert "columnar" not in src.kinds() + tgt.kinds()
    assert any({"id": 100000} in keys for keys in df["differing_keys"])
    assert int(df["difference"].iloc[-1]) == 1


def test_collapsed_range_refines_by_hash_and_downloads_in_batches():
    """One hot first-key value: ranges cannot be cut, so the leaf must
    refine by key hash instead of downloading the whole range."""
    rows = [{"k1": "hot", "k2": f"{i:05d}", "a": "v"} for i in range(3000)]
    tgt_rows = [dict(r) for r in rows]
    tgt_rows[1234]["a"] = "changed"
    src, tgt = FakeTable("postgres", rows), FakeTable("mysql", tgt_rows)
    cfg = _config(primary_keys=["k1", "k2"], bisection_threshold=50, num_buckets=4)
    df = _run(src, tgt, cfg)
    assert any(q["kind"] == "keyset" and q["parent_buckets"] for q in src.log)
    assert max(src.download_sizes) <= 50
    assert int(df["difference"].iloc[-1]) == 1
    assert any({"k1": "hot", "k2": "01234"} in keys for keys in df["differing_keys"])


def test_dense_differences_download_in_bounded_batches():
    rows = _rows(STRING_KEYS)
    tgt_rows = [{"id": r["id"], "a": "other"} for r in rows]
    src, tgt = FakeTable("postgres", rows), FakeTable("mysql", tgt_rows)
    df = _run(src, tgt, _config(max_depth=0, bisection_threshold=40))
    assert int(df["difference"].iloc[-1]) == 300
    assert max(src.download_sizes) <= 40


def test_budget_stops_downloads_and_ends_with_trailer(tmp_path):
    rows = _rows(STRING_KEYS)
    tgt_rows = [{"id": r["id"], "a": "other"} for r in rows]
    src, tgt = FakeTable("postgres", rows), FakeTable("mysql", tgt_rows)
    path = tmp_path / "diff.jsonl"
    with open(path, "w") as fh:
        df = _run(src, tgt, _config(max_diff_rows=60), diff_file=fh)
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert sum(src.download_sizes) + sum(tgt.download_sizes) <= 60
    lines = _diff_lines(path)
    assert lines[-1]["class"] == "budget_exceeded"
    assert [r for r in lines if r["class"] == "budget_exceeded"] == [lines[-1]]
    budget_rows = df.iloc[:-1][df.iloc[:-1]["difference"].isna()]
    assert not budget_rows.empty


def test_parallel_matches_serial():
    rows = _rows(STRING_KEYS)
    tgt_rows = [dict(r) for r in rows]
    for i in (3, 77, 150, 299):
        tgt_rows[i]["a"] = "x"

    def run(mp):
        df = _run(
            FakeTable("postgres", rows),
            FakeTable("mysql", tgt_rows),
            _config(max_parallelism=mp),
        )
        return df.drop(columns=["start_time", "end_time"]).reset_index(drop=True)

    pandas.testing.assert_frame_equal(run(1), run(4))


def test_both_sides_empty():
    df = _run(FakeTable("postgres", []), FakeTable("mysql", []))
    assert len(df) == 2
    assert (df["validation_status"] == consts.VALIDATION_STATUS_SUCCESS).all()


def test_one_side_empty_reports_every_row():
    df = _run(FakeTable("postgres", []), FakeTable("mysql", _rows(STRING_KEYS[:30])))
    assert int(df["difference"].iloc[-1]) == 30


def test_null_first_key_is_rejected():
    with pytest.raises(exceptions.ValidationException, match="is NULL"):
        _run(FakeTable("postgres", [{"id": None, "a": "v"}]), FakeTable("mysql", []))


def test_cloud_sql_connections_are_rejected():
    src = FakeTable("postgres", [], source_type=consts.SOURCE_TYPE_CLOUDSQL_POSTGRES)
    with pytest.raises(exceptions.ValidationException, match="Cloud SQL"):
        _run(src, FakeTable("mysql", []))


def test_target_column_names_may_differ_in_case():
    src_rows = [{"id": k, "a": "v"} for k in STRING_KEYS[:40]]
    tgt_rows = [{"ID": k, "A": "v"} for k in STRING_KEYS[:40]]
    tgt_rows[5]["A"] = "changed"
    cfg = _config(target_primary_keys=["ID"], target_comparison_columns=["A"])
    df = _run(FakeTable("postgres", src_rows), FakeTable("spanner", tgt_rows), cfg)
    assert any({"id": STRING_KEYS[5]} in keys for keys in df["differing_keys"])


def test_pinned_snapshot_applies_to_bigquery_only(caplog):
    import datetime

    src = FakeTable("bigquery", _rows(STRING_KEYS[:10]))
    tgt = FakeTable("postgres", _rows(STRING_KEYS[:10]))
    ts = datetime.datetime(2026, 12, 8, 1, 2, 3, 456789, tzinfo=datetime.timezone.utc)
    _run(src, tgt, snapshot_time=ts)
    assert all(
        q.get("as_of") == "2026-12-08 01:02:03.456789+00:00"
        for q in src.log
        if "as_of" in q
    )
    assert "cannot be pinned" in caplog.text


# --------------------------------------------------------------------------
# Wiring: column resolution, diff file handling
# --------------------------------------------------------------------------


def test_chunk_hash_columns_resolves_case_and_skips_unhashable(caplog):
    import ibis

    source = ibis.schema(
        {"ID": "int64", "Name": "string", "score": "float64", "doc": "json"}
    )
    target = ibis.schema(
        {"id": "int64", "name": "string", "score": "float64", "doc": "json"}
    )
    cols = _chunk_hash_columns(["id"], [], source, target)
    assert cols["source_keys"] == ["ID"] and cols["target_keys"] == ["id"]
    assert cols["source_columns"] == ["Name"] and cols["target_columns"] == ["name"]
    assert cols["source_types"] == {"ID": "integer", "Name": "string"}
    assert "score" in caplog.text and "doc" in caplog.text


def test_explicit_unhashable_column_fails_preflight():
    import ibis

    schema = ibis.schema({"id": "int64", "score": "float64"})
    cols = _chunk_hash_columns(["id"], ["score"], schema, schema)
    cfg = chv.ChunkHashConfig(
        cols["source_keys"],
        cols["source_columns"],
        source_types=cols["source_types"],
        target_types=cols["target_types"],
    )
    with pytest.raises(exceptions.ValidationException, match="score"):
        chv.preflight(FakeTable("postgres", []), FakeTable("mysql", []), cfg)


def test_mismatched_key_families_fail_preflight():
    cfg = chv.ChunkHashConfig(
        ["id"],
        ["a"],
        source_types={"id": chv.TYPE_INTEGER, "a": chv.TYPE_STRING},
        target_types={"id": chv.TYPE_STRING, "a": chv.TYPE_STRING},
    )
    with pytest.raises(exceptions.ValidationException, match="range-partition"):
        chv.preflight(FakeTable("postgres", []), FakeTable("mysql", []), cfg)


def test_primary_key_column_configs_are_accepted():
    import ibis

    schema = ibis.schema({"id": "int64", "a": "string"})
    key = {consts.CONFIG_SOURCE_COLUMN: "id", consts.CONFIG_TARGET_COLUMN: "id"}
    assert _chunk_hash_columns([key], [], schema, schema)["source_keys"] == ["id"]


def test_diff_file_writer_renames_only_on_success(tmp_path):
    path = str(tmp_path / "d.jsonl")
    with chv.DiffFileWriter(path) as fh:
        fh.write("x\n")
    assert (tmp_path / "d.jsonl").read_text() == "x\n"

    failed = str(tmp_path / "f.jsonl")
    with pytest.raises(RuntimeError):
        with chv.DiffFileWriter(failed) as fh:
            fh.write("partial\n")
            raise RuntimeError("boom")
    assert not (tmp_path / "f.jsonl").exists()
    assert (tmp_path / "f.jsonl.partial").read_text() == "partial\n"


def test_diff_file_writer_rejects_concurrent_same_path(tmp_path):
    path = str(tmp_path / "d.jsonl")
    with chv.DiffFileWriter(path):
        with pytest.raises(exceptions.ValidationException, match="{table}"):
            with chv.DiffFileWriter(path):
                pass
    with chv.DiffFileWriter(path):  # released afterwards
        pass


def test_resolve_diff_path():
    assert chv.resolve_diff_path("/x/{table}.jsonl", "pub.t-1") == "/x/pub.t-1.jsonl"
    assert chv.resolve_diff_path("/x/{table}.jsonl", "a/b") == "/x/a_b.jsonl"
    assert chv.resolve_diff_path(None, "t") is None


def test_tinyint_boolean_is_rendered_as_boolean_on_both_sides():
    import ibis

    source = ibis.schema({"id": "int64", "flag": "boolean"})
    target = ibis.schema({"id": "int64", "flag": "int8"})  # MySQL/Doris BOOLEAN
    cols = _chunk_hash_columns(["id"], [], source, target)
    assert cols["source_types"]["flag"] == chv.TYPE_BOOLEAN
    assert cols["target_types"]["flag"] == chv.TYPE_BOOLEAN
