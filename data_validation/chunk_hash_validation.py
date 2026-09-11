"""ChunkHash validation: cross-database table diff with warehouse-side compute.

Implements ADR-0003 (reladiff-inspired, see the amendment sections there):
key-range segments, per-segment bucket checksums computed entirely inside the
databases, recursive bisection into mismatched segments, hash-bucket
refinement once a range cannot be cut further, and batched bucket-filtered
row downloads. The container never holds more than one download batch of
(key, hash) rows.

Range expansion is ONE grouped query per side per level (CASE-assigned
segments) on every engine. Boundaries come from arithmetic splits when the
first key is an integer on both sides (reladiff parity, zero queries);
otherwise they are sampled from one side: keyset offset sampling on row
stores, a hash-sampled NTILE on columnar engines (BigQuery, Doris).

Cross-engine invariants (do not change unilaterally):
- Row checksum = SUM of the leading HASH_SUM_HEXDIGITS hex chars of the MD5
  digest, as an exact integer (FARM_FINGERPRINT when BOTH sides are Google
  dialects). POSITIVE SUBSTR position only: PostgreSQL substr() with a
  negative start returns the whole string.
- Cast to NUMERIC/DECIMAL before SUM: exact arithmetic, overflow raises.
- Every hashed value is rendered to one canonical text per logical type
  (_text_expr) and length-prefixed with a CHARACTER count, NULL encoded as
  '-1:', so the encoding is injective and identical on every engine.
- String range keys are compared in byte (code point) order on every side:
  Spanner/BigQuery/Doris natively, PostgreSQL/MySQL via an explicit binary
  collation when the column's collation is not already binary. Otherwise the
  two sides would assign the same row to different segments.
- The root range is unbounded for non-integer keys, so no row is ever
  outside the validated range regardless of collation.

Range predicates apply to the FIRST primary key column; additional key
columns participate in the key hash (bucketing) only.

Parallel execution: with max_parallelism > 1 the independent top-level work
(boundary sampling and subrange resolution) is dispatched to a
ThreadPoolExecutor. Workers never re-enter the pool, and results are joined
in submission order, so output is deterministic. The max_diff_rows download
budget is enforced atomically (reserve-then-reconcile); once it trips, no
further rows are downloaded.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from numbers import Integral, Real
from typing import NamedTuple

import pandas

from data_validation import consts, exceptions

# Hex digits of the row-hash digest folded into SUM(): 60 bits is exact in
# every engine's INT64 and leaves ~1e10 rows of NUMERIC headroom per bucket.
HASH_SUM_HEXDIGITS = 15

# Tier-1 dialect registry (ADR-0003). Adding a dialect = SQL fragments below
# + an entry here + a spike proving checksum equality.
_HASHSUM_SUPPORTED_BACKENDS = frozenset({"bigquery", "spanner", "postgres", "mysql"})

_ZETASQL_BACKENDS = frozenset({"bigquery", "spanner"})

# Hash-bucket refinement limits: the modulus never exceeds 2^40 (exact in
# every engine), and a refinement/download query never carries more than
# _MAX_IN_LIST bucket ids.
_MAX_REFINE_MODULUS = 2**40
_MAX_IN_LIST = 1000

# Each side chooses one execution plan at run start. The plan selects the
# boundary derivation used when that side is sampled.
_STRATEGY_GROUP_BY = "group_by"
_STRATEGY_KEYSET = "keyset"


class _ExecutionPlan(NamedTuple):
    range_expansion: str


_BOUNDARY_KEYSET_PLAN = _ExecutionPlan(_STRATEGY_KEYSET)
_BOUNDARY_GROUPED_PLAN = _ExecutionPlan(_STRATEGY_GROUP_BY)
# Hash-sampled NTILE boundaries where ORDER BY ... OFFSET is a full sort per
# sample (BigQuery: no index, every offset query is a billed full sort) or
# where per-query memory limits make global sorts infeasible (Doris).
_EXECUTION_PLAN_BY_SOURCE_TYPE = {
    consts.SOURCE_TYPE_DORIS: _BOUNDARY_GROUPED_PLAN,
    consts.SOURCE_TYPE_BIGQUERY: _BOUNDARY_GROUPED_PLAN,
}


def _source_type_for_client(client):
    source_type = getattr(client, "_source_type", None)
    if source_type is None and getattr(client, "name", None) == "bigquery":
        source_type = consts.SOURCE_TYPE_BIGQUERY
    return source_type


def _execution_plan_for_client(client):
    """Return the complete execution plan for one connected data source."""
    return _EXECUTION_PLAN_BY_SOURCE_TYPE.get(
        _source_type_for_client(client), _BOUNDARY_KEYSET_PLAN
    )


RESULT_COLUMNS = [
    "run_id",
    "source_table_name",
    "target_table_name",
    "validation_type",
    "chunk_start",
    "chunk_end",
    "source_rows",
    "target_rows",
    "difference_count",
    "differing_keys",
    "validation_status",
]

VALIDATION_TYPE_CHUNK_HASH = "ChunkHash"

# Diff file record classes.
DIFF_ONLY_IN_SOURCE = "only_in_source"
DIFF_ONLY_IN_TARGET = "only_in_target"
DIFF_MISMATCH = "mismatch"
DIFF_DUPLICATE_IN_SOURCE = "duplicate_in_source"
DIFF_DUPLICATE_IN_TARGET = "duplicate_in_target"
DIFF_UNCLASSIFIED = "unclassified"
# Terminal trailer classes: exactly one is the last line of a finished file.
DIFF_COMPLETE = "complete"
DIFF_BUDGET_EXCEEDED = "budget_exceeded"

# --------------------------------------------------------------------------
# Logical type categories. Every hashed column is rendered to one canonical
# text per category so equal values hash equally on every engine.
# --------------------------------------------------------------------------

TYPE_STRING = "string"
TYPE_INTEGER = "integer"
TYPE_DECIMAL = "decimal"
TYPE_BOOLEAN = "boolean"
TYPE_DATE = "date"
TYPE_TIMESTAMP = "timestamp"  # no time zone (DATETIME)
TYPE_TIMESTAMP_TZ = "timestamp_tz"
TYPE_BINARY = "binary"
TYPE_FLOAT = "float"
TYPE_OTHER = "other"

HASHABLE_TYPES = frozenset(
    {
        TYPE_STRING,
        TYPE_INTEGER,
        TYPE_DECIMAL,
        TYPE_BOOLEAN,
        TYPE_DATE,
        TYPE_TIMESTAMP,
        TYPE_TIMESTAMP_TZ,
        TYPE_BINARY,
    }
)

# First-key ordering families: both sides must order the key the same way.
_KEY_FAMILIES = {
    TYPE_STRING: "string",
    TYPE_INTEGER: "numeric",
    TYPE_DECIMAL: "numeric",
    TYPE_DATE: "date",
    TYPE_TIMESTAMP: "timestamp",
    TYPE_TIMESTAMP_TZ: "timestamp",
}


def type_category(dtype):
    """Map an ibis data type to a ChunkHash type category."""
    if dtype is None:
        return TYPE_STRING
    if dtype.is_string() or dtype.is_uuid():
        return TYPE_STRING
    if dtype.is_boolean():
        return TYPE_BOOLEAN
    if dtype.is_integer():
        return TYPE_INTEGER
    if dtype.is_decimal():
        return TYPE_DECIMAL
    if dtype.is_floating():
        return TYPE_FLOAT
    if dtype.is_timestamp():
        return TYPE_TIMESTAMP_TZ if dtype.timezone else TYPE_TIMESTAMP
    if dtype.is_date():
        return TYPE_DATE
    if dtype.is_binary():
        return TYPE_BINARY
    return TYPE_OTHER


def reconcile_categories(source_category, target_category):
    """Align one column's categories across sides.

    MySQL/Doris BOOLEAN is TINYINT(1), which ibis types as an integer; when
    the other side is a real boolean both sides render it as a boolean.
    """
    pair = {source_category, target_category}
    if pair == {TYPE_BOOLEAN, TYPE_INTEGER}:
        return TYPE_BOOLEAN, TYPE_BOOLEAN
    return source_category, target_category


class ChunkHashConfig(object):
    """Configuration for a ChunkHash validation run.

    Args:
        primary_keys: source key column(s); ranges are cut on the first.
        comparison_columns: source columns hashed into the row checksum.
        target_primary_keys / target_comparison_columns: the matching target
            column names (same order); default to the source names.
        source_types / target_types: {column: type category}; None keeps
            the plain string-cast rendering (no type normalization).
        bisection_factor: sub-segments per expansion (and the hash-bucket
            refinement factor).
        num_buckets: intra-segment hash buckets (MOD of key hash).
        bisection_threshold: row count at/under which a mismatching segment
            is downloaded and diffed locally; also the download batch size.
        max_depth: bisection recursion cap.
        max_diff_rows: optional cap on rows downloaded for diffing (None =
            unlimited). When it trips no further rows are downloaded, the
            run fails and the diff file ends with a budget_exceeded trailer.
    """

    def __init__(
        self,
        primary_keys,
        comparison_columns,
        bisection_factor=32,
        num_buckets=16,
        bisection_threshold=16000,
        max_depth=8,
        max_diff_rows=None,
        max_parallelism=4,
        target_primary_keys=None,
        target_comparison_columns=None,
        source_types=None,
        target_types=None,
    ):
        self.primary_keys = list(primary_keys)
        self.comparison_columns = list(comparison_columns)
        self.target_primary_keys = list(target_primary_keys or self.primary_keys)
        self.target_comparison_columns = list(
            target_comparison_columns or self.comparison_columns
        )
        if len(self.target_primary_keys) != len(self.primary_keys) or len(
            self.target_comparison_columns
        ) != len(self.comparison_columns):
            raise exceptions.ValidationException(
                "ChunkHash source and target column lists must have the same length."
            )
        self.source_types = dict(source_types) if source_types is not None else None
        self.target_types = dict(target_types) if target_types is not None else None
        self.bisection_factor = int(bisection_factor)
        if self.bisection_factor <= 1:
            raise exceptions.ValidationException(
                "ChunkHash bisection factor must be greater than 1."
            )
        self.num_buckets = int(num_buckets)
        self.bisection_threshold = int(bisection_threshold)
        self.max_depth = int(max_depth)
        self.max_diff_rows = None if max_diff_rows is None else int(max_diff_rows)
        self.max_parallelism = max(1, int(max_parallelism))

    def key_category(self, role):
        types = self.source_types if role == "source" else self.target_types
        keys = self.primary_keys if role == "source" else self.target_primary_keys
        if types is None:
            return None
        return types.get(keys[0], TYPE_STRING)

    @property
    def integer_keys(self):
        return (
            self.key_category("source") == TYPE_INTEGER
            and self.key_category("target") == TYPE_INTEGER
        )


def preflight(source_client, target_client, config):
    """Fail fast on unsupported dialects, types, or missing configuration.

    No fallback: the caller is told to use row validation instead.
    """
    for role, client in (("source", source_client), ("target", target_client)):
        name = getattr(client, "name", None)
        if name not in _HASHSUM_SUPPORTED_BACKENDS:
            raise exceptions.ValidationException(
                f"ChunkHash validation does not support {role} dialect "
                f"'{name}'. Supported: {sorted(_HASHSUM_SUPPORTED_BACKENDS)}. "
                "Use row validation for this engine."
            )
    if not config.primary_keys:
        raise exceptions.ValidationException(
            "ChunkHash validation requires at least one primary key column. "
            "Use row validation for keyless tables."
        )
    if not config.comparison_columns:
        raise exceptions.ValidationException(
            "ChunkHash validation requires explicit comparison columns."
        )
    for role, types, columns in (
        (
            "source",
            config.source_types,
            config.primary_keys + config.comparison_columns,
        ),
        (
            "target",
            config.target_types,
            config.target_primary_keys + config.target_comparison_columns,
        ),
    ):
        if types is None:
            continue
        unsupported = [
            f"{c} ({types.get(c)})"
            for c in columns
            if types.get(c, TYPE_STRING) not in HASHABLE_TYPES
        ]
        if unsupported:
            raise exceptions.ValidationException(
                f"ChunkHash cannot hash these {role} columns identically across "
                f"engines: {', '.join(unsupported)}. Exclude them with "
                "--comparison-columns or use row validation."
            )
    src_key, tgt_key = config.key_category("source"), config.key_category("target")
    if src_key is not None and tgt_key is not None:
        src_family, tgt_family = _KEY_FAMILIES.get(src_key), _KEY_FAMILIES.get(tgt_key)
        if src_family is None or tgt_family is None or src_family != tgt_family:
            raise exceptions.ValidationException(
                f"ChunkHash cannot range-partition on primary key "
                f"'{config.primary_keys[0]}' typed {src_key} (source) and "
                f"{tgt_key} (target): the first key must be a string, numeric, "
                "date, or timestamp column ordered the same way on both sides. "
                "Put a compatible column first in --primary-keys."
            )


# --------------------------------------------------------------------------
# SQL builders -- pure functions, no I/O. dialect = backend .name string.
# --------------------------------------------------------------------------


def _is_zetasql(dialect):
    return dialect in _ZETASQL_BACKENDS


def _is_postgres(dialect):
    return dialect.startswith(("postgres", "cloudsql_postgres"))


def _is_mysql(dialect):
    return dialect.startswith(("mysql", "cloudsql_mysql"))


def quote_ident(dialect, ident):
    if _is_zetasql(dialect) or _is_mysql(dialect):
        return "`" + ident.replace("`", "``") + "`"
    return '"' + ident.replace('"', '""') + '"'


def _quote_table(dialect, table):
    """Quote a possibly dotted table name: each part quoted separately.

    'public.farmers' must become "public"."farmers", not "public.farmers".
    """
    return ".".join(quote_ident(dialect, part) for part in table.split("."))


def _table_sql(dialect, table, as_of=None):
    """Quoted table reference, pinned to a snapshot where the engine allows."""
    ref = _quote_table(dialect, table)
    if as_of is not None and dialect == "bigquery":
        ref += f" FOR SYSTEM_TIME AS OF TIMESTAMP {_quote_string(dialect, as_of)}"
    return ref


def _quote_string(dialect, text):
    """Quote a string literal with the dialect's escaping rules.

    GoogleSQL and MySQL process backslash escapes inside literals, so the
    backslash itself must be escaped there; GoogleSQL also does not accept
    the doubled-quote form.
    """
    text = str(text)
    if dialect and _is_zetasql(dialect):
        text = (
            text.replace("\\", "\\\\")
            .replace("'", "\\'")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
        )
        return "'" + text + "'"
    if dialect and _is_mysql(dialect):
        text = text.replace("\\", "\\\\")
    return "'" + text.replace("'", "''") + "'"


def sql_literal(value, dialect=None):
    """Render a key value (from either side) as a literal for `dialect`."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Real):
        return repr(float(value))
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        text = value.strftime("%Y-%m-%d %H:%M:%S.%f")
        if dialect == "spanner":
            # Spanner coerces zone-less strings in America/Los_Angeles.
            text += "+00:00"
        return _quote_string(dialect, text)
    if isinstance(value, datetime.date):
        return _quote_string(dialect, value.isoformat())
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise exceptions.ValidationException(
            "ChunkHash cannot range-partition on a binary primary key column."
        )
    return _quote_string(dialect, value)


def _string_type(dialect):
    if _is_zetasql(dialect):
        return "STRING"
    return "TEXT" if _is_postgres(dialect) else "CHAR"


def _char_length(dialect):
    # MySQL/Doris LENGTH() counts bytes; every other engine counts characters.
    return "CHAR_LENGTH" if _is_mysql(dialect) else "LENGTH"


def _trim_decimal(dialect, text):
    """Strip trailing fractional zeros: 1.50 -> 1.5, 10.00 -> 10."""
    if _is_zetasql(dialect):
        has_dot = f"STRPOS({text}, '.') > 0"
        trimmed = f"RTRIM(RTRIM({text}, '0'), '.')"
    elif _is_postgres(dialect):
        has_dot = f"POSITION('.' IN {text}) > 0"
        trimmed = f"RTRIM(RTRIM({text}, '0'), '.')"
    else:
        has_dot = f"LOCATE('.', {text}) > 0"
        trimmed = f"TRIM(TRAILING '.' FROM TRIM(TRAILING '0' FROM {text}))"
    return f"CASE WHEN {has_dot} THEN {trimmed} ELSE {text} END"


def _text_expr(dialect, ident, category):
    """Canonical text of one non-NULL value, identical on every engine."""
    cast = f"CAST({ident} AS {_string_type(dialect)})"
    if category == TYPE_BOOLEAN:
        return f"CASE WHEN {ident} THEN 'true' ELSE 'false' END"
    if category == TYPE_DECIMAL:
        return _trim_decimal(dialect, cast)
    if category == TYPE_DATE:
        if _is_zetasql(dialect):
            return f"FORMAT_DATE('%Y-%m-%d', {ident})"
        if _is_postgres(dialect):
            return f"TO_CHAR({ident}, 'YYYY-MM-DD')"
        return f"DATE_FORMAT({ident}, '%Y-%m-%d')"
    if category in (TYPE_TIMESTAMP, TYPE_TIMESTAMP_TZ):
        # Microsecond precision, UTC wall clock.
        if dialect == "bigquery" and category == TYPE_TIMESTAMP:
            return f"FORMAT_DATETIME('%Y-%m-%d %H:%M:%E6S', {ident})"
        if _is_zetasql(dialect):
            return f"FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%E6S', {ident}, 'UTC')"
        if _is_postgres(dialect):
            value = (
                f"({ident} AT TIME ZONE 'UTC')"
                if category == TYPE_TIMESTAMP_TZ
                else ident
            )
            return f"TO_CHAR({value}, 'YYYY-MM-DD HH24:MI:SS.US')"
        return f"DATE_FORMAT({ident}, '%Y-%m-%d %H:%i:%s.%f')"
    if category == TYPE_BINARY:
        if _is_zetasql(dialect):
            return f"TO_HEX({ident})"
        if _is_postgres(dialect):
            return f"ENCODE({ident}, 'hex')"
        return f"LOWER(HEX({ident}))"
    return cast


def _encode_part(value):
    """Injective encoding of one column value: '<len>:<escaped>'.

    The delimiter ':' is doubled in the value, so encoding is reversible:
    ('a:b','c') and ('a','b:c') differ, and None (SQL NULL) encodes as '-1:'
    which no string produces (len is never negative). Python mirror of the
    SQL in _canonical.
    """
    if value is None:
        return "-1:"
    text = str(value)
    return f"{len(text)}:{text.replace(':', '::')}"


def _canonical_parts(dialect, columns):
    """Python mirror of the SQL canonical encoding (see _canonical)."""
    return [_encode_part(c) for c in columns]


def _canonical(dialect, columns, types=None):
    """Injective SQL canonical string: length-prefixed '|'-joined parts.

    Each column contributes '-1:' when NULL, else '<chars>:<text>' with ':'
    doubled, over the column's canonical text (_text_expr). NULL and ''
    therefore encode differently, and values containing '|' or ':' cannot
    collide with differently split tuples.
    """
    types = types or {}
    parts = []
    for column in columns:
        ident = quote_ident(dialect, column)
        text = _text_expr(dialect, ident, types.get(column, TYPE_STRING))
        length = f"CAST({_char_length(dialect)}({text}) AS {_string_type(dialect)})"
        parts.append(
            f"CASE WHEN {ident} IS NULL THEN '-1:' "
            f"ELSE CONCAT({length}, ':', REPLACE({text}, ':', '::')) END"
        )
    return "CONCAT(" + ", '|', ".join(parts) + ")"


def _row_hash_columns(primary_keys, comparison_columns):
    """Columns hashed into every row checksum: PKs first, then comparisons.

    Primary keys MUST be inside the checksum (not only the bucket number):
    otherwise a key-only change whose old/new keys hash to the same bucket
    keeps count and checksum identical and is silently reported as success.
    """
    keys = [k for k in primary_keys if k not in comparison_columns]
    return keys + list(comparison_columns)


_GOOGLE_PAIR_BACKENDS = frozenset({"bigquery", "spanner"})


def _is_google_dialect(dialect):
    return dialect in _GOOGLE_PAIR_BACKENDS


def _row_hash_expr(dialect, expr, farm=False):
    """Per-row hash digest of a string expression.

    Hash selection is a per-RUN property decided from BOTH sides:
    FARM_FINGERPRINT when both sides are Google dialects (engine-native,
    fastest, comparable only Google-to-Google); MD5 otherwise (portable
    across Spanner/MySQL/Doris/Postgres/BigQuery). `farm` must be the
    same on both sides of a run -- mixing kinds is a correctness bug.
    """
    if farm:
        return f"FARM_FINGERPRINT({expr})"
    if _is_zetasql(dialect):
        return f"TO_HEX(MD5({expr}))"
    if _is_postgres(dialect):
        return f"md5({expr})"
    return f"MD5({expr})"


def _hash_int(dialect, expr, farm=False):
    """Per-row int: hash-derived digits, as exact numeric.

    Leading HASH_SUM_HEXDIGITS hex chars of the MD5 hex digest (60 bits,
    exact in every engine's widest integer/decimal). Position is POSITIVE;
    negative offsets are wrong in PostgreSQL (returns the whole string).
    """
    if farm:
        # FARM_FINGERPRINT is already an INT64: use it directly.
        return _row_hash_expr(dialect, expr, farm=True)
    pos, width = 1, HASH_SUM_HEXDIGITS
    if _is_zetasql(dialect):
        return f"CAST(CONCAT('0x', SUBSTR({_row_hash_expr(dialect, expr)}, {pos}, {width})) AS INT64)"
    if _is_postgres(dialect):
        return f"('x' || SUBSTR({_row_hash_expr(dialect, expr)}, {pos}, {width}))::bit(60)::bigint"
    return f"CAST(CONV(SUBSTR({_row_hash_expr(dialect, expr)}, {pos}, {width}), 16, 10) AS DECIMAL(38, 0))"


def _checksum_sum(dialect, expr, farm=False):
    """COALESCE(SUM(hash_int), 0) -- exact, empty-safe segment checksum."""
    if _is_mysql(dialect):
        # hash_int is already DECIMAL; SUM(DECIMAL) is exact in MySQL.
        return f"COALESCE(SUM({_hash_int(dialect, expr, farm)}), 0)"
    return f"COALESCE(SUM(CAST({_hash_int(dialect, expr, farm)} AS NUMERIC)), 0)"


def _bucket_expr(dialect, key_columns, num_buckets, farm=False, types=None):
    key_canon = _canonical(dialect, key_columns, types)
    return f"MOD(ABS({_hash_int(dialect, key_canon, farm)}), {int(num_buckets)})"


def _key_ref(dialect, key_column, binary_key=False):
    """First-key reference for ordering/range predicates.

    binary_key forces byte (code point) order on engines whose column
    collation is linguistic, matching Spanner/BigQuery/Doris ordering.
    """
    ident = quote_ident(dialect, key_column)
    if not binary_key:
        return ident
    if _is_postgres(dialect):
        return f'{ident} COLLATE "C"'
    if _is_mysql(dialect):
        return f"CONVERT({ident} USING utf8mb4) COLLATE utf8mb4_bin"
    return ident


def _range_predicate(dialect, key_column, start, end, end_inclusive, binary_key=False):
    """Half-open (or inclusive) range on the first key column.

    A None bound is open: the root range of a non-integer key is unbounded
    so no row can fall outside it under any collation.
    """
    key = _key_ref(dialect, key_column, binary_key)
    conds = []
    if start is not None:
        conds.append(f"{key} >= {sql_literal(start, dialect)}")
    if end is not None:
        end_op = "<=" if end_inclusive else "<"
        conds.append(f"{key} {end_op} {sql_literal(end, dialect)}")
    return " AND ".join(conds) or None


def _where(*conditions):
    """Join conditions with AND, each parenthesized.

    User filters may contain OR; bare concatenation lets SQL precedence
    widen the range predicate (`k >= a AND k < b OR x` admits every x row
    into every sibling segment).
    """
    conds = [f"({c})" for c in conditions if c]
    return ("WHERE " + " AND ".join(conds)) if conds else ""


def _bucket_in(dialect, key_columns, modulus, buckets, farm=False, types=None):
    bucket = _bucket_expr(dialect, key_columns, modulus, farm, types)
    return f"{bucket} IN ({', '.join(str(int(b)) for b in buckets)})"


def build_null_key_count_sql(dialect, table, key_column, filter_sql=None, as_of=None):
    """Count rows whose range key is NULL (invisible to every range)."""
    key = quote_ident(dialect, key_column)
    return f"SELECT COUNT(*) AS cnt FROM {_table_sql(dialect, table, as_of)} " + _where(
        f"{key} IS NULL", filter_sql
    )


def build_min_max_sql(dialect, table, key_column, filter_sql=None, as_of=None):
    key = quote_ident(dialect, key_column)
    return (
        f"SELECT MIN({key}) AS kmin, MAX({key}) AS kmax "
        f"FROM {_table_sql(dialect, table, as_of)} " + _where(filter_sql)
    )


def build_collation_probe_sql(dialect, table, key_column):
    """Effective collation of the first key column (PostgreSQL / MySQL)."""
    parts = table.split(".")
    name = _quote_string(dialect, parts[-1])
    column = _quote_string(dialect, key_column)
    if _is_postgres(dialect):
        schema = (
            _quote_string(dialect, parts[-2]) if len(parts) > 1 else "current_schema()"
        )
        return (
            "SELECT COALESCE(c.collation_name, (SELECT datcollate FROM pg_database "
            "WHERE datname = current_database())) AS coll "
            "FROM information_schema.columns c "
            f"WHERE c.table_schema = {schema} AND c.table_name = {name} "
            f"AND c.column_name = {column}"
        )
    schema = _quote_string(dialect, parts[-2]) if len(parts) > 1 else "DATABASE()"
    return (
        "SELECT COLLATION_NAME AS coll FROM information_schema.COLUMNS "
        f"WHERE TABLE_SCHEMA = {schema} AND TABLE_NAME = {name} "
        f"AND COLUMN_NAME = {column}"
    )


def is_binary_collation(dialect, collation):
    """True if `collation` orders strings by byte / code point."""
    if not collation:
        return False
    collation = str(collation)
    if _is_postgres(dialect):
        return collation in ("C", "POSIX", "ucs_basic") or collation.startswith(
            ("C.", "c.")
        )
    return collation == "binary" or collation.lower().endswith("_bin")


def build_count_sql(
    dialect,
    table,
    key_column,
    start,
    end,
    end_inclusive,
    filter_sql=None,
    binary_key=False,
    as_of=None,
):
    rng = _range_predicate(dialect, key_column, start, end, end_inclusive, binary_key)
    return f"SELECT COUNT(*) AS cnt FROM {_table_sql(dialect, table, as_of)} " + _where(
        rng, filter_sql
    )


def build_boundary_sample_sql(
    dialect,
    table,
    key_column,
    start,
    end,
    end_inclusive,
    offset,
    filter_sql=None,
    binary_key=False,
    as_of=None,
):
    """One boundary sample: the key at ordinal position `offset` (0-based).

    The sample is taken from WITHIN the range [start, end]. Sampling without
    the range predicate at recursion depth >= 1 applies the subrange's
    ordinal offsets to the whole table, yielding boundaries outside the
    subrange and overlapping sibling segments (double-counted totals).
    """
    key = quote_ident(dialect, key_column)
    order_key = _key_ref(dialect, key_column, binary_key)
    rng = _range_predicate(dialect, key_column, start, end, end_inclusive, binary_key)
    return (
        f"SELECT {key} AS b FROM {_table_sql(dialect, table, as_of)} "
        + _where(rng, filter_sql)
        + f" ORDER BY {order_key} LIMIT 1 OFFSET {int(offset)}"
    )


def build_columnar_boundaries_sql(
    dialect,
    table,
    key_column,
    start,
    end,
    end_inclusive,
    bisection_factor,
    filter_sql=None,
    farm=False,
    types=None,
    binary_key=False,
    as_of=None,
):
    """Approximate all columnar key-range boundaries from a fixed-rate sample.

    The deterministic hash predicate works for string and numeric keys. The
    window sorts only selected rows, avoiding full-table offsets and full-table
    window sorts under normal hash distributions. Boundaries affect work
    distribution only: applying every emitted boundary to both sides preserves
    ChunkHash equality semantics.
    """
    key = quote_ident(dialect, key_column)
    order_key = _key_ref(dialect, key_column, binary_key)
    rng = _range_predicate(dialect, key_column, start, end, end_inclusive, binary_key)
    sample_hash = _hash_int(dialect, _canonical(dialect, [key_column], types), farm)
    sample = f"MOD(ABS({sample_hash}), {consts.CHUNK_HASH_COLUMNAR_SAMPLE_MODULUS}) = 0"
    ranked = (
        f"SELECT {key} AS b, NTILE({int(bisection_factor)}) "
        f"OVER (ORDER BY {order_key}) AS seg FROM {_table_sql(dialect, table, as_of)} "
        + _where(rng, sample, filter_sql)
    )
    return (
        "SELECT MIN(b) AS b FROM ("
        + ranked
        + ") AS chunk_hash_boundaries WHERE seg > 1 GROUP BY seg ORDER BY seg"
    )


def build_keyset_checksum_sql(
    dialect,
    table,
    primary_keys,
    comparison_columns,
    start,
    end,
    end_inclusive,
    num_buckets,
    filter_sql=None,
    farm=False,
    types=None,
    binary_key=False,
    as_of=None,
    parent_modulus=None,
    parent_buckets=None,
):
    """Per-range bucket checksums.

    The row checksum hashes primary_keys + comparison_columns
    (_row_hash_columns): a key-only change must alter the checksum, not only
    the bucket number. Per-bucket counts ride the same query for the range
    total. With parent_modulus/parent_buckets only rows of those coarser
    buckets are read (hash-bucket refinement; num_buckets is a multiple of
    parent_modulus, so each fine bucket lies in exactly one parent bucket).
    """
    bucket = _bucket_expr(dialect, primary_keys, num_buckets, farm, types)
    ck = _checksum_sum(
        dialect,
        _canonical(dialect, _row_hash_columns(primary_keys, comparison_columns), types),
        farm,
    )
    rng = _range_predicate(
        dialect, primary_keys[0], start, end, end_inclusive, binary_key
    )
    parent = (
        _bucket_in(dialect, primary_keys, parent_modulus, parent_buckets, farm, types)
        if parent_buckets
        else None
    )
    return (
        f"SELECT {bucket} AS bucket, COUNT(*) AS cnt, {ck} AS checksum "
        f"FROM {_table_sql(dialect, table, as_of)} "
        + _where(rng, parent, filter_sql)
        + " GROUP BY 1"
    )


def build_group_by_checksum_sql(
    dialect,
    table,
    primary_keys,
    comparison_columns,
    start,
    end,
    end_inclusive,
    boundaries,
    num_buckets,
    filter_sql=None,
    farm=False,
    types=None,
    binary_key=False,
    as_of=None,
):
    """ONE query returning bucket checksums for all sub-segments at once.

    `boundaries` are interior split points b1..bk; sub-segment i (0-based) is
    [start,b1), [b1,b2), ..., [bk, end] -- matching the driver's subrange
    construction, with the final segment inheriting the parent's end
    inclusivity. Per-segment totals are summed from the returned bucket rows,
    so no separate count queries are issued.
    """
    key = _key_ref(dialect, primary_keys[0], binary_key)
    cases = " ".join(
        f"WHEN {key} < {sql_literal(b, dialect)} THEN {i}"
        for i, b in enumerate(boundaries)
    )
    seg_case = f"CASE {cases} ELSE {len(boundaries)} END"
    bucket = _bucket_expr(dialect, primary_keys, num_buckets, farm, types)
    ck = _checksum_sum(
        dialect,
        _canonical(dialect, _row_hash_columns(primary_keys, comparison_columns), types),
        farm,
    )
    rng = _range_predicate(
        dialect, primary_keys[0], start, end, end_inclusive, binary_key
    )
    return (
        f"SELECT {seg_case} AS seg, {bucket} AS bucket, COUNT(*) AS cnt, {ck} AS checksum "
        f"FROM {_table_sql(dialect, table, as_of)} "
        + _where(rng, filter_sql)
        + " GROUP BY 1, 2"
    )


def build_bucket_download_sql(
    dialect,
    table,
    primary_keys,
    comparison_columns,
    start,
    end,
    end_inclusive,
    num_buckets,
    buckets=None,
    filter_sql=None,
    farm=False,
    types=None,
    binary_key=False,
    as_of=None,
):
    """Download (keys, canonical key, row hash) rows, optionally for `buckets`.

    key_canon is the engine-independent canonical key text: downloads are
    joined on it, so key columns typed differently on each side (DATETIME vs
    TIMESTAMP, CHAR padding, DECIMAL scale) still match.
    """
    key_sel = ", ".join(quote_ident(dialect, k) for k in primary_keys)
    row_hash = _row_hash_expr(
        dialect,
        _canonical(dialect, _row_hash_columns(primary_keys, comparison_columns), types),
        farm,
    )
    key_canon = _canonical(dialect, primary_keys, types)
    conds = [
        _range_predicate(
            dialect, primary_keys[0], start, end, end_inclusive, binary_key
        )
    ]
    if buckets:
        conds.append(
            _bucket_in(dialect, primary_keys, num_buckets, buckets, farm, types)
        )
    return (
        f"SELECT {key_sel}, {key_canon} AS key_canon, {row_hash} AS row_hash "
        f"FROM {_table_sql(dialect, table, as_of)} " + _where(*conds, filter_sql)
    )


# --------------------------------------------------------------------------
# Executors
# --------------------------------------------------------------------------


def _norm_checksum(value):
    """Normalize a checksum value to a canonical string for comparison."""
    try:
        return str(Decimal(str(value)))
    except (InvalidOperation, ValueError):
        return str(value)


def _executor(client):
    """Build a Callable[[str], pandas.DataFrame] from an ibis client.

    Contract: the callable MUST return a pandas DataFrame. Phase-3 wiring may
    inject pre-adapted executors via run_chunk_hash_validation's optional
    parameters when a backend's raw_sql needs translation.
    """

    def _exec(sql):
        result = client.raw_sql(sql)
        if isinstance(result, pandas.DataFrame):
            return result
        raise exceptions.ValidationException(
            "ChunkHash executor must return a pandas DataFrame; got "
            f"{type(result).__name__}. Adapt the client's raw_sql."
        )

    return _exec


def _execute_via_sqlalchemy(engine, sql):
    """Run one read-only query against a SQLAlchemy engine, DataFrame out.

    The vendored SQL backends create engines with pool_pre_ping=True. That
    ping (dbapi.autocommit = True -> psycopg2 set_session) fails with
    "set_session cannot be used inside a transaction" on pooled connections
    returned by successive read queries -- observed deterministically (99 of
    100 checkouts) regardless of isolation options. Fresh DBAPI connections
    per call dodge the pool entirely; a ChunkHash run issues ~100 small
    read-only queries, so the per-call connect cost is irrelevant.

    Uses the engine's own connection factory (``pool._creator``) so
    creator-based engines -- e.g. the Cloud SQL Python Connector, whose URL
    carries no credentials -- keep working.
    """
    rows, columns = [], None
    creator = getattr(getattr(engine, "pool", None), "_creator", None)
    if creator is not None:
        raw = creator()
        try:
            cursor = raw.cursor()
            try:
                cursor.execute(sql)
                rows = cursor.fetchall()
                columns = [d[0] for d in (cursor.description or [])]
            finally:
                try:
                    cursor.close()
                except Exception:
                    pass
        finally:
            try:
                raw.close()
            except Exception:
                pass
        return pandas.DataFrame(rows, columns=columns or None)
    # Unexpected engine shape: fall back to the pooled path in AUTOCOMMIT.
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        res = conn.exec_driver_sql(sql)
        rows = list(res.fetchall())
        columns = list(res.keys())
    return pandas.DataFrame(rows, columns=columns)


def client_dataframe_executor(client, read_timestamp=None):
    """Build a DataFrame-returning executor for an ibis/DVT client.

    read_timestamp pins every Spanner query to one snapshot (ignored for
    other engines). Handles the backend families DVT uses:
    - results already materialized as a pandas DataFrame,
    - SQLAlchemy cursors (``fetchall``/``keys``) -- Postgres, MySQL, Cloud SQL,
    - Spanner ``StreamedResultSet`` (column metadata appears only after the
      stream starts being consumed),
    - BigQuery ``RowIterator`` (rows convert via ``dict``).
    """
    if _is_spanner_backend(client):
        return _spanner_executor(client, read_timestamp)

    def _exec(sql):
        engine = getattr(client, "con", None)
        creator = getattr(getattr(engine, "pool", None), "_creator", None)
        if creator is not None or hasattr(engine, "exec_driver_sql"):
            return _execute_via_sqlalchemy(engine, sql)
        res = client.raw_sql(sql)
        if isinstance(res, pandas.DataFrame):
            return res
        if res is None:
            raise exceptions.ValidationException(
                f"ChunkHash: client '{getattr(client, 'name', '?')}' returned "
                f"no result for: {sql[:80]}"
            )
        if hasattr(res, "fetchall"):
            rows = [tuple(row) for row in res.fetchall()]
            columns = None
            if hasattr(res, "keys"):
                try:
                    columns = list(res.keys())
                except Exception:
                    columns = None
            if columns is None and getattr(res, "description", None):
                columns = [column[0] for column in res.description]
            if columns is None and getattr(res, "cursor", None) is not None:
                columns = [column[0] for column in res.cursor.description]
            if columns is None:
                inner = getattr(res, "result", None)
                fields = getattr(inner, "fields", None) or getattr(res, "fields", None)
                if fields:
                    columns = [field.name for field in fields]
            try:
                res.close()
            except Exception:
                pass
            return pandas.DataFrame(rows, columns=columns)
        if hasattr(res, "fields"):
            rows = [tuple(row) for row in res]
            columns = [field.name for field in res.fields]
            return pandas.DataFrame(rows, columns=columns)
        try:
            return pandas.DataFrame([dict(row) for row in res])
        except (TypeError, ValueError):
            return pandas.DataFrame(list(res))

    return _exec


def _spanner_executor(client, read_timestamp=None):
    """Spanner executor on the backend's connected Database.

    Reuses the Database created at connect time (one per query would leak
    session pools). With read_timestamp every query reads the same
    consistent snapshot.
    """
    database = client.database_name

    def _exec(sql):
        kwargs = {"read_timestamp": read_timestamp} if read_timestamp else {}
        with database.snapshot(**kwargs) as snapshot:
            result = snapshot.execute_sql(sql)
            rows = [list(row) for row in result]
            fields = getattr(result, "fields", None) or []
            columns = [field.name for field in fields] or None
        return pandas.DataFrame(rows, columns=columns)

    return _exec


def _is_spanner_backend(client):
    database = getattr(client, "database_name", None)
    return getattr(client, "name", None) == "spanner" and hasattr(database, "snapshot")


class _Side(NamedTuple):
    """Everything needed to build and run one side's queries."""

    role: str
    dialect: str
    table: str
    exec: object
    filter_sql: object
    plan: _ExecutionPlan
    primary_keys: list
    comparison_columns: list
    types: object
    binary_key: bool
    as_of: object


class _RunState(object):
    def __init__(
        self,
        source_exec,
        target_exec,
        source_dialect,
        target_dialect,
        config,
        source_table,
        target_table,
        run_id,
        source_filter_sql,
        target_filter_sql,
        labels=None,
        pool=None,
        source_plan=_BOUNDARY_KEYSET_PLAN,
        target_plan=_BOUNDARY_KEYSET_PLAN,
        diff_file=None,
        source_binary_key=False,
        target_binary_key=False,
        as_of=None,
    ):
        self.config = config
        self.src = _Side(
            "source",
            source_dialect,
            source_table,
            source_exec,
            source_filter_sql,
            source_plan,
            config.primary_keys,
            config.comparison_columns,
            config.source_types,
            source_binary_key,
            as_of,
        )
        self.tgt = _Side(
            "target",
            target_dialect,
            target_table,
            target_exec,
            target_filter_sql,
            target_plan,
            config.target_primary_keys,
            config.target_comparison_columns,
            config.target_types,
            target_binary_key,
            as_of,
        )
        self.diff_file = diff_file
        self.farm = False
        self._level_stats = {}
        self.source_table = source_table
        self.target_table = target_table
        self.run_id = run_id
        self.labels = labels or []
        self.pool = pool
        self._lock = threading.Lock()
        self.start_time = datetime.datetime.now(datetime.timezone.utc)
        self.rows = []
        self.downloaded_rows = 0
        self.budget_exceeded = False
        self.any_failure = False

    # Backwards-compatible accessors.
    @property
    def source_exec(self):
        return self.src.exec

    @property
    def target_exec(self):
        return self.tgt.exec

    @property
    def source_dialect(self):
        return self.src.dialect

    @property
    def target_dialect(self):
        return self.tgt.dialect

    @property
    def source_plan(self):
        return self.src.plan

    @property
    def target_plan(self):
        return self.tgt.plan

    @property
    def source_filter_sql(self):
        return self.src.filter_sql

    @property
    def target_filter_sql(self):
        return self.tgt.filter_sql

    def write_diff(self, record):
        if self.diff_file is None:
            return
        line = json.dumps({"table": self.source_table, **record}, default=str)
        with self._lock:
            self.diff_file.write(line + "\n")


# Per-side SQL helpers -------------------------------------------------------


def _count_sql(side, start, end, end_inclusive):
    return build_count_sql(
        side.dialect,
        side.table,
        side.primary_keys[0],
        start,
        end,
        end_inclusive,
        side.filter_sql,
        binary_key=side.binary_key,
        as_of=side.as_of,
    )


def _keyset_sql(state, side, start, end, end_inclusive, modulus, parent=None):
    parent_modulus, parent_buckets = parent or (None, None)
    return build_keyset_checksum_sql(
        side.dialect,
        side.table,
        side.primary_keys,
        side.comparison_columns,
        start,
        end,
        end_inclusive,
        modulus,
        side.filter_sql,
        farm=state.farm,
        types=side.types,
        binary_key=side.binary_key,
        as_of=side.as_of,
        parent_modulus=parent_modulus,
        parent_buckets=parent_buckets,
    )


def _grouped_sql(state, side, start, end, end_inclusive, boundaries):
    return build_group_by_checksum_sql(
        side.dialect,
        side.table,
        side.primary_keys,
        side.comparison_columns,
        start,
        end,
        end_inclusive,
        boundaries,
        state.config.num_buckets,
        side.filter_sql,
        farm=state.farm,
        types=side.types,
        binary_key=side.binary_key,
        as_of=side.as_of,
    )


def _download_sql(state, side, start, end, end_inclusive, modulus, buckets):
    return build_bucket_download_sql(
        side.dialect,
        side.table,
        side.primary_keys,
        side.comparison_columns,
        start,
        end,
        end_inclusive,
        modulus,
        buckets=buckets,
        filter_sql=side.filter_sql,
        farm=state.farm,
        types=side.types,
        binary_key=side.binary_key,
        as_of=side.as_of,
    )


def _parse_bucket_map(df, seg_column=None):
    """DataFrame -> {seg: {bucket: (cnt, checksum_str)}} (or no seg level)."""

    def _rows(frame):
        for _, row in frame.iterrows():
            yield int(row["bucket"]), int(row["cnt"]), _norm_checksum(row["checksum"])

    if df is None or df.empty:
        return {}
    if seg_column and seg_column in df.columns:
        maps = {}
        for _, row in df.iterrows():
            maps.setdefault(int(row[seg_column]), {})[int(row["bucket"])] = (
                int(row["cnt"]),
                _norm_checksum(row["checksum"]),
            )
        return maps
    # Flat {bucket: (cnt, checksum)} -- consumers (count sums, comparisons,
    # mismatched-bucket selection) expect NO segment wrapper in this case.
    return {b: (c, k) for b, c, k in _rows(df)}


def _mismatched_buckets(src_map, tgt_map):
    all_buckets = set(src_map) | set(tgt_map)
    return sorted(b for b in all_buckets if src_map.get(b) != tgt_map.get(b))


def _bucket_rows(src_map, tgt_map, bucket):
    return src_map.get(bucket, (0, None))[0] + tgt_map.get(bucket, (0, None))[0]


def _row(
    run_id,
    source_table,
    target_table,
    chunk_start,
    chunk_end,
    source_rows,
    target_rows,
    difference_count,
    differing_keys,
    status,
):
    return {
        "run_id": run_id,
        "source_table_name": source_table,
        "target_table_name": target_table,
        "validation_type": VALIDATION_TYPE_CHUNK_HASH,
        "chunk_start": None if chunk_start is None else str(chunk_start),
        "chunk_end": None if chunk_end is None else str(chunk_end),
        "source_rows": source_rows,
        "target_rows": target_rows,
        "difference_count": difference_count,
        "differing_keys": differing_keys,
        "validation_status": status,
    }


def _state_row(state, start, end, src_count, tgt_count, diffs, sample, status):
    return _row(
        state.run_id,
        state.source_table,
        state.target_table,
        start,
        end,
        src_count,
        tgt_count,
        diffs,
        sample,
        status,
    )


def _sorted_records(records, primary_keys):
    return sorted(records, key=lambda r: tuple(str(r[k]) for k in primary_keys))


def _classify_downloads(
    source_df, target_df, primary_keys, emit=False, target_primary_keys=None
):
    """Outer-join downloaded (keys, row_hash) frames; classify differences.

    Frames are joined on key_canon (the engine-independent key text) when
    both carry it, else on the key columns. Keys duplicated within one side
    are reported as duplicate_in_source/duplicate_in_target: the checksum
    saw them, so they must never collapse into a silent equal join.

    With emit=True returns (total, sample, classified) where classified is
    the full per-key class list (no truncation) for streaming to a diff file.
    Keys are reported with the source column names.
    """
    target_primary_keys = list(target_primary_keys or primary_keys)
    empty_cols = primary_keys + ["row_hash"]
    if source_df is None or source_df.empty:
        source_df = pandas.DataFrame(columns=empty_cols)
    if target_df is None or target_df.empty:
        target_df = pandas.DataFrame(columns=target_primary_keys + ["row_hash"])
    if target_primary_keys != primary_keys:
        target_df = target_df.rename(
            columns=dict(zip(target_primary_keys, primary_keys))
        )

    use_canon = "key_canon" in source_df.columns and "key_canon" in target_df.columns
    if use_canon:
        join_on = ["key_canon"]
    else:
        join_on = list(primary_keys)
        datetime_keys = [
            key
            for key in primary_keys
            if pandas.api.types.is_datetime64_any_dtype(source_df[key])
            or pandas.api.types.is_datetime64_any_dtype(target_df[key])
        ]
        if datetime_keys:
            source_df = source_df.copy()
            target_df = target_df.copy()
            for key in datetime_keys:
                source_df[key] = pandas.to_datetime(source_df[key], utc=True)
                target_df[key] = pandas.to_datetime(target_df[key], utc=True)

    def _keys(frame):
        return frame[primary_keys].to_dict(orient="records")

    dup_source = _sorted_records(
        _keys(
            source_df[source_df.duplicated(join_on, keep="first")].drop_duplicates(
                join_on
            )
        ),
        primary_keys,
    )
    dup_target = _sorted_records(
        _keys(
            target_df[target_df.duplicated(join_on, keep="first")].drop_duplicates(
                join_on
            )
        ),
        primary_keys,
    )
    source_df = source_df.drop_duplicates(join_on, keep="first")
    target_df = target_df.drop_duplicates(join_on, keep="first")

    if use_canon:
        merged = source_df[["key_canon", "row_hash"]].merge(
            target_df[["key_canon", "row_hash"]],
            on="key_canon",
            how="outer",
            suffixes=("_source", "_target"),
            indicator=True,
        )
        src_idx = source_df.set_index("key_canon")
        tgt_idx = target_df.set_index("key_canon")

        def _keys_for(index, ids):
            return _keys(index.loc[list(ids)]) if len(ids) else []

        only_source = merged.loc[merged["_merge"] == "left_only", "key_canon"]
        only_target = merged.loc[merged["_merge"] == "right_only", "key_canon"]
        both = merged[merged["_merge"] == "both"]
        mismatch = both.loc[
            both["row_hash_source"].astype(str) != both["row_hash_target"].astype(str),
            "key_canon",
        ]
        keys_source = _keys_for(src_idx, only_source)
        keys_target = _keys_for(tgt_idx, only_target)
        keys_mismatch = _keys_for(src_idx, mismatch)
    else:
        merged = source_df.merge(
            target_df,
            on=primary_keys,
            how="outer",
            suffixes=("_source", "_target"),
            indicator=True,
        )
        both = merged[merged["_merge"] == "both"]
        keys_source = _keys(merged[merged["_merge"] == "left_only"])
        keys_target = _keys(merged[merged["_merge"] == "right_only"])
        keys_mismatch = _keys(
            both[
                both["row_hash_source"].astype(str)
                != both["row_hash_target"].astype(str)
            ]
        )

    keys_source = _sorted_records(keys_source, primary_keys)
    keys_target = _sorted_records(keys_target, primary_keys)
    keys_mismatch = _sorted_records(keys_mismatch, primary_keys)
    ordered = (
        [(DIFF_ONLY_IN_SOURCE, r) for r in keys_source]
        + [(DIFF_ONLY_IN_TARGET, r) for r in keys_target]
        + [(DIFF_MISMATCH, r) for r in keys_mismatch]
        + [(DIFF_DUPLICATE_IN_SOURCE, r) for r in dup_source]
        + [(DIFF_DUPLICATE_IN_TARGET, r) for r in dup_target]
    )
    sample = [r for _, r in ordered[:10]]
    total = len(ordered)
    if emit:
        classified = [{"class": c, "key": r} for c, r in ordered]
        return total, sample, classified
    return total, sample


def _reserve(state, est):
    """Atomically reserve `est` rows of the download budget.

    Returns False (and sets budget_exceeded) if the cap would be exceeded or
    has already tripped; otherwise reserves and returns True. Once tripped
    the budget stays tripped: no later leaf downloads anything, so the diff
    file's trailer is the only budget marker.
    """
    with state._lock:
        if state.budget_exceeded:
            return False
        if (
            state.config.max_diff_rows is not None
            and state.downloaded_rows + est > state.config.max_diff_rows
        ):
            state.budget_exceeded = True
            return False
        state.downloaded_rows += est
        return True


def _reconcile_download(state, reserved, actual):
    """Adjust the reserved download count down to what was actually fetched.

    Rows inserted between the checksum and the download can make actual
    exceed reserved; the counter is corrected and the overflow flagged so
    the summary reports fail rather than silently exceeding the cap.
    """
    with state._lock:
        state.downloaded_rows += actual - reserved
        if (
            state.config.max_diff_rows is not None
            and state.downloaded_rows > state.config.max_diff_rows
        ):
            state.budget_exceeded = True


def _download_and_diff(
    state, start, end, end_inclusive, src_map, tgt_map, buckets, modulus=None
):
    """Bucket-filtered download + local classification of one batch.

    Returns (total, sample, actual_downloaded).
    """
    modulus = modulus or state.config.num_buckets
    source_df = state.src.exec(
        _download_sql(state, state.src, start, end, end_inclusive, modulus, buckets)
    )
    target_df = state.tgt.exec(
        _download_sql(state, state.tgt, start, end, end_inclusive, modulus, buckets)
    )
    actual = int(len(source_df) + len(target_df))
    total, sample, classified = _classify_downloads(
        source_df,
        target_df,
        state.src.primary_keys,
        emit=True,
        target_primary_keys=state.tgt.primary_keys,
    )
    for record in classified:
        state.write_diff(record)
    return total, sample, actual


def _arithmetic_boundaries(start, end, end_inclusive, n):
    """Evenly spaced integer split points strictly inside (start, end]."""
    start, end = int(start), int(end)
    width = end - start + (1 if end_inclusive else 0)
    if width <= 1:
        return []
    upper_ok = (lambda b: b <= end) if end_inclusive else (lambda b: b < end)
    out = []
    for i in range(1, n):
        b = start + width * i // n
        if b > start and upper_ok(b) and (not out or b > out[-1]):
            out.append(b)
    return out


def _sample_boundaries(state, start, end, end_inclusive, count, side, parallel=False):
    """Boundary keys at even ordinals within the range (from one side).

    Columnar sources deterministically sample key hashes, then window only that
    sample. Row stores sample individual offsets, optionally in parallel at the
    top level.
    """
    cfg = state.config
    n = cfg.bisection_factor
    if count <= 0 or n <= 1:
        return []

    if side.plan.range_expansion == _STRATEGY_GROUP_BY:
        sql = build_columnar_boundaries_sql(
            side.dialect,
            side.table,
            side.primary_keys[0],
            start,
            end,
            end_inclusive,
            n,
            filter_sql=side.filter_sql,
            farm=state.farm,
            types=side.types,
            binary_key=side.binary_key,
            as_of=side.as_of,
        )
        df = side.exec(sql)
        values = [] if df is None or df.empty else df.iloc[:, 0].tolist()
    else:
        offsets = [count * i // n for i in range(1, n) if 0 < count * i // n < count]

        def _sample(offset):
            sql = build_boundary_sample_sql(
                side.dialect,
                side.table,
                side.primary_keys[0],
                start,
                end,
                end_inclusive,
                offset,
                filter_sql=side.filter_sql,
                binary_key=side.binary_key,
                as_of=side.as_of,
            )
            df = side.exec(sql)
            if df is not None and not df.empty:
                value = df.iloc[0, 0]
                if value is not None and str(value) != str(start):
                    return value
            return None

        if parallel and state.pool is not None:
            values = list(state.pool.map(_sample, offsets))
        else:
            values = [_sample(offset) for offset in offsets]

    # Deduplicate while preserving order (sparse keys may repeat samples).
    seen, unique = set(), []
    for b in values:
        if b is None or (start is not None and str(b) == str(start)):
            continue
        key = str(b)
        if key not in seen:
            seen.add(key)
            unique.append(b)
    return unique


def _resolve_subrange(state, sub_start, sub_end, sub_inc, sub_src, sub_tgt, depth):
    """Resolve one subrange (which may recurse). Returns a list of rows."""
    cfg = state.config
    sub_src_count = sum(c for c, _ in sub_src.values())
    sub_tgt_count = sum(c for c, _ in sub_tgt.values())
    if sub_src == sub_tgt:
        return [
            _state_row(
                state,
                sub_start,
                sub_end,
                sub_src_count,
                sub_tgt_count,
                0,
                [],
                consts.VALIDATION_STATUS_SUCCESS,
            )
        ]
    if (
        max(sub_src_count, sub_tgt_count) > cfg.bisection_threshold
        and depth + 1 <= cfg.max_depth
        and not state.budget_exceeded
    ):
        return _process_range(
            state,
            sub_start,
            sub_end,
            sub_inc,
            depth + 1,
            src_count=sub_src_count,
            tgt_count=sub_tgt_count,
        )
    # Small enough, or the depth cap is reached: the leaf refines by key
    # hash and downloads in bounded batches.
    return [
        _finish_leaf(
            state,
            sub_start,
            sub_end,
            sub_inc,
            sub_src_count,
            sub_tgt_count,
            sub_src,
            sub_tgt,
        )
    ]


def _progress(state, depth, src_count, tgt_count):
    with state._lock:
        state._level_stats[depth] = state._level_stats.get(depth, 0) + 1
        logging.info(
            "ChunkHash level=%d segments_seen=%d downloaded_rows=%d",
            depth,
            state._level_stats[depth],
            state.downloaded_rows,
        )


def _process_range(
    state, start, end, end_inclusive, depth, src_count=None, tgt_count=None
):
    """Resolve a range into result rows (may recurse). Returns a list of rows.

    With parallel execution enabled (state.pool and depth == 0), boundary
    sampling and subrange resolution are dispatched to the pool. Workers never
    re-enter the pool, so recursion stays serial and there is no
    oversubscription. Results are always joined in submission order, so
    output is deterministic regardless of parallelism.

    src_count/tgt_count carry the parent's per-segment totals from its bucket
    maps; when provided, the per-range COUNT(*) queries are skipped entirely.
    """
    cfg = state.config
    parallel = state.pool is not None and depth == 0

    if src_count is None:
        src_count = int(
            state.src.exec(_count_sql(state.src, start, end, end_inclusive)).iloc[0, 0]
        )
    if tgt_count is None:
        tgt_count = int(
            state.tgt.exec(_count_sql(state.tgt, start, end, end_inclusive)).iloc[0, 0]
        )

    if src_count == 0 and tgt_count == 0:
        return [
            _state_row(state, start, end, 0, 0, 0, [], consts.VALIDATION_STATUS_SUCCESS)
        ]

    _progress(state, depth, src_count, tgt_count)
    if cfg.integer_keys:
        # reladiff parity: integer keys split arithmetically, zero queries.
        boundaries = _arithmetic_boundaries(
            start, end, end_inclusive, cfg.bisection_factor
        )
    else:
        # A grouped-boundary side samples key hashes and windows only that
        # bounded sample; keyset sides sample offsets. Prefer the cheaper.
        if state.src.plan.range_expansion == _STRATEGY_GROUP_BY:
            sample_side = state.src
        elif state.tgt.plan.range_expansion == _STRATEGY_GROUP_BY:
            sample_side = state.tgt
        else:
            sample_side = state.src if src_count >= tgt_count else state.tgt
        boundaries = _sample_boundaries(
            state,
            start,
            end,
            end_inclusive,
            max(src_count, tgt_count),
            sample_side,
            parallel=parallel,
        )
    if not boundaries:
        # The range cannot be cut further (one key value, or every sample
        # collapsed): the leaf refines by key hash instead.
        src_map = _parse_bucket_map(
            state.src.exec(
                _keyset_sql(
                    state, state.src, start, end, end_inclusive, cfg.num_buckets
                )
            )
        )
        tgt_map = _parse_bucket_map(
            state.tgt.exec(
                _keyset_sql(
                    state, state.tgt, start, end, end_inclusive, cfg.num_buckets
                )
            )
        )
        return [
            _finish_leaf(
                state, start, end, end_inclusive, src_count, tgt_count, src_map, tgt_map
            )
        ]

    # Subranges: [start,b1), [b1,b2), ..., [bk, end]; the final one inherits
    # the parent's end inclusivity.
    edges = [start] + boundaries
    subranges = [(edges[i], edges[i + 1], False) for i in range(len(edges) - 1)]
    subranges.append((boundaries[-1], end, end_inclusive))

    # Unified grouped expansion: ONE query per side for all sub-segments.
    def _maps_for(side):
        seg_maps = _parse_bucket_map(
            side.exec(_grouped_sql(state, side, start, end, end_inclusive, boundaries)),
            seg_column="seg",
        )
        return [seg_maps.get(i, {}) for i in range(len(subranges))]

    src_maps = _maps_for(state.src)
    tgt_maps = _maps_for(state.tgt)

    work = [
        (sub_start, sub_end, sub_inc, sub_src, sub_tgt)
        for (sub_start, sub_end, sub_inc), sub_src, sub_tgt in zip(
            subranges, src_maps, tgt_maps
        )
    ]
    rows = []
    if parallel:
        futures = [
            state.pool.submit(_resolve_subrange, state, *item, depth) for item in work
        ]
        for future in futures:
            rows.extend(future.result())
        return rows
    for item in work:
        rows.extend(_resolve_subrange(state, *item, depth))
    return rows


def _refine_buckets(state, start, end, end_inclusive, src_map, tgt_map):
    """Narrow mismatched hash buckets until a download batch is small.

    Each step multiplies the modulus by the bisection factor and re-checksums
    only rows of the mismatched buckets. This bounds memory when a key range
    cannot be cut further (hot first-key value, low-cardinality first key,
    max_depth reached). Stops when the expected download fits the threshold,
    when refinement stops paying off (dense differences: every row must be
    downloaded anyway), or at the modulus / IN-list limits.

    Returns (modulus, mismatched_buckets, src_map, tgt_map).
    """
    cfg = state.config
    modulus = cfg.num_buckets
    buckets = _mismatched_buckets(src_map, tgt_map)
    est = sum(_bucket_rows(src_map, tgt_map, b) for b in buckets)
    factor = cfg.bisection_factor
    while (
        buckets
        and est > cfg.bisection_threshold
        and len(buckets) <= _MAX_IN_LIST
        and modulus * factor <= _MAX_REFINE_MODULUS
        and not state.budget_exceeded
    ):
        fine = modulus * factor
        parent = (modulus, buckets)
        new_src = _parse_bucket_map(
            state.src.exec(
                _keyset_sql(state, state.src, start, end, end_inclusive, fine, parent)
            )
        )
        new_tgt = _parse_bucket_map(
            state.tgt.exec(
                _keyset_sql(state, state.tgt, start, end, end_inclusive, fine, parent)
            )
        )
        new_buckets = _mismatched_buckets(new_src, new_tgt)
        new_est = sum(_bucket_rows(new_src, new_tgt, b) for b in new_buckets)
        logging.info(
            "ChunkHash hash refinement: modulus=%d mismatched_buckets=%d rows=%d",
            fine,
            len(new_buckets),
            new_est,
        )
        modulus, src_map, tgt_map = fine, new_src, new_tgt
        stalled = new_est * 2 > est
        buckets, est = new_buckets, new_est
        if stalled:
            break
    return modulus, buckets, src_map, tgt_map


def _download_batches(buckets, src_map, tgt_map, threshold):
    """Group buckets into batches of at most ~threshold rows each."""
    batches, batch, rows = [], [], 0
    for b in buckets:
        n = _bucket_rows(src_map, tgt_map, b)
        if batch and (rows + n > threshold or len(batch) >= _MAX_IN_LIST):
            batches.append((batch, rows))
            batch, rows = [], 0
        batch.append(b)
        rows += n
    if batch:
        batches.append((batch, rows))
    return batches


def _finish_leaf(
    state, start, end, end_inclusive, src_count, tgt_count, src_map, tgt_map
):
    """Refine, download mismatched buckets in batches, classify; one row.

    A leaf whose checksums differ but where no difference is classified
    (rows changed between queries, or a hash-sum collision) FAILS with an
    'unclassified' diff record: a checksum mismatch is never a success.
    """
    if src_map == tgt_map:
        return _state_row(
            state,
            start,
            end,
            src_count,
            tgt_count,
            0,
            [],
            consts.VALIDATION_STATUS_SUCCESS,
        )
    modulus, buckets, fine_src, fine_tgt = _refine_buckets(
        state, start, end, end_inclusive, src_map, tgt_map
    )
    total, sample = 0, []
    for batch, est in _download_batches(
        buckets, fine_src, fine_tgt, state.config.bisection_threshold
    ):
        if not _reserve(state, est):
            state.any_failure = True
            return _state_row(
                state,
                start,
                end,
                src_count,
                tgt_count,
                total if total else None,
                sample,
                DIFF_BUDGET_EXCEEDED,  # normalized to fail in the result frame
            )
        found, batch_sample, actual = _download_and_diff(
            state, start, end, end_inclusive, fine_src, fine_tgt, batch, modulus
        )
        _reconcile_download(state, est, actual)
        total += found
        sample = (sample + batch_sample)[:10]
    state.any_failure = True
    if total == 0:
        logging.warning(
            "ChunkHash range [%s, %s] has differing checksums but no "
            "classifiable row difference (data changed during the run?)",
            start,
            end,
        )
        state.write_diff(
            {
                "class": DIFF_UNCLASSIFIED,
                "range": {"start": start, "end": end, "end_inclusive": end_inclusive},
            }
        )
    return _state_row(
        state,
        start,
        end,
        src_count,
        tgt_count,
        total,
        sample,
        consts.VALIDATION_STATUS_FAIL,
    )


def _assemble_result_dataframe(state):
    """Emit DVT's standard result schema (mirrors SchemaValidation's layout).

    ChunkHash-specific detail (chunk ranges, differing keys) rides along as
    extra trailing columns; the standard block keeps every existing result
    handler and results table working unmodified.
    """
    rows = state.rows
    n = len(rows)
    end_time = datetime.datetime.now(datetime.timezone.utc)
    df = pandas.DataFrame(
        {
            consts.SOURCE_COLUMN_NAME: ["hash_sum"] * n,
            consts.TARGET_COLUMN_NAME: ["hash_sum"] * n,
            # Aggregate values are strings in DVT's result schema.
            consts.SOURCE_AGG_VALUE: [str(r["source_rows"]) for r in rows],
            consts.TARGET_AGG_VALUE: [str(r["target_rows"]) for r in rows],
            consts.VALIDATION_STATUS: [r["validation_status"] for r in rows],
        }
    )
    df.insert(loc=0, column=consts.CONFIG_RUN_ID, value=state.run_id)
    df.insert(loc=1, column=consts.VALIDATION_NAME, value="ChunkHash")
    df.insert(loc=2, column=consts.VALIDATION_TYPE, value="ChunkHash")
    df.insert(loc=3, column=consts.CONFIG_LABELS, value=[state.labels] * n)
    df.insert(loc=4, column=consts.CONFIG_START_TIME, value=state.start_time)
    df.insert(loc=5, column=consts.CONFIG_END_TIME, value=end_time)
    df.insert(loc=6, column=consts.SOURCE_TABLE_NAME, value=state.source_table)
    df.insert(loc=7, column=consts.TARGET_TABLE_NAME, value=state.target_table)
    df.insert(loc=10, column=consts.AGGREGATION_TYPE, value="ChunkHash")
    df.insert(
        loc=14,
        column=consts.CONFIG_PRIMARY_KEYS,
        value=[json.dumps(state.config.primary_keys)] * n,
    )
    df.insert(loc=15, column=consts.NUM_RANDOM_ROWS, value=None)
    df.insert(loc=16, column=consts.GROUP_BY_COLUMNS, value=None)
    df.insert(
        loc=17,
        column=consts.VALIDATION_DIFFERENCE,
        value=pandas.array([r["difference_count"] for r in rows], dtype="Int64"),
    )
    df.insert(loc=18, column=consts.VALIDATION_PCT_THRESHOLD, value=None)
    # budget_exceeded rows carry real findings; map to DVT's standard fail
    # status so --filter-status and result handlers see them.
    status_out = [
        (
            consts.VALIDATION_STATUS_FAIL
            if r["validation_status"] == DIFF_BUDGET_EXCEEDED
            else r["validation_status"]
        )
        for r in rows
    ]
    df[consts.VALIDATION_STATUS] = status_out
    df["chunk_start"] = [r["chunk_start"] for r in rows]
    df["chunk_end"] = [r["chunk_end"] for r in rows]
    df["differing_keys"] = [r["differing_keys"] for r in rows]
    return df


def _probe_binary_key(exec_, dialect, table, key_column):
    """Does this PostgreSQL/MySQL side need an explicit binary key collation?"""
    try:
        df = exec_(build_collation_probe_sql(dialect, table, key_column))
        collation = None if df is None or df.empty else df.iloc[0, 0]
    except Exception as e:  # noqa: BLE001 - fall back to the safe choice
        logging.info("ChunkHash collation probe failed (%s); forcing binary order", e)
        return True
    if is_binary_collation(dialect, collation):
        return False
    logging.warning(
        "ChunkHash: key column %s.%s uses collation %r; range queries compare it "
        "in binary order to match the other side, which bypasses an index with "
        "that collation. A binary-collated index on the key avoids full scans.",
        table,
        key_column,
        collation,
    )
    return True


def _needs_binary_probe(client, config, role):
    if config.key_category(role) != TYPE_STRING:
        return False
    dialect = getattr(client, "name", "")
    if _is_postgres(dialect):
        return True
    # Doris compares strings by bytes regardless of declared collation.
    return _is_mysql(dialect) and (
        _source_type_for_client(client) != consts.SOURCE_TYPE_DORIS
    )


_CLOUD_SQL_SOURCE_TYPES = frozenset(
    {consts.SOURCE_TYPE_CLOUDSQL_POSTGRES, consts.SOURCE_TYPE_CLOUDSQL_MYSQL}
)


def run_chunk_hash_validation(
    source_client,
    target_client,
    config,
    run_id,
    source_table,
    target_table,
    source_filter_sql=None,
    target_filter_sql=None,
    source_executor=None,
    target_executor=None,
    labels=None,
    diff_file=None,
    snapshot_time=None,
):
    """Run a ChunkHash validation; returns the result as a pandas DataFrame.

    Executors default to the clients' raw_sql and MUST return pandas
    DataFrames. snapshot_time pins BigQuery reads (FOR SYSTEM_TIME AS OF);
    Spanner pinning is applied by the executor (client_dataframe_executor's
    read_timestamp). When diff_file is given, its last line is a trailer:
    {"class": "complete"} or {"class": "budget_exceeded"}.
    """
    for role, client in (("source", source_client), ("target", target_client)):
        if _source_type_for_client(client) in _CLOUD_SQL_SOURCE_TYPES:
            raise exceptions.ValidationException(
                f"ChunkHash validation does not support the {role} Cloud SQL "
                "connection (ADR-0003 scope). Use row validation."
            )
    preflight(source_client, target_client, config)
    source_exec = source_executor or _executor(source_client)
    target_exec = target_executor or _executor(target_client)
    pool = None
    if config.max_parallelism > 1:
        pool = ThreadPoolExecutor(max_workers=config.max_parallelism)
    source_dialect = getattr(source_client, "name", "")
    target_dialect = getattr(target_client, "name", "")
    as_of = None
    if snapshot_time is not None:
        as_of = snapshot_time.astimezone(datetime.timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S.%f+00:00"
        )
        for role, dialect in (("source", source_dialect), ("target", target_dialect)):
            if dialect not in _GOOGLE_PAIR_BACKENDS:
                logging.warning(
                    "ChunkHash: %s (%s) reads cannot be pinned to a snapshot; "
                    "concurrent writes there may appear as differences.",
                    role,
                    dialect,
                )
    source_binary_key = _needs_binary_probe(
        source_client, config, "source"
    ) and _probe_binary_key(
        source_exec, source_dialect, source_table, config.primary_keys[0]
    )
    target_binary_key = _needs_binary_probe(
        target_client, config, "target"
    ) and _probe_binary_key(
        target_exec, target_dialect, target_table, config.target_primary_keys[0]
    )
    state = _RunState(
        source_exec,
        target_exec,
        source_dialect,
        target_dialect,
        config,
        source_table,
        target_table,
        run_id,
        source_filter_sql,
        target_filter_sql,
        labels=labels,
        pool=pool,
        source_plan=_execution_plan_for_client(source_client),
        target_plan=_execution_plan_for_client(target_client),
        diff_file=diff_file,
        source_binary_key=source_binary_key,
        target_binary_key=target_binary_key,
        as_of=as_of,
    )
    # FARM_FINGERPRINT only when BOTH sides are Google dialects; digests are
    # engine-native and comparable only Google-to-Google.
    state.farm = (
        source_dialect in _GOOGLE_PAIR_BACKENDS
        and target_dialect in _GOOGLE_PAIR_BACKENDS
    )

    # NULL range keys are invisible to every range predicate; rows with a
    # NULL first key would be silently skipped, so reject them.
    for side in (state.src, state.tgt):
        null_key_sql = build_null_key_count_sql(
            side.dialect, side.table, side.primary_keys[0], side.filter_sql, side.as_of
        )
        null_keys = int(side.exec(null_key_sql).iloc[0, 0])
        if null_keys:
            raise exceptions.ValidationException(
                f"ChunkHash found {null_keys} rows on the {side.role} table where "
                f"primary key '{side.primary_keys[0]}' is NULL. NULL key rows cannot "
                "be range-partitioned; clean them or choose a non-nullable key."
            )

    def _run(lo, hi):
        if pool is not None:
            # DVT's own executor pattern: a with block that shuts the pool
            # down (wait=True) on exit.
            with pool:
                return _process_range(state, lo, hi, True, 0)
        return _process_range(state, lo, hi, True, 0)

    if config.integer_keys:
        # Integer keys: the union of both sides' [min, max] (reladiff's
        # disjoint-range pass) drives arithmetic splits. Numeric order is the
        # same on every engine.
        extents = []
        for side in (state.src, state.tgt):
            mm = side.exec(
                build_min_max_sql(
                    side.dialect,
                    side.table,
                    side.primary_keys[0],
                    side.filter_sql,
                    side.as_of,
                )
            )
            if not mm.empty:
                extents.extend(v for v in mm.iloc[0, :2] if not _missing(v))
        if not extents:
            state.rows.append(
                _state_row(
                    state, None, None, 0, 0, 0, [], consts.VALIDATION_STATUS_SUCCESS
                )
            )
        else:
            state.rows.extend(
                _run(min(int(v) for v in extents), max(int(v) for v in extents))
            )
    else:
        # Unbounded root: no row can fall outside it under any collation.
        state.rows.extend(_run(None, None))

    # Summary row: aggregates of the terminal chunk rows.
    def _nonneg(values):
        return sum(v for v in values if v is not None and v >= 0)

    src_total = _nonneg(r["source_rows"] for r in state.rows)
    tgt_total = _nonneg(r["target_rows"] for r in state.rows)
    diff_total = _nonneg(r["difference_count"] for r in state.rows)
    status = (
        consts.VALIDATION_STATUS_FAIL
        if state.budget_exceeded or state.any_failure or diff_total > 0
        else consts.VALIDATION_STATUS_SUCCESS
    )
    state.rows.append(
        _state_row(state, None, None, src_total, tgt_total, diff_total, [], status)
    )
    state.write_diff(
        {
            "class": DIFF_BUDGET_EXCEEDED if state.budget_exceeded else DIFF_COMPLETE,
            "differences": diff_total,
        }
    )

    logging.info(
        "ChunkHash validation finished: status=%s chunks=%d downloaded_rows=%d",
        status,
        max(len(state.rows) - 1, 0),
        state.downloaded_rows,
    )
    return _assemble_result_dataframe(state)


def _missing(v):
    # Backends may surface empty aggregates as NaN rather than None.
    return v is None or (not isinstance(v, str) and pandas.isna(v))


# --------------------------------------------------------------------------
# Diff file handling
# --------------------------------------------------------------------------

_DIFF_PATHS_IN_USE = set()
_DIFF_PATHS_LOCK = threading.Lock()


def resolve_diff_path(path, table_name):
    """Substitute {table} in a diff file path (one file per table)."""
    if not path:
        return path
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in table_name)
    return path.replace("{table}", safe)


class DiffFileWriter(object):
    """Write a diff file atomically: <path>.partial, renamed on success.

    A run that crashes leaves only the .partial file, so a consumer never
    reads an incomplete diff as final. Two runs in one process may not
    target the same path (concurrent config runs, multi-table runs without
    {table} in the path).
    """

    def __init__(self, path):
        self.path = path
        self.partial_path = path + ".partial"
        self._file = None

    def __enter__(self):
        with _DIFF_PATHS_LOCK:
            if self.path in _DIFF_PATHS_IN_USE:
                raise exceptions.ValidationException(
                    f"ChunkHash diff file {self.path} is already being written by "
                    "another validation; put {table} in --emit-diff-file."
                )
            _DIFF_PATHS_IN_USE.add(self.path)
        try:
            self._file = open(self.partial_path, "w", encoding="utf-8")
        except Exception:
            with _DIFF_PATHS_LOCK:
                _DIFF_PATHS_IN_USE.discard(self.path)
            raise
        return self._file

    def __exit__(self, exc_type, exc_value, exc_traceback):
        try:
            self._file.close()
            if exc_type is None:
                os.replace(self.partial_path, self.path)
            else:
                logging.error(
                    "ChunkHash run failed; incomplete diff left at %s",
                    self.partial_path,
                )
        finally:
            with _DIFF_PATHS_LOCK:
                _DIFF_PATHS_IN_USE.discard(self.path)
        return False
