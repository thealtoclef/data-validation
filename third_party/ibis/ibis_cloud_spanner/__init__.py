# Copyright 2023 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from typing import Any, Mapping, Optional, Tuple

from google.api_core import client_options
import ibis.expr.schema as sch
import ibis.expr.types as ir
from google.cloud import spanner
from google.cloud.spanner_v1 import param_types
from ibis.backends.base.sql import BaseSQLBackend

from third_party.ibis.ibis_cloud_spanner.datatypes import (
    dtype_from_spanner_field,
    schema_from_spanner,
)
from third_party.ibis.ibis_cloud_spanner.compiler import SpannerCompiler
from third_party.ibis.ibis_cloud_spanner.client import SpannerCursor
from third_party.ibis.ibis_cloud_spanner.to_pandas import pandas_df
from third_party.ibis.ibis_cloud_spanner.to_pyarrow import (
    DEFAULT_CHUNK_SIZE,
    record_batches_from_result,
)

SPANNER_DIALECT_QUERY = (
    "SELECT option_value FROM information_schema.database_options"
    " WHERE option_name = 'database_dialect'"
)
SPANNER_DIALECT_POSTGRESQL = "POSTGRESQL"
# The table's Spanner type metadata has no nullability, so NOT NULL columns come from here.
# Spanner resolves table names case insensitively but information_schema stores them as
# created, so the name is compared in lower case.
SPANNER_NOT_NULL_COLUMNS_QUERY = (
    "SELECT column_name FROM information_schema.columns"
    " WHERE table_schema = '' AND LOWER(table_name) = LOWER(@table_name)"
    " AND is_nullable = 'NO'"
)
# Spanner lists a table's primary key in information_schema.index_columns as an index of
# type PRIMARY_KEY. Views and tables declared with PRIMARY KEY () return no rows.
# Only the default schema is checked because DVT table naming cannot express named schemas.
SPANNER_PRIMARY_KEY_COLUMNS_QUERY = (
    "SELECT column_name FROM information_schema.index_columns"
    " WHERE table_schema = '' AND LOWER(table_name) = LOWER(@table_name)"
    " AND index_type = 'PRIMARY_KEY'"
    " ORDER BY ordinal_position"
)
# Tables and views in the default schema. SPANNER_STATE is NULL for views so it is only
# used to exclude base tables that are still being created. This query is used rather than
# Database.list_tables() because that excludes views and calls the Admin API to get the
# database dialect.
SPANNER_LIST_TABLES_QUERY = (
    "SELECT table_name FROM information_schema.tables"
    " WHERE table_schema = ''"
    " AND ((table_type = 'BASE TABLE' AND spanner_state = 'COMMITTED')"
    " OR table_type = 'VIEW')"
    " ORDER BY table_name"
)
SPANNER_LIST_BASE_TABLES_QUERY = (
    "SELECT table_name FROM information_schema.tables"
    " WHERE table_schema = ''"
    " AND table_type = 'BASE TABLE' AND spanner_state = 'COMMITTED'"
    " ORDER BY table_name"
)

# Data Boost only runs root-partitionable queries: the root of the plan must be a distributed
# union. These SQL shapes put an operator above the distributed union so they are never sent
# to Data Boost, they use the default snapshot path instead:
#   - GROUP BY and aggregate functions (column validation).
#   - Window functions, e.g. the ROW_NUMBER() OVER (ORDER BY ...) query from generate-partitions.
#   - ORDER BY, LIMIT, DISTINCT and TABLESAMPLE. The Spanner compiler renders limit() as
#     TABLESAMPLE RESERVOIR (n ROWS), e.g. the random-row primary key query, which would sample
#     n rows per partition rather than n rows in total.
# Any ORDER BY makes the SQL ineligible, not only a root-level one. DVT row validation SQL has no
# ORDER BY (the PyArrow combiner joins source and target on the primary keys, so row order is
# not needed), so ordinary row validation scans stay eligible. This errs on the side of the
# default path, a false match only means Data Boost is not used.
_DATABOOST_INELIGIBLE_SQL_RE = re.compile(
    r"\bgroup\s+by\b|\border\s+by\b|\bover\s*\(|\blimit\b|\bdistinct\b|\btablesample\b"
    r"|\b(count|sum|avg|min|max|bit_xor|stddev|var_samp|var_pop|"
    r"approx_count_distinct)\s*\(",
    re.IGNORECASE,
)


def _is_databoost_eligible_sql(sql: str) -> bool:
    """Return True if compiled SQL may be run as a Data Boost partitioned query."""
    return not _DATABOOST_INELIGIBLE_SQL_RE.search(sql)


class Backend(BaseSQLBackend):
    name = "spanner"
    compiler = SpannerCompiler

    def do_connect(
        self,
        instance_id: str,
        database_id: str = None,
        project_id: str = None,
        credentials=None,
        api_endpoint: str = None,
        use_databoost: bool = False,
    ) -> None:

        options = None
        if api_endpoint:
            options = client_options.ClientOptions(api_endpoint=api_endpoint)

        self.client = spanner.Client(
            project=project_id, credentials=credentials, client_options=options
        )
        self.instance = self.client.instance(instance_id)
        self.database_name = self.instance.database(database_id)
        (
            self.data_instance,
            self.dataset,
        ) = parse_instance_and_dataset(instance_id, database_id)
        # When True, eligible SQL (see _is_databoost_eligible_sql) runs through Spanner
        # Data Boost as a partitioned query. Requires spanner.databases.useDataBoost IAM.
        # Coerce string forms ("false","0","no"...) from CLI/YAML to real bool.
        if isinstance(use_databoost, str):
            use_databoost = use_databoost.strip().lower() in ("true", "1", "yes", "on")
        self.use_databoost = bool(use_databoost)
        self._check_database_dialect()

    def _check_database_dialect(self) -> None:
        """Raise a clear exception if the database is not a GoogleSQL dialect database.

        The Spanner backend generates GoogleSQL, it does not support PostgreSQL dialect databases.

        The dialect is read with a data query rather than Database.database_dialect because
        that property calls Database.reload() which makes two Admin API calls (GetDatabaseDdl
        and GetDatabase). Those calls consume Admin API quota and require extra permissions.
        The query below is valid in both GoogleSQL and PostgreSQL dialects.
        """
        with self.database_name.snapshot() as snapshot:
            rows = list(snapshot.execute_sql(SPANNER_DIALECT_QUERY))
        dialect = rows[0][0] if rows else None
        if dialect == SPANNER_DIALECT_POSTGRESQL:
            raise NotImplementedError(
                f"Spanner database {self.database_name.database_id} uses the PostgreSQL dialect "
                "which is not supported, only GoogleSQL dialect databases are supported"
            )

    def _parse_instance_and_dataset(self, dataset):
        if not dataset and not self.dataset:
            raise ValueError("Unable to determine Cloud Spanner dataset.")
        instance, dataset = parse_instance_and_dataset(
            self.data_instance, (dataset or self.dataset)
        )
        return instance, dataset

    @property
    def instance_id(self):
        return self.data_instance

    @property
    def version(self):
        return spanner.__version__

    @property
    def dataset_id(self):
        return self.dataset

    def table(self, name, database=None):
        t = super().table(name, database=database)
        return t

    def _get_schema_using_query(self, query):
        db = self.instance.database(self.dataset_id)

        with db.snapshot() as snapshot:
            result = snapshot.execute_sql(query)

            # Materialize data for one row so result.fields gets populated
            data = []
            for row in result:
                data.append(row)
                break

            fields = {
                col.name: dtype_from_spanner_field(col.type_) for col in result.fields
            }
        return sch.Schema(fields)

    def _get_table_schema(self, qualified_name):
        table = qualified_name
        database = self.database_name
        assert database is not None, "database is None"
        return self.get_schema(table, database=dataset)

    @property
    def current_database(self) -> str:
        return self.database_name

    def list_databases(self, like=None):
        databases = self.instance.list_databases()
        list_db = []
        for row in databases:
            list_db.append((row.name).rsplit("/", 1)[1])
        return list_db

    def _list_tables_using_query(
        self, query: str, like: Optional[str] = None, database: Optional[str] = None
    ) -> list:
        """Return table names from an information_schema query, optionally filtered by like.

        Args:
            query: The query to run, it must return table names in the first column.
            like: Optional regex, only names that match from the start are returned.
            database: The Spanner database id to query, defaults to the connected database.
                find-tables passes each name from list_databases() which are database ids.
        """
        # Reuse the Database created at connect time when possible. Database objects own a
        # session pool and a multiplexed session (with a maintenance thread), creating one
        # per call adds a CreateSession RPC and a lingering thread.
        db = (
            self.database_name
            if not database or database == self.database_name.database_id
            else self.instance.database(database)
        )
        with db.snapshot() as snapshot:
            tables = [row[0] for row in snapshot.execute_sql(query)]

        if like:
            tables = [
                table_name
                for table_name in tables
                if re.match(like, table_name) is not None
            ]
        return tables

    def list_tables(self, like=None, database=None):
        """Return a list of tables and views in the default schema."""
        return self._list_tables_using_query(
            SPANNER_LIST_TABLES_QUERY, like=like, database=database
        )

    def dvt_list_tables(self, like=None, database=None):
        """Return a list of tables in the default schema, views are not included."""
        return self._list_tables_using_query(
            SPANNER_LIST_BASE_TABLES_QUERY, like=like, database=database
        )

    def exists_table(self, name, database=None):

        if database is None:
            database = self.dataset_id

        db_value = self.instance.database(database)
        result = db_value.table(name).exists()
        return result

    def get_schema(self, table_id, database=None):
        if database is None:
            database = self.dataset_id
        db_value = self.instance.database(database)
        spanner_table = db_value.table(table_id)
        schema = schema_from_spanner(spanner_table.schema)
        with db_value.snapshot() as snapshot:
            not_null = {
                row[0]
                for row in snapshot.execute_sql(
                    SPANNER_NOT_NULL_COLUMNS_QUERY,
                    params={"table_name": table_id},
                    param_types={"table_name": param_types.STRING},
                )
            }
        return sch.Schema(
            {
                name: dtype.copy(nullable=False) if name in not_null else dtype
                for name, dtype in schema.items()
            }
        )

    def execute(
        self,
        expr: ir.Expr,
        params: Mapping[ir.Scalar, Any] = None,
        limit: str = "default",
        **kwargs: Any,
    ):
        # Overwrite the execute() method to use Spanner to_pandas
        kwargs.pop("timecontext", None)
        query_ast = self.compiler.to_ast_ensure_limit(expr, limit, params=params)
        sql = query_ast.compile()
        self._log(sql)

        self._register_in_memory_tables(expr)

        if self._use_databoost_for(sql):
            return pandas_df.to_pandas_databoost(
                self.database_name, sql, query_parameters=None
            )
        with self.database_name.snapshot() as snapshot:
            return pandas_df.to_pandas(snapshot, sql, query_parameters=None)

    def _use_databoost_for(self, sql: str) -> bool:
        """Return True if sql must run through Data Boost.

        No fallback: when this returns True, Data Boost errors (e.g. missing IAM) propagate.
        """
        return getattr(self, "use_databoost", False) and _is_databoost_eligible_sql(sql)

    def _databoost_record_batches(self, sql: str, chunk_size: int):
        """Run sql as a Data Boost partitioned query and return (schema, batches).

        The schema is None if no partition returned field metadata.
        """
        # Reuse the Database created at connect time, see to_pyarrow_batches().
        batch_snapshot = self.database_name.batch_snapshot()
        try:
            schema = None
            batches = []
            for partition in batch_snapshot.generate_query_batches(
                sql, data_boost_enabled=True
            ):
                partition_schema, partition_batches = record_batches_from_result(
                    batch_snapshot.process(partition), chunk_size=chunk_size
                )
                # Every partition has the same fields, empty ones may have no metadata.
                if schema is None:
                    schema = partition_schema
                batches.extend(partition_batches)
        finally:
            batch_snapshot.close()
        return schema, batches

    def to_pyarrow_batches(
        self,
        expr: ir.Expr,
        *,
        params: Mapping[ir.Scalar, Any] = None,
        limit: str = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        **kwargs: Any,
    ):
        """Execute expression and return a RecordBatchReader of the results.

        Overrides the generic SQL backend version which needs a DB-API cursor with
        fetchmany(). Column types come from the Spanner result's field types rather than
        being inferred by PyArrow, see to_pyarrow.py. All batches are built inside the
        snapshot because Spanner results are streamed lazily and must be read while the
        snapshot is open. DVT's to_pyarrow() reads every batch anyway.
        """
        pa = self._import_pyarrow()
        table_expr = expr.as_table()
        query_ast = self.compiler.to_ast_ensure_limit(table_expr, limit, params=params)
        sql = query_ast.compile()
        self._log(sql)

        self._register_in_memory_tables(expr)

        if self._use_databoost_for(sql):
            schema, batches = self._databoost_record_batches(sql, chunk_size)
        else:
            # Reuse the Database created at connect time. Database objects own a session pool
            # and a multiplexed session (with a maintenance thread), creating one per query
            # leaks both.
            with self.database_name.snapshot() as snapshot:
                schema, batches = record_batches_from_result(
                    snapshot.execute_sql(sql), chunk_size=chunk_size
                )

        if schema is None:
            schema = table_expr.schema().to_pyarrow()
        return pa.ipc.RecordBatchReader.from_batches(schema, batches)

    def _execute(self, stmt, results=True, query_parameters=None):
        if self._use_databoost_for(stmt):
            return pandas_df.to_pandas_databoost(
                self.database_name, stmt, query_parameters
            )
        with self.database_name.snapshot() as snapshot:
            return pandas_df.to_pandas(snapshot, stmt, query_parameters)

    def raw_sql(self, query: str, results=False, params=None):
        # Resolve from the CURRENT dataset (set_database may have changed it);
        # the cached handle would keep querying the originally connected db.
        db = self.instance.database(self.dataset_id)
        with db.snapshot() as snapshot:
            # StreamedResultSet is valid only for this snapshot. Materialize
            # before releasing it so repeated ChunkHash queries do not retain
            # Spanner sessions and sockets.
            result = snapshot.execute_sql(query)
            rows = list(result)
            description = [(field.name,) for field in result.fields]
        return SpannerCursor(rows, description)

    def database(self, name=None):
        if name is None and self.dataset is None:
            raise ValueError(
                "Unable to determine Cloud Spanner dataset. Call "
                "client.database('my_dataset') or set_database('my_dataset') "
                "to assign your client a dataset."
            )
        return self.database_class(name or self.dataset, self)

    def set_database(self, name):
        self.data_instance, self.dataset = self._parse_instance_and_dataset(name)

    def dataset(self, database):
        spanner_client = spanner.Client()
        instance = spanner_client.instance(self.data_instance)
        database = instance.database(database)

    def exists_database(self, name):
        return self.instance.database(name).exists()

    def create_table():
        pass

    def create_view():
        pass

    def drop_table():
        pass

    def drop_view():
        pass

    def fetch_from_cursor():
        pass

    def list_primary_key_columns(self, database: Optional[str], table: str) -> list:
        """Return a list of primary key column names in key order.

        Uses a data query rather than the Admin API to avoid Admin API quota and extra permissions.
        Interleaved child tables return their full key, including inherited parent key columns.

        Args:
            database: Unused. A Spanner connection is scoped to a single database and DVT
                runs all table, schema and query calls against the connected database, the
                schema part of a table name is not a Spanner database id.
            table: The table name, matched case insensitively.

        Returns:
            A list of column names, [] for views and tables declared with PRIMARY KEY ().
        """
        with self.database_name.snapshot() as snapshot:
            return [
                row[0]
                for row in snapshot.execute_sql(
                    SPANNER_PRIMARY_KEY_COLUMNS_QUERY,
                    params={"table_name": table},
                    param_types={"table_name": param_types.STRING},
                )
            ]

    def dvt_tuple_in_supported(self) -> bool:
        """Return True if backend client supports native SQL tuple/struct IN expressions."""
        return True


def parse_instance_and_dataset(
    instance: str, dataset: Optional[str] = None
) -> Tuple[str, str, Optional[str]]:

    data_instance = instance
    dataset = dataset

    return data_instance, dataset
