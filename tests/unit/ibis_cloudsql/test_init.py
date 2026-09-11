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

"""Unit tests for the Cloud SQL backends in third_party/ibis/ibis_cloudsql."""

from unittest import mock

import pytest
import sqlalchemy as sa

from third_party.ibis.ibis_cloudsql import mysql, postgres


@pytest.mark.parametrize(
    ("module", "backend_class", "name"),
    [
        (postgres, postgres.CloudSQLPostgresBackend, "postgres"),
        (mysql, mysql.CloudSQLMySQLBackend, "mysql"),
    ],
)
# sa.inspect() would open a connection through the Cloud SQL Connector.
@mock.patch("sqlalchemy.inspect")
@mock.patch("third_party.ibis.ibis_cloudsql._connector.get_connector")
def test_do_connect(mock_get_connector, mock_inspect, module, backend_class, name):
    """The backend shares the engine's Ibis name and sets the session time zone to UTC."""
    backend = backend_class()
    backend.do_connect(instance_connection_name="p:r:i", user="u", database="db")

    assert backend.name == name
    assert sa.event.contains(backend.con, "connect", module._set_session_time_zone_utc)
    backend.con.dispose()


def test_postgres_set_session_time_zone_utc():
    """pg8000 cursors are not context managers, the SET runs in autocommit mode."""
    dbapi_connection = mock.Mock(spec=["autocommit", "cursor"])
    dbapi_connection.autocommit = False
    cursor = dbapi_connection.cursor.return_value

    def _execute(sql):
        assert dbapi_connection.autocommit is True

    cursor.execute.side_effect = _execute

    postgres._set_session_time_zone_utc(dbapi_connection, None)

    cursor.execute.assert_called_once_with("SET TIMEZONE = UTC")
    cursor.close.assert_called_once()
    assert dbapi_connection.autocommit is False


def test_mysql_set_session_time_zone_utc():
    dbapi_connection = mock.MagicMock()
    cursor = dbapi_connection.cursor.return_value.__enter__.return_value

    mysql._set_session_time_zone_utc(dbapi_connection, None)

    cursor.execute.assert_called_once_with("SET @@session.time_zone = 'UTC'")
