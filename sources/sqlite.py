"""SqliteSource: read indexable text from a SQLite file another program owns.

Same contract as PostgresSource, one TableSpec per query, and the same
row-to-record code (sources.postgres.row_record), so a row means the same
document whichever database it came from. Only the connection differs.

The file belongs to its writer. This source never writes to it and never
renames or moves it: the connection is opened read-only (`mode=ro` plus
`PRAGMA query_only`), for the length of one scan, and the file is expected
to sit outside every filesystem source's root (mount it read-only).

A file that cannot be read raises from scan(). The indexing flow then leaves
this source's documents untouched for the run, which is what is wanted when
the writer is restarting: a database in WAL mode cannot be opened read-only
while its writer is not connected, and "no rows" would be read as "every
document was deleted".
"""

import sqlite3
from pathlib import Path
from typing import Iterator
from urllib.parse import quote

from core.config import resolve_env_reference
from extractors import ExtractionResult
from sources.base import SourceRecord
from sources.postgres import TableSpec, cached_extract, row_record

BUSY_SECONDS = 10


class SqliteSource:
    def __init__(self, name: str, path: str, tables: list[TableSpec]):
        self.name = name
        resolved = resolve_env_reference(path)
        if not resolved:
            raise ValueError(f"path not set for sqlite source '{name}'")
        for spec in tables:
            if spec.text_normalizer:
                raise ValueError(
                    f"sqlite source '{name}' does not support text_normalizer "
                    f"({spec.text_normalizer!r})"
                )
        self._path = Path(resolved)
        self._tables = tables

    def _connect(self) -> sqlite3.Connection:
        if not self._path.is_file():
            raise FileNotFoundError(f"sqlite source '{self.name}': no file at {self._path}")
        conn = sqlite3.connect(
            f"file:{quote(str(self._path))}?mode=ro", uri=True, timeout=BUSY_SECONDS
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn

    def scan(self) -> Iterator[SourceRecord]:
        conn = self._connect()
        try:
            for spec in self._tables:
                # One read transaction per table: every row of a query comes
                # from the same moment, however the writer carries on.
                conn.execute("BEGIN")
                try:
                    for row in conn.execute(spec.query):
                        record = row_record(spec, dict(row))
                        if record is not None:
                            yield record
                finally:
                    conn.execute("ROLLBACK")
        finally:
            conn.close()

    def extract(self, record: SourceRecord) -> ExtractionResult:
        return cached_extract(record)

    def close(self) -> None:
        # Nothing is held between scans.
        return None
