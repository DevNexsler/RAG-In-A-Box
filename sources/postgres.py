"""PostgresSource: read indexable text from PostgreSQL tables.

Each TableSpec declares one SELECT query, the column holding the text,
the column to use as mtime, and a natural-key template. The source opens
one connection lazily and reuses it for the lifetime of the instance.
Each scan() uses a server-side cursor to stream rows so large tables
don't OOM, and yields a SourceRecord per row.
"""

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from core.config import resolve_env_reference
from sources.base import SourceRecord
from sources.text_normalization import build_text_normalizer, normalize_source_text
from extractors import ExtractionResult


@dataclass
class TableSpec:
    source_type: str            # "pg_message", "pg_transcript", ...
    query: str                  # SELECT with all columns referenced below
    id_template: str            # Python .format() template, e.g. "{source}/{source_message_id}"
    text_column: str
    """Result-set column name for the indexable text.

    If the source column has a different name than you want in metadata,
    alias it in the query. Example:

        query = "SELECT m.body AS _text FROM messages m"
        text_column = "_text"

    The convention "_text" signals that the column is a query-time alias,
    not a real table column, and the value is also cached on
    SourceRecord.metadata for zero-I/O extract.
    """
    mtime_column: str
    """Column holding the timestamptz used for incremental diffing.

    Must be a TIMESTAMP or TIMESTAMPTZ column (not DATE — plain DATE
    objects lack a .timestamp() method and will raise AttributeError).
    Comm-Data-Store's messages/transcripts both have updated_at
    TIMESTAMPTZ columns (added in migration 004).

    A SQLite source (sources/sqlite.py) has no timestamp type: there the
    column holds Unix seconds (INTEGER/REAL) or ISO-8601 text.
    """
    metadata_columns: list[str] = field(default_factory=list)
    """List of column names to include verbatim in SourceRecord.metadata.

    Reserved keys (do not include):
        _text  — overwritten internally with the cached text column value
    """
    text_normalizer: str | None = None
    """Optional named normalizer applied before hashing and extraction."""


def row_mtime(value) -> float:
    """The mtime column as Unix seconds: a timestamp (postgres), a number of
    Unix seconds or ISO-8601 text (sqlite). Empty or NULL is 0.0."""
    if not value:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return datetime.fromisoformat(value).timestamp()
    return value.timestamp()


def row_record(spec: TableSpec, row, text_normalizer=None) -> SourceRecord | None:
    """One result row as a SourceRecord, or None when its text is not to be
    indexed. Shared by every SQL-backed source (postgres, sqlite), so a row
    means the same document whichever database it was read from."""
    doc_id = spec.id_template.format(**row)
    text = row.get(spec.text_column) or ""
    change_hash_salts: list[str] = []
    normalized = normalize_source_text(spec.source_type, text)
    if not normalized.should_index:
        return None
    text = normalized.text
    if normalized.change_hash_salt:
        change_hash_salts.append(normalized.change_hash_salt)
    if text_normalizer is not None:
        normalized = text_normalizer.normalize(text, row)
        if not normalized.should_index:
            return None
        text = normalized.text
        if normalized.change_hash_salt:
            change_hash_salts.append(normalized.change_hash_salt)
    mtime = row_mtime(row[spec.mtime_column])
    metadata = {c: row[c] for c in spec.metadata_columns if c in row}
    metadata["_text"] = text  # cache for zero-IO extract
    # Content hash for churn-proof change detection: the text is already in
    # hand, so hashing is free. The indexer compares this instead of mtime, so
    # an upstream job bumping updated_at without changing the body never
    # re-indexes.
    hash_input = text
    if change_hash_salts:
        hash_input = f"{'|'.join(change_hash_salts)}\0{text}"
    change_hash = hashlib.blake2b(
        hash_input.encode("utf-8"), digest_size=16
    ).hexdigest()
    return SourceRecord(
        doc_id=doc_id,
        source_type=spec.source_type,
        natural_key=doc_id,
        mtime=mtime,
        size=len(text.encode("utf-8")),
        metadata=metadata,
        change_hash=change_hash,
    )


def cached_extract(record: SourceRecord) -> ExtractionResult:
    """The text row_record cached on the record: no second read of the database."""
    text = record.metadata.get("_text", "")
    frontmatter = {k: v for k, v in record.metadata.items() if k != "_text"}
    return ExtractionResult.from_text(text, frontmatter=frontmatter)


# Satisfies the Source protocol from sources.base structurally — no explicit
# inheritance needed. Runtime isinstance checks against Source() work because
# the protocol is @runtime_checkable.
class PostgresSource:
    def __init__(self, name: str, dsn: str, tables: list[TableSpec]):
        self.name = name
        resolved = resolve_env_reference(dsn)
        if dsn and not resolved:
            raise ValueError(
                f"DSN env var {dsn[2:-1]!r} not set for postgres source '{name}'"
            )
        self._dsn = resolved
        self._tables = tables
        self._conn: psycopg.Connection | None = None

    def _get_conn(self) -> psycopg.Connection:
        # Reconnect if we don't have a connection, if it's closed, or if a
        # prior scan left it in an INERROR transaction state (e.g. a failed
        # SQL statement). INERROR connections silently reject new commands
        # with "current transaction is aborted" — the only clean recovery
        # is to close and reopen.
        from psycopg.pq import TransactionStatus
        stale = (
            self._conn is None
            or self._conn.closed
            or self._conn.pgconn.transaction_status == TransactionStatus.INERROR
        )
        if stale:
            if self._conn is not None and not self._conn.closed:
                try:
                    self._conn.close()
                except Exception:
                    pass
            self._conn = psycopg.connect(self._dsn, row_factory=dict_row)
        return self._conn

    def scan(self) -> Iterator[SourceRecord]:
        conn = self._get_conn()
        for spec in self._tables:
            # One transaction per table, ended as soon as its cursor is
            # drained (or the caller abandons the scan). The connection is
            # not autocommit and outlives the scan, so an implicit
            # transaction would otherwise sit idle holding ACCESS SHARE on
            # the scanned tables for the rest of the run, blocking DDL on
            # the source database (#3653).
            with conn.transaction():
                text_normalizer = build_text_normalizer(spec.text_normalizer, conn)
                # Server-side cursor for streaming; named cursors stream in
                # batches of itersize rather than fetching everything.
                with conn.cursor(name=f"scan_{self.name}_{spec.source_type}") as cur:
                    cur.itersize = 500
                    cur.execute(spec.query)
                    for row in cur:
                        record = row_record(spec, row, text_normalizer)
                        if record is not None:
                            yield record

    def extract(self, record: SourceRecord) -> ExtractionResult:
        # Text was cached by scan() — no second round-trip needed.
        return cached_extract(record)

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
        self._conn = None
