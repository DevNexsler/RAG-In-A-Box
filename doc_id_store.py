"""Persistent document ID registry backed by SQLite.

Each document gets a unique 5-character base-62 ID embedded in its filename
as an @XXXXX@ suffix (e.g., recipe@00001@.md). IDs survive file moves across
different memory systems.

Counter-based generation ensures sequential, collision-free IDs.

Includes an append-only audit log table for tracking every lifecycle event
(registered, moved, deleted, collision, rename_failed, migrated) so that
changes are traceable and recoverable.
"""

import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

# Base-62 charset: digits, lowercase, uppercase
_BASE62 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_BASE = len(_BASE62)  # 62
_ID_LEN = 5           # 62^5 = 916,132,832 unique IDs

_ID_PATTERN = re.compile(r"@([0-9a-zA-Z]{5})@")


def _int_to_base62(n: int) -> str:
    """Encode non-negative integer as zero-padded 5-char base-62 string."""
    if n < 0:
        raise ValueError(f"Cannot encode negative integer: {n}")
    chars = []
    for _ in range(_ID_LEN):
        chars.append(_BASE62[n % _BASE])
        n //= _BASE
    return "".join(reversed(chars))


def _base62_to_int(s: str) -> int:
    """Decode a base-62 string back to an integer."""
    n = 0
    for ch in s:
        idx = _BASE62.index(ch)
        n = n * _BASE + idx
    return n


def extract_id_from_filename(filename: str) -> str | None:
    """Extract the @XXXXX@ doc ID from a filename, or None if absent.

    >>> extract_id_from_filename("recipe@00001@.md")
    '00001'
    >>> extract_id_from_filename("recipe.md") is None
    True
    """
    m = _ID_PATTERN.search(filename)
    return m.group(1) if m else None


def strip_id_from_filename(filename: str) -> str:
    """Remove the @XXXXX@ doc ID from a filename, returning the clean name.

    >>> strip_id_from_filename("recipe@00001@.md")
    'recipe.md'
    >>> strip_id_from_filename("recipe.md")
    'recipe.md'
    """
    return _ID_PATTERN.sub("", filename)


def inject_id_into_filename(filename: str, doc_id: str) -> str:
    """Insert @XXXXX@ before the file extension (or at end if no extension).

    >>> inject_id_into_filename("recipe.md", "00001")
    'recipe@00001@.md'
    >>> inject_id_into_filename("README", "0000a")
    'README@0000a@'
    """
    p = Path(filename)
    # Handle compound extensions like .tar.gz — only split on the last suffix
    stem = p.stem
    ext = p.suffix  # e.g. ".md", ".pdf", ""
    return f"{stem}@{doc_id}@{ext}"


#: ``dedupe_status`` of a row whose bytes are known never to produce an index
#: row (no text extracted, unreadable/encrypted, quarantined, corrupt). Such a
#: row must not win a canonical election: duplicates elected against it can
#: never resolve to content, so the whole cohort's content ends up in no row at
#: all and the duplicates' downstream callbacks have no payload to carry
#: (#2097). A cohort whose members are all unindexable is the honest, explicit
#: form of "intentionally empty" — it holds no canonical pointer to resolve.
DEDUPE_STATUS_UNINDEXABLE = "unindexable"


def _cohort_key(size_bytes: int, content_hash: bytes, hash_algo: str) -> str:
    """Stable identifier for one exact-content cohort.

    A cohort is defined by the identity its members share, so the identity is
    the key: members come and go, but the same bytes always name the same
    cohort — including after a reset dissolves and re-election re-forms it.
    """
    return f"{hash_algo}:{size_bytes}:{content_hash.hex()}"


class StrandedCohortError(ValueError):
    """An exact-hash identity change would strand a canonical's duplicate cohort.

    Raised when a canonical row's content identity is asked to move to a new
    hash while other rows still reference it as their canonical (an in-place
    edit, or a forged identity claim). Callers can dissolve the stale cohort
    (``reset_exact_hash_cohort``) and retry the identity operation.
    """


def document_origin(db_path: str | Path, doc_id: str) -> dict[str, str] | None:
    """The depositor recorded for ``doc_id``, read without opening the registry for writing.

    For callers on the indexing path: a reader in WAL mode waits on no writer,
    and nothing here creates or migrates a table.
    """
    candidates = [doc_id] + ([doc_id.split("::", 1)[-1]] if "::" in doc_id else [])
    connection = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        for candidate in candidates:
            row = connection.execute(
                "SELECT system, ref FROM document_origins WHERE doc_id = ?", (candidate,)
            ).fetchone()
            if row is not None:
                return {"system": row[0], "ref": row[1]}
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
    finally:
        connection.close()
    return None


class DocIDStore:
    """SQLite-backed persistent document ID registry.

    Stores a monotonic counter and a mapping from 5-char base-62 IDs to
    vault-relative file paths.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        # check_same_thread=False + an internal lock lets worker threads in
        # the indexer call register/delete concurrently. All writes are still
        # serialized under self._lock so SQLite never sees cross-thread use.
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        import threading as _threading
        self._lock = _threading.RLock()
        # Serialize equal-content decisions through the later LanceDB upsert.
        # The registry transaction alone ends before extraction/storage, so a
        # second worker could otherwise observe a canonical that does not exist
        # in LanceDB yet. Fixed stripes bound memory while unrelated hashes keep
        # processing concurrently.
        self._content_hash_locks = tuple(_threading.RLock() for _ in range(64))
        self._init_schema()

    def content_hash_lock(self, content_hash: bytes):
        """Return the in-process lock stripe for one exact-content hash."""
        stripe = int.from_bytes(content_hash[:8], "big", signed=False)
        return self._content_hash_locks[stripe % len(self._content_hash_locks)]

    # Event types for the audit log
    REGISTERED = "registered"        # new file got an ID assigned
    MOVED = "moved"                  # file moved, rel_path updated
    DELETED = "deleted"              # file removed from vault
    COLLISION = "collision"          # duplicate ID detected, re-assigned
    RETOKENIZED = "retokenized"      # rejected claim replaced by a fresh ID
    RENAME_FAILED = "rename_failed"  # OS refused the rename
    MIGRATED = "migrated"            # legacy path-based ID migrated

    def _init_schema(self) -> None:
        c = self._conn
        c.execute("""
            CREATE TABLE IF NOT EXISTS doc_registry (
                doc_id         TEXT PRIMARY KEY,
                rel_path       TEXT NOT NULL,
                created        REAL NOT NULL,
                source_name    TEXT NOT NULL DEFAULT 'documents',
                size_bytes     INTEGER,
                content_hash   BLOB,
                hash_algo      TEXT,
                dedupe_status  TEXT NOT NULL DEFAULT 'canonical',
                canonical_doc_id TEXT,
                archive_path   TEXT,
                duplicate_reason TEXT,
                duplicate_of_doc_id TEXT,
                first_seen_at  REAL,
                last_seen_at   REAL
            )
        """)
        existing_columns = {
            row[1] for row in c.execute("PRAGMA table_info(doc_registry)").fetchall()
        }
        for column_sql, column_name in (
            ("ALTER TABLE doc_registry ADD COLUMN source_name TEXT NOT NULL DEFAULT 'documents'", "source_name"),
            ("ALTER TABLE doc_registry ADD COLUMN size_bytes INTEGER", "size_bytes"),
            ("ALTER TABLE doc_registry ADD COLUMN content_hash BLOB", "content_hash"),
            ("ALTER TABLE doc_registry ADD COLUMN hash_algo TEXT", "hash_algo"),
            ("ALTER TABLE doc_registry ADD COLUMN dedupe_status TEXT NOT NULL DEFAULT 'canonical'", "dedupe_status"),
            ("ALTER TABLE doc_registry ADD COLUMN canonical_doc_id TEXT", "canonical_doc_id"),
            ("ALTER TABLE doc_registry ADD COLUMN archive_path TEXT", "archive_path"),
            ("ALTER TABLE doc_registry ADD COLUMN duplicate_reason TEXT", "duplicate_reason"),
            ("ALTER TABLE doc_registry ADD COLUMN duplicate_of_doc_id TEXT", "duplicate_of_doc_id"),
            ("ALTER TABLE doc_registry ADD COLUMN first_seen_at REAL", "first_seen_at"),
            ("ALTER TABLE doc_registry ADD COLUMN last_seen_at REAL", "last_seen_at"),
        ):
            if column_name not in existing_columns:
                c.execute(column_sql)
        c.execute("""
            CREATE TABLE IF NOT EXISTS counter (
                id    INTEGER PRIMARY KEY CHECK (id = 1),
                value INTEGER NOT NULL DEFAULT 0
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                rowid    INTEGER PRIMARY KEY AUTOINCREMENT,
                ts       REAL    NOT NULL,
                event    TEXT    NOT NULL,
                doc_id   TEXT    NOT NULL,
                rel_path TEXT    NOT NULL DEFAULT '',
                old_path TEXT    NOT NULL DEFAULT '',
                detail   TEXT    NOT NULL DEFAULT ''
            )
        """)
        # Retired IDs: deleted IDs that must never be reused.
        # When a file is deleted its ID goes here so that copy-pasted files
        # carrying a stale @XXXXX@ suffix get assigned a fresh ID instead
        # of silently inheriting a dead document's identity.
        c.execute("""
            CREATE TABLE IF NOT EXISTS retired_ids (
                doc_id       TEXT PRIMARY KEY,
                retired_at   REAL NOT NULL,
                last_path    TEXT NOT NULL DEFAULT ''
            )
        """)
        # State an exact-content cohort was last dissolved at, one row per
        # member. It bounds absence-triggered resets: re-electing the same
        # members over the same bytes cannot change the outcome, so the reset
        # must not repeat once per retry cycle forever (#1258).
        # Keyed by doc_id — a document belongs to one cohort at a time, so the
        # table holds at most one row per registry row and dies with it.
        c.execute("""
            CREATE TABLE IF NOT EXISTS dedupe_cohort_resets (
                doc_id     TEXT PRIMARY KEY,
                cohort_key TEXT NOT NULL,
                reset_at   REAL NOT NULL
            )
        """)
        # Who deposited a document and what it is in their system. Recorded at
        # acceptance, so a depositor can be told about its own documents by
        # the identity it already holds instead of by a path.
        c.execute("""
            CREATE TABLE IF NOT EXISTS document_origins (
                doc_id      TEXT PRIMARY KEY,
                system      TEXT NOT NULL,
                ref         TEXT NOT NULL,
                recorded_at REAL NOT NULL
            )
        """)
        c.execute(
            "CREATE INDEX IF NOT EXISTS idx_dedupe_cohort_resets_key "
            "ON dedupe_cohort_resets(cohort_key)"
        )
        c.execute(
            "CREATE INDEX IF NOT EXISTS idx_doc_registry_size_hash "
            "ON doc_registry(size_bytes, content_hash)"
        )
        # lookup_id is on the per-file scan path (deposit-owned files resolve
        # by path every sweep); without this index each lookup is a full scan.
        c.execute(
            "CREATE INDEX IF NOT EXISTS idx_doc_registry_rel_path "
            "ON doc_registry(rel_path)"
        )
        c.execute(
            "UPDATE doc_registry SET first_seen_at = created "
            "WHERE first_seen_at IS NULL"
        )
        # Seed counter if not present
        c.execute("INSERT OR IGNORE INTO counter (id, value) VALUES (1, 0)")
        c.commit()

    def next_id(self) -> str:
        """Atomically increment counter and return the next base-62 5-char ID.

        Skips IDs that already name a document (adopted from filenames during
        a registry rebuild) or that were retired: the counter must never
        re-mint an ID that a different file already carries.
        """
        with self._lock:
            c = self._conn
            while True:
                c.execute("UPDATE counter SET value = value + 1 WHERE id = 1")
                row = c.execute("SELECT value FROM counter WHERE id = 1").fetchone()
                candidate = _int_to_base62(row[0])
                taken = c.execute(
                    "SELECT 1 FROM doc_registry WHERE doc_id = ? "
                    "UNION ALL SELECT 1 FROM retired_ids WHERE doc_id = ? LIMIT 1",
                    (candidate, candidate),
                ).fetchone()
                if taken is None:
                    c.commit()
                    return candidate

    def register(
        self,
        doc_id: str,
        rel_path: str,
        *,
        event: str = "",
        detail: str = "",
        source_name: str | None = None,
    ) -> None:
        """Insert or update a doc_id → rel_path mapping.

        If *event* is provided it is written to the audit log. Otherwise a
        ``registered`` event is logged automatically for new entries, and a
        ``moved`` event for path changes.

        Args:
            source_name: Which Source this doc_id belongs to. Defaults to None,
                meaning "do not touch source_name on conflict — preserve any
                existing value, or insert 'documents' for new rows." Pass an
                explicit string when the caller owns the namespace for this row
                (e.g. FilesystemSource always passes its own name).
        """
        with self._lock:
            ts = time.time()
            old_path = ""
            if not event:
                existing = self._conn.execute(
                    "SELECT rel_path FROM doc_registry WHERE doc_id = ?", (doc_id,)
                ).fetchone()
                if existing is None:
                    event = self.REGISTERED
                elif existing[0] != rel_path:
                    event = self.MOVED
                    old_path = existing[0]
                # else: unchanged — no audit entry needed

            c = self._conn
            # Every sweep re-registers every scanned record, almost all of them
            # unchanged. The WHERE on each upsert leaves an unchanged row
            # unwritten, so its commit writes nothing; without it each call
            # rewrote the row and committed a WAL frame (~0.6 GB of disk writes
            # per sweep on a 131k-row registry).
            if source_name is None:
                # Caller didn't specify — insert 'documents' for new rows,
                # preserve existing source_name on conflict.
                c.execute(
                    "INSERT INTO doc_registry (doc_id, rel_path, created, source_name, first_seen_at) "
                    "VALUES (?, ?, ?, 'documents', ?) "
                    "ON CONFLICT(doc_id) DO UPDATE SET rel_path=excluded.rel_path "
                    "WHERE doc_registry.rel_path IS NOT excluded.rel_path",
                    (doc_id, rel_path, ts, ts),
                )
            else:
                # Caller specified — insert or overwrite source_name.
                c.execute(
                    "INSERT INTO doc_registry (doc_id, rel_path, created, source_name, first_seen_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(doc_id) DO UPDATE SET "
                    "    rel_path=excluded.rel_path, "
                    "    source_name=excluded.source_name "
                    "WHERE doc_registry.rel_path IS NOT excluded.rel_path "
                    "   OR doc_registry.source_name IS NOT excluded.source_name",
                    (doc_id, rel_path, ts, source_name, ts),
                )
            if event:
                self._log(event, doc_id, rel_path, old_path=old_path, detail=detail)
            self._conn.commit()

    def lookup_path(self, doc_id: str) -> str | None:
        """Return the rel_path for a doc_id, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT rel_path FROM doc_registry WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return row[0] if row else None

    @staticmethod
    def read_path(db_path: str | Path, doc_id: str) -> str | None:
        """The rel_path for a doc_id, read without opening the registry for writing.

        A reader of the write-ahead log is not held up by a writer, so this
        answers while an acceptance or a scan is mid-transaction.
        """
        conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=30)
        try:
            row = conn.execute(
                "SELECT rel_path FROM doc_registry WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def stored_file_identity(self, doc_id: str) -> tuple[int, bytes] | None:
        """Return the (size_bytes, content_hash) recorded for a doc_id.

        None when the row is missing or predates the dedupe pass (no content
        identity recorded) — callers cannot verify content for those rows.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT size_bytes, content_hash FROM doc_registry WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        if row is None or row[0] is None or row[1] is None:
            return None
        return int(row[0]), row[1]

    def lookup_id(self, rel_path: str) -> str | None:
        """Return the doc_id for a rel_path, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id FROM doc_registry WHERE rel_path = ?", (rel_path,)
            ).fetchone()
            return row[0] if row else None

    def update_path(self, doc_id: str, new_rel_path: str) -> None:
        """Update the rel_path for an existing doc_id."""
        with self._lock:
            self._conn.execute(
                "UPDATE doc_registry SET rel_path = ? WHERE doc_id = ?",
                (new_rel_path, doc_id),
            )
            self._conn.commit()

    def set_source_name(self, doc_id: str, source_name: str) -> None:
        """Explicitly set source_name for an already-registered doc_id.

        Used by FilesystemSource after scan_vault_task registers rows via
        the None-sentinel path (which defaults to 'documents'). When the
        source instance name is something else, this corrects the row.

        No-op if doc_id is not present in doc_registry.
        """
        with self._lock:
            c = self._conn
            # Runs for every scanned record each sweep: only touch a row whose
            # source_name actually differs (see register()).
            c.execute(
                "UPDATE doc_registry SET source_name = ? "
                "WHERE doc_id = ? AND source_name IS NOT ?",
                (source_name, doc_id, source_name),
            )
            c.commit()

    def delete(self, doc_id: str) -> None:
        """Remove a doc_id entry from the registry, retire it, and log a ``deleted`` event.

        The ID is moved to the ``retired_ids`` table so it can never be
        reused by a different file — even if someone copies a file that
        still carries the old @XXXXX@ suffix.

        Accepts both the exact registered doc_id and the namespaced form
        returned by ``all_mappings()``.  The lookup strategy is:

        1. Try the exact ``doc_id`` passed in (handles the new multi-source
           flow where ``"alpha::00001"`` is stored verbatim in the registry).
        2. If no row is found **and** the caller passed a namespaced ID
           (``"::"`` present), fall back to the bare suffix (``"00001"``).
           This keeps backward compatibility with legacy callers that pass
           ``all_mappings()`` keys — those keys are prefixed by that method
           even though the registry row itself stores only the bare 5-char ID.

        In either case the *actual* stored doc_id (bare or namespaced) is used
        when writing to ``retired_ids`` and the audit log, so that
        ``is_retired()`` queries remain consistent with ``all_mappings()``.
        """
        with self._lock:
            # Step 1: exact match
            row = self._conn.execute(
                "SELECT rel_path FROM doc_registry WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            # Step 2: bare-suffix fallback for legacy bare IDs accessed via
            #         all_mappings() keys (e.g. "documents::abc12" → "abc12")
            stored_key = doc_id
            if row is None and "::" in doc_id:
                bare = doc_id.split("::", 1)[-1]
                row = self._conn.execute(
                    "SELECT rel_path FROM doc_registry WHERE doc_id = ?", (bare,)
                ).fetchone()
                if row is not None:
                    stored_key = bare
            self._conn.execute("DELETE FROM doc_registry WHERE doc_id = ?", (stored_key,))
            # A cohort-reset record describes registry rows; it leaves with them.
            self._conn.execute(
                "DELETE FROM dedupe_cohort_resets WHERE doc_id = ?", (stored_key,)
            )
            self._conn.execute(
                "DELETE FROM document_origins WHERE doc_id = ?", (stored_key,)
            )
            if row:
                self._conn.execute(
                    "INSERT OR REPLACE INTO retired_ids (doc_id, retired_at, last_path) "
                    "VALUES (?, ?, ?)",
                    (stored_key, time.time(), row[0]),
                )
                self._log(self.DELETED, stored_key, row[0])
            self._conn.commit()

    def record_origin(self, doc_id: str, system: str, ref: str) -> None:
        """Record who deposited ``doc_id``. The first origin stands; a replay is a no-op."""
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO document_origins (doc_id, system, ref, recorded_at) "
                "VALUES (?, ?, ?, ?)",
                (doc_id, system, ref, time.time()),
            )
            self._conn.commit()

    def origin(self, doc_id: str) -> dict[str, str] | None:
        """The depositor of ``doc_id`` (exact or source-namespaced), if one was recorded."""
        candidates = [doc_id] + ([doc_id.split("::", 1)[-1]] if "::" in doc_id else [])
        with self._lock:
            for candidate in candidates:
                row = self._conn.execute(
                    "SELECT system, ref FROM document_origins WHERE doc_id = ?", (candidate,)
                ).fetchone()
                if row is not None:
                    return {"system": row[0], "ref": row[1]}
        return None

    def is_retired(self, doc_id: str) -> bool:
        """Return True if this ID was previously used and then deleted.

        Retired IDs must not be reused — a copy-pasted file carrying a
        retired @XXXXX@ suffix should get a fresh ID instead. Match delete()'s
        legacy bare-ID fallback when called with an all_mappings() key.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM retired_ids WHERE doc_id IN (?, ?)",
                (doc_id, doc_id.split("::", 1)[-1]),
            ).fetchone()
            return row is not None

    def retired_info(self, doc_id: str) -> dict | None:
        """Return retirement details for a doc_id, or None if not retired."""
        with self._lock:
            row = self._conn.execute(
                "SELECT retired_at, last_path FROM retired_ids WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if row:
                return {"doc_id": doc_id, "retired_at": row[0], "last_path": row[1]}
            return None

    def all_mappings(self) -> dict[str, str]:
        """Return {namespaced_doc_id: rel_path} for all registered documents.

        The key is prefixed with source_name (e.g. ``documents::00001``) so
        it matches what LanceDB stores in its doc_id column after the Task-8
        multi-source namespacing.  If the stored doc_id already contains
        ``::`` (i.e. it was registered as a pre-namespaced ID by the flow),
        it is returned as-is without an additional prefix.

        Callers that need the raw 5-char ID can split on ``"::"`` and take
        the last part.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, rel_path, source_name FROM doc_registry"
            ).fetchall()
        result: dict[str, str] = {}
        for doc_id, rel_path, source_name in rows:
            if "::" in doc_id:
                # Already namespaced — store as-is
                result[doc_id] = rel_path
            else:
                # Legacy bare ID — prefix with source_name
                sn = source_name or "documents"
                result[f"{sn}::{doc_id}"] = rel_path
        return result

    def distinct_source_names(self) -> set[str]:
        """Return the set of source_name values currently in the registry.

        Used by mcp_server to validate the `source_name` filter parameter
        on MCP tool calls without hardcoding the valid set.
        """
        with self._lock:
            cur = self._conn.execute("SELECT DISTINCT source_name FROM doc_registry")
            return {row[0] for row in cur.fetchall()}

    def list_rows(self) -> list[dict]:
        """Return every registry row with both its exact stored key and its
        namespaced form.

        Unlike all_mappings(), which collapses to {namespaced_id: rel_path},
        this preserves the stored ``doc_id`` key — a document can hold both a
        legacy bare row and a namespaced row, and callers that delete or
        update specific rows must address each one precisely.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, rel_path, source_name FROM doc_registry"
            ).fetchall()
        result: list[dict] = []
        for doc_id, rel_path, source_name in rows:
            sn = source_name or "documents"
            result.append({
                "doc_id": doc_id,
                "namespaced_doc_id": doc_id if "::" in doc_id else f"{sn}::{doc_id}",
                "source_name": sn,
                "rel_path": rel_path,
            })
        return result
    @staticmethod
    def _registry_row_to_dict(row: tuple) -> dict:
        return {
            "doc_id": row[0],
            "rel_path": row[1],
            "created": row[2],
            "source_name": row[3],
            "size_bytes": row[4],
            "content_hash": row[5],
            "hash_algo": row[6],
            "dedupe_status": row[7],
            "canonical_doc_id": row[8],
            "archive_path": row[9],
            "duplicate_reason": row[10],
            "duplicate_of_doc_id": row[11],
            "first_seen_at": row[12],
            "last_seen_at": row[13],
        }

    def _reject_stranding_canonical_move(
        self,
        row: tuple,
        *,
        new_size_bytes: int,
        new_content_hash: bytes,
        new_hash_algo: str,
    ) -> None:
        current_size_bytes = row[4]
        current_content_hash = row[5]
        current_hash_algo = row[6]
        if row[7] != "canonical":
            return
        if (
            current_size_bytes is None
            or current_content_hash is None
            or current_hash_algo is None
        ):
            return
        if (
            current_size_bytes == new_size_bytes
            and current_content_hash == new_content_hash
            and current_hash_algo == new_hash_algo
        ):
            return
        has_old_siblings = self._conn.execute(
            """
            SELECT 1
            FROM doc_registry
            WHERE canonical_doc_id = ? AND dedupe_status = 'duplicate'
            LIMIT 1
            """,
            (row[0],),
        ).fetchone()
        if has_old_siblings is not None:
            raise StrandedCohortError(
                f"cannot move canonical {row[0]} to a new hash while old cohort still points to it"
            )

    def update_dedupe_identity(
        self,
        doc_id: str,
        *,
        size_bytes: int,
        content_hash: bytes,
        hash_algo: str,
        dedupe_status: str,
        canonical_doc_id: str | None,
        archive_path: str | None = None,
        duplicate_reason: str | None = None,
    ) -> None:
        """Store exact-duplicate identity metadata for an existing row."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    """
                    SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                           hash_algo, dedupe_status, canonical_doc_id, archive_path,
                           duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                    FROM doc_registry
                    WHERE doc_id = ?
                    """,
                    (doc_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(doc_id)
                self._reject_stranding_canonical_move(
                    row,
                    new_size_bytes=size_bytes,
                    new_content_hash=content_hash,
                    new_hash_algo=hash_algo,
                )
                now = time.time()
                if dedupe_status == "canonical":
                    rows = self._conn.execute(
                        """
                        SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                               hash_algo, dedupe_status, canonical_doc_id, archive_path,
                               duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                        FROM doc_registry
                        WHERE size_bytes = ? AND content_hash = ? AND hash_algo = ?
                        ORDER BY COALESCE(first_seen_at, created), created, doc_id
                        """,
                        (size_bytes, content_hash, hash_algo),
                    ).fetchall()
                    if all(existing[0] != doc_id for existing in rows):
                        rows.append(row)
                        rows.sort(key=lambda entry: (
                            entry[12] if entry[12] is not None else entry[2],
                            entry[2],
                            entry[0],
                        ))
                    if rows:
                        winner = rows[0][0]
                        if winner != doc_id:
                            raise ValueError(
                                f"first-seen canonical is {winner}, not {doc_id}"
                            )
                        other_canonical = next(
                            (
                                existing[0]
                                for existing in rows
                                if existing[0] != doc_id and existing[7] == "canonical"
                            ),
                            None,
                        )
                        if other_canonical is not None:
                            raise ValueError(
                                f"canonical already exists for ({size_bytes}, content_hash)"
                            )
                        for existing in rows:
                            is_winner = existing[0] == doc_id
                            self._conn.execute(
                                """
                                UPDATE doc_registry
                                SET size_bytes = ?,
                                    content_hash = ?,
                                    hash_algo = ?,
                                    dedupe_status = ?,
                                    canonical_doc_id = ?,
                                    archive_path = ?,
                                    duplicate_reason = ?,
                                    duplicate_of_doc_id = ?,
                                    first_seen_at = COALESCE(first_seen_at, ?),
                                    last_seen_at = ?
                                WHERE doc_id = ?
                                """,
                                (
                                    size_bytes,
                                    content_hash,
                                    hash_algo,
                                    "canonical" if is_winner else "duplicate",
                                    None if is_winner else doc_id,
                                    None if is_winner else existing[9],
                                    None if is_winner else existing[10],
                                    None if is_winner else doc_id,
                                    existing[12] if existing[12] is not None else existing[2],
                                    now,
                                    existing[0],
                                ),
                            )
                        self._conn.commit()
                        return
                self._conn.execute(
                    """
                    UPDATE doc_registry
                    SET size_bytes = ?,
                        content_hash = ?,
                        hash_algo = ?,
                        dedupe_status = ?,
                        canonical_doc_id = ?,
                        archive_path = ?,
                        duplicate_reason = ?,
                        duplicate_of_doc_id = ?,
                        first_seen_at = COALESCE(first_seen_at, ?),
                        last_seen_at = ?
                    WHERE doc_id = ?
                    """,
                    (
                        size_bytes,
                        content_hash,
                        hash_algo,
                        dedupe_status,
                        None if dedupe_status == "canonical" else canonical_doc_id,
                        None if dedupe_status == "canonical" else archive_path,
                        None if dedupe_status == "canonical" else duplicate_reason,
                        None if dedupe_status == "canonical" else canonical_doc_id,
                        row[12] if row[12] is not None else row[2],
                        now,
                        doc_id,
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def find_canonical_by_exact_hash(
        self,
        size_bytes: int,
        content_hash: bytes,
        hash_algo: str,
    ) -> dict | None:
        """Return the canonical registry row for an exact content hash match."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                       hash_algo, dedupe_status, canonical_doc_id, archive_path,
                       duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                FROM doc_registry
                WHERE size_bytes = ?
                  AND content_hash = ?
                  AND hash_algo = ?
                  AND dedupe_status = 'canonical'
                ORDER BY COALESCE(first_seen_at, created), created
                LIMIT 1
                """,
                (size_bytes, content_hash, hash_algo),
            ).fetchone()
        if row is None:
            return None
        return self._registry_row_to_dict(row)

    def reset_exact_hash_cohort(self, doc_id: str) -> list[str]:
        """Dissolve the caller's exact-hash cohort and return affected IDs.

        Used when an old cohort was formed from a provider error artifact, or
        when its elected canonical is absent from the index. Every member
        becomes an identity-free canonical candidate so the next successful
        processing pass can elect an indexed canonical from real content.
        """
        with self.reset_exact_hash_cohort_transaction(doc_id) as affected:
            return affected

    @contextmanager
    def reset_exact_hash_cohort_transaction(
        self, doc_id: str, *, skip_repeat_at_same_state: bool = False
    ):
        """Yield cohort IDs, then reset that exact identity on clean exit.

        The write transaction stays open while the caller removes external
        index rows. An external-delete failure rolls back registry state; other
        writers cannot move the document into a different cohort between the
        read and the identity reset.

        Every performed reset records the state it ran at — the cohort's
        content identity and its member IDs. With ``skip_repeat_at_same_state``
        a reset asked for at an unchanged state is not performed at all and
        ``None`` is yielded instead of the member list: dissolving the same
        members over the same bytes again would only re-elect the same
        canonical, so the caller must break the cycle rather than repeat it
        (#1258). Callers whose reset is triggered by new evidence about the
        document itself (changed bytes, a provider-error artifact) leave the
        flag off — their reset is productive by construction.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                identity = self._conn.execute(
                    """
                    SELECT size_bytes, content_hash, hash_algo
                    FROM doc_registry
                    WHERE doc_id = ?
                    """,
                    (doc_id,),
                ).fetchone()
                if (
                    identity is None
                    or identity[0] is None
                    or identity[1] is None
                    or identity[2] is None
                ):
                    yield []
                    self._conn.commit()
                    return
                rows = self._conn.execute(
                    """
                    SELECT doc_id
                    FROM doc_registry
                    WHERE size_bytes = ? AND content_hash = ? AND hash_algo = ?
                    ORDER BY doc_id
                    """,
                    identity,
                ).fetchall()
                affected = [row[0] for row in rows]
                cohort_key = _cohort_key(*identity)
                if (
                    skip_repeat_at_same_state
                    and self._cohort_reset_members(cohort_key) == set(affected)
                ):
                    yield None
                    self._conn.commit()
                    return
                yield affected
                cursor = self._conn.execute(
                    """
                    UPDATE doc_registry
                    SET size_bytes = NULL,
                        content_hash = NULL,
                        hash_algo = NULL,
                        dedupe_status = 'canonical',
                        canonical_doc_id = NULL,
                        archive_path = NULL,
                        duplicate_reason = NULL,
                        duplicate_of_doc_id = NULL,
                        last_seen_at = ?
                    WHERE size_bytes = ? AND content_hash = ? AND hash_algo = ?
                    """,
                    (time.time(), *identity),
                )
                if cursor.rowcount != len(affected):
                    raise RuntimeError(
                        "exact-hash cohort changed during identity reset"
                    )
                self._record_cohort_reset(cohort_key, affected)
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _cohort_reset_members(self, cohort_key: str) -> set[str]:
        """Members recorded by the last reset of this cohort (lock held)."""
        return {
            row[0]
            for row in self._conn.execute(
                "SELECT doc_id FROM dedupe_cohort_resets WHERE cohort_key = ?",
                (cohort_key,),
            )
        }

    def _record_cohort_reset(self, cohort_key: str, members: list[str]) -> None:
        """Replace this cohort's reset record with the state just reset (lock held).

        Both sides are replaced so the record is exactly the cohort as it was:
        rows for members that have since left it, and rows these members held
        under a previous identity, are dropped.
        """
        now = time.time()
        self._conn.execute(
            "DELETE FROM dedupe_cohort_resets WHERE cohort_key = ?", (cohort_key,)
        )
        self._conn.executemany(
            "INSERT OR REPLACE INTO dedupe_cohort_resets "
            "(doc_id, cohort_key, reset_at) VALUES (?, ?, ?)",
            [(member, cohort_key, now) for member in members],
        )

    def clear_cohort_reset(
        self, size_bytes: int, content_hash: bytes, hash_algo: str
    ) -> None:
        """Forget that this cohort was reset — it has resolved.

        Called when a canonical is observed holding index rows again: the state
        that made a repeat reset pointless is gone, so a later genuine loss of
        that canonical must be able to reopen the cohort (#0426).
        """
        cohort_key = _cohort_key(size_bytes, content_hash, hash_algo)
        with self._lock:
            # Read first: every healthy duplicate passes through here, and a
            # bare DELETE would open (and fsync) a write transaction each time.
            if not self._cohort_reset_members(cohort_key):
                return
            self._conn.execute(
                "DELETE FROM dedupe_cohort_resets WHERE cohort_key = ?", (cohort_key,)
            )
            self._conn.commit()

    def claim_canonical_by_exact_hash(
        self,
        doc_id: str,
        size_bytes: int,
        content_hash: bytes,
        *,
        hash_algo: str,
        archive_path: str | None = None,
        duplicate_reason: str | None = None,
    ) -> dict | None:
        """Atomically resolve the first-seen canonical row for an exact hash.

        All rows matching ``(size_bytes, content_hash, hash_algo)`` participate
        in one first-seen election ordered by ``first_seen_at`` then ``created``.
        The earliest row remains or becomes canonical; every other matching row
        becomes a duplicate of that winner. The winning canonical row is
        returned.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                candidates = self._conn.execute(
                    """
                    SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                           hash_algo, dedupe_status, canonical_doc_id, archive_path,
                           duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                    FROM doc_registry
                    WHERE size_bytes = ? AND content_hash = ? AND hash_algo = ?
                    ORDER BY COALESCE(first_seen_at, created), created, doc_id
                    """,
                    (size_bytes, content_hash, hash_algo),
                ).fetchall()
                candidate_ids = {row[0] for row in candidates}
                caller = self._conn.execute(
                    """
                    SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                           hash_algo, dedupe_status, canonical_doc_id, archive_path,
                           duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                    FROM doc_registry
                    WHERE doc_id = ?
                    """,
                    (doc_id,),
                ).fetchone()
                if caller is None:
                    raise KeyError(doc_id)
                self._reject_stranding_canonical_move(
                    caller,
                    new_size_bytes=size_bytes,
                    new_content_hash=content_hash,
                    new_hash_algo=hash_algo,
                )
                if doc_id not in candidate_ids:
                    candidates.append(caller)
                # A row recorded as unindexable neither wins an election it did
                # not initiate nor is rewritten by one. Electing it would hand
                # the cohort back to a member that cannot land content, and
                # demoting it to a duplicate of a canonical that has not been
                # indexed yet is how a phantom canonical re-forms (#2097). Only
                # its own pass — which holds the skip ledger — may revise it.
                # The caller is always eligible: it reached here having judged
                # itself indexable.
                eligible = [
                    row
                    for row in candidates
                    if row[0] == doc_id or row[7] != DEDUPE_STATUS_UNINDEXABLE
                ]
                eligible.sort(key=lambda row: (
                    row[12] if row[12] is not None else row[2],
                    row[2],
                    row[0],
                ))
                winner = eligible[0]
                now = time.time()
                for row in eligible:
                    row_doc_id = row[0]
                    is_winner = row_doc_id == winner[0]
                    is_caller = row_doc_id == doc_id
                    archive_value = (
                        None
                        if is_winner
                        else (archive_path if is_caller and archive_path is not None else row[9])
                    )
                    reason_value = (
                        None
                        if is_winner
                        else (duplicate_reason if is_caller and duplicate_reason is not None else row[10])
                    )
                    duplicate_of_value = None if is_winner else winner[0]
                    self._conn.execute(
                        """
                        UPDATE doc_registry
                        SET size_bytes = ?,
                            content_hash = ?,
                            hash_algo = ?,
                            dedupe_status = ?,
                            canonical_doc_id = ?,
                            archive_path = ?,
                            duplicate_reason = ?,
                            duplicate_of_doc_id = ?,
                            first_seen_at = COALESCE(first_seen_at, ?),
                            last_seen_at = ?
                        WHERE doc_id = ?
                        """,
                        (
                            size_bytes,
                            content_hash,
                            hash_algo,
                            "canonical" if is_winner else "duplicate",
                            None if is_winner else winner[0],
                            archive_value,
                            reason_value,
                            duplicate_of_value,
                            row[12] if row[12] is not None else row[2],
                            now,
                            row_doc_id,
                        ),
                    )
                self._conn.commit()
                updated = self._conn.execute(
                    """
                    SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                           hash_algo, dedupe_status, canonical_doc_id, archive_path,
                           duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                    FROM doc_registry
                    WHERE doc_id = ?
                    """,
                    (winner[0],),
                ).fetchone()
                return self._registry_row_to_dict(updated)
            except Exception:
                self._conn.rollback()
                raise

    def mark_exact_hash_cohort_unindexable(
        self,
        doc_id: str,
        size_bytes: int,
        content_hash: bytes,
        *,
        hash_algo: str,
        reason: str,
    ) -> list[str]:
        """Record this exact-content cohort as one that cannot hold content.

        The caller has evidence — a skip verdict about these exact bytes — that
        no member of this cohort will ever produce an index row. Electing one of
        them canonical anyway is what strands the others: they are marked
        duplicates of a canonical that resolves to nothing, so the content is in
        no row at all and their downstream callbacks have no payload (#2097).

        So the cohort keeps its content identity (its members are still known to
        be byte-identical) and loses its canonical pointer entirely: every
        member becomes ``unindexable``. That is the explicit form of an
        intentionally empty cohort — ``find_canonical_by_exact_hash`` sees no
        canonical, no duplicate points anywhere, and each member is processed on
        its own merits and reaches its own skip verdict. A member that becomes
        indexable later (its bytes changed, OCR came back) leaves the state on
        its own pass by winning the election it initiates.

        Returns the member ids. Idempotent: a cohort already recorded this way
        is not rewritten.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                caller = self._conn.execute(
                    """
                    SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                           hash_algo, dedupe_status, canonical_doc_id, archive_path,
                           duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                    FROM doc_registry
                    WHERE doc_id = ?
                    """,
                    (doc_id,),
                ).fetchone()
                if caller is None:
                    raise KeyError(doc_id)
                self._reject_stranding_canonical_move(
                    caller,
                    new_size_bytes=size_bytes,
                    new_content_hash=content_hash,
                    new_hash_algo=hash_algo,
                )
                members = [
                    row[0]
                    for row in self._conn.execute(
                        """
                        SELECT doc_id
                        FROM doc_registry
                        WHERE size_bytes = ? AND content_hash = ? AND hash_algo = ?
                        ORDER BY doc_id
                        """,
                        (size_bytes, content_hash, hash_algo),
                    )
                ]
                if doc_id not in members:
                    members = sorted([*members, doc_id])
                pending = self._conn.execute(
                    f"""
                    SELECT 1 FROM doc_registry
                    WHERE doc_id IN ({",".join("?" * len(members))})
                      AND (dedupe_status != ? OR canonical_doc_id IS NOT NULL
                           OR size_bytes IS NOT ? OR content_hash IS NOT ?
                           OR hash_algo IS NOT ?)
                    LIMIT 1
                    """,
                    (
                        *members,
                        DEDUPE_STATUS_UNINDEXABLE,
                        size_bytes,
                        content_hash,
                        hash_algo,
                    ),
                ).fetchone()
                if pending is None:
                    self._conn.commit()
                    return members
                now = time.time()
                self._conn.executemany(
                    """
                    UPDATE doc_registry
                    SET size_bytes = ?,
                        content_hash = ?,
                        hash_algo = ?,
                        dedupe_status = ?,
                        canonical_doc_id = NULL,
                        archive_path = NULL,
                        duplicate_reason = ?,
                        duplicate_of_doc_id = NULL,
                        first_seen_at = COALESCE(first_seen_at, created),
                        last_seen_at = ?
                    WHERE doc_id = ?
                    """,
                    [
                        (
                            size_bytes,
                            content_hash,
                            hash_algo,
                            DEDUPE_STATUS_UNINDEXABLE,
                            reason,
                            now,
                            member,
                        )
                        for member in members
                    ],
                )
                # The cohort has left the absence-triggered reset game, so a
                # suppression record for it would only block a genuine reset if
                # it ever re-forms around indexed content (#1258).
                self._conn.execute(
                    "DELETE FROM dedupe_cohort_resets WHERE cohort_key = ?",
                    (_cohort_key(size_bytes, content_hash, hash_algo),),
                )
                self._conn.commit()
                return members
            except BaseException:
                self._conn.rollback()
                raise

    def mark_duplicate(
        self,
        doc_id: str,
        canonical_doc_id: str,
        *,
        archive_path: str | None = None,
        duplicate_reason: str | None = None,
    ) -> None:
        """Mark a row as a duplicate of a canonical doc_id."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if doc_id == canonical_doc_id:
                    raise ValueError("duplicate cannot self-reference canonical target")
                now = time.time()
                row = self._conn.execute(
                    """
                    SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                           hash_algo, dedupe_status, canonical_doc_id, archive_path,
                           duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                    FROM doc_registry
                    WHERE doc_id = ?
                    """,
                    (doc_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(doc_id)
                if row[7] == "canonical":
                    raise ValueError(f"source row {doc_id} is canonical")
                canonical_row = self._conn.execute(
                    """
                    SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                           hash_algo, dedupe_status, canonical_doc_id, archive_path,
                           duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                    FROM doc_registry
                    WHERE doc_id = ?
                    """,
                    (canonical_doc_id,),
                ).fetchone()
                if canonical_row is None:
                    raise KeyError(canonical_doc_id)
                if canonical_row[7] != "canonical":
                    raise ValueError(f"canonical target {canonical_doc_id} is not canonical")
                source_has_identity = row[4] is not None and row[5] is not None
                target_has_identity = canonical_row[4] is not None and canonical_row[5] is not None
                if source_has_identity and target_has_identity:
                    same_size = row[4] == canonical_row[4]
                    same_hash = row[5] == canonical_row[5]
                    same_algo = (
                        row[6] == canonical_row[6]
                        or row[6] is None
                        or canonical_row[6] is None
                    )
                    if not (same_size and same_hash and same_algo):
                        raise ValueError(
                            f"source row {doc_id} does not match canonical hash cluster {canonical_doc_id}"
                        )
                self._conn.execute(
                    """
                    UPDATE doc_registry
                    SET dedupe_status = 'duplicate',
                        canonical_doc_id = ?,
                        archive_path = COALESCE(?, archive_path),
                        duplicate_reason = COALESCE(?, duplicate_reason),
                        duplicate_of_doc_id = ?,
                        first_seen_at = COALESCE(first_seen_at, ?),
                        last_seen_at = ?
                    WHERE doc_id = ?
                    """,
                    (
                        canonical_doc_id,
                        archive_path,
                        duplicate_reason,
                        canonical_doc_id,
                        row[12] if row[12] is not None else row[2],
                        now,
                        doc_id,
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def duplicate_refs_for_canonical(self, canonical_doc_id: str) -> list[dict]:
        """Return duplicate rows that point at a canonical doc_id."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT doc_id, rel_path, created, source_name, size_bytes, content_hash,
                       hash_algo, dedupe_status, canonical_doc_id, archive_path,
                       duplicate_reason, duplicate_of_doc_id, first_seen_at, last_seen_at
                FROM doc_registry
                WHERE canonical_doc_id = ? AND dedupe_status = 'duplicate'
                ORDER BY COALESCE(first_seen_at, created), created
                """,
                (canonical_doc_id,),
            ).fetchall()
        return [
            self._registry_row_to_dict(row)
            for row in rows
        ]

    def count(self) -> int:
        """Return total number of registered documents."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM doc_registry").fetchone()
            return row[0]

    # --- Audit log ---

    def _log(
        self,
        event: str,
        doc_id: str,
        rel_path: str = "",
        *,
        old_path: str = "",
        detail: str = "",
    ) -> None:
        """Append a row to the audit log (no commit — caller commits)."""
        self._conn.execute(
            "INSERT INTO audit_log (ts, event, doc_id, rel_path, old_path, detail) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (time.time(), event, doc_id, rel_path, old_path, detail),
        )

    def log_event(
        self,
        event: str,
        doc_id: str,
        rel_path: str = "",
        *,
        old_path: str = "",
        detail: str = "",
    ) -> None:
        """Write an audit log entry (public API for callers outside DocIDStore)."""
        with self._lock:
            self._log(event, doc_id, rel_path, old_path=old_path, detail=detail)
            self._conn.commit()

    def audit_log(
        self,
        *,
        doc_id: str | None = None,
        event: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[dict]:
        """Query the audit log with optional filters.

        Returns rows newest-first as dicts with keys:
        ts, event, doc_id, rel_path, old_path, detail.
        """
        sql = "SELECT ts, event, doc_id, rel_path, old_path, detail FROM audit_log"
        params: list = []
        clauses: list[str] = []
        if doc_id:
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if event:
            clauses.append("event = ?")
            params.append(event)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY rowid DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "ts": r[0],
                "event": r[1],
                "doc_id": r[2],
                "rel_path": r[3],
                "old_path": r[4],
                "detail": r[5],
            }
            for r in rows
        ]

    def audit_log_count(self, *, doc_id: str | None = None, event: str | None = None) -> int:
        """Return total number of audit log entries matching the filters."""
        sql = "SELECT COUNT(*) FROM audit_log"
        params: list = []
        clauses: list[str] = []
        if doc_id:
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if event:
            clauses.append("event = ?")
            params.append(event)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        with self._lock:
            return self._conn.execute(sql, params).fetchone()[0]

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()
