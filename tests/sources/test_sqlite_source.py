"""SqliteSource: rows of a SQLite file another program owns, read without touching it."""

import hashlib
import sqlite3
import time
from datetime import UTC, datetime

import pytest

from sources import build_source
from sources.base import Source
from sources.postgres import TableSpec, row_mtime
from sources.sqlite import SqliteSource

CALLS = """
    SELECT conversation, MAX(person) AS person, MAX(updated) AS updated,
           group_concat(role || ': ' || text, char(10) ORDER BY updated) AS _text
    FROM history WHERE person <> '' GROUP BY conversation
"""


def spec(query=CALLS, **changes):
    values = {
        "source_type": "voice_call",
        "query": query,
        "id_template": "call/{conversation}",
        "text_column": "_text",
        "mtime_column": "updated",
        "metadata_columns": ["person", "conversation"],
    }
    return TableSpec(**{**values, **changes})


@pytest.fixture
def database(tmp_path):
    """A database as its owner keeps it: WAL mode, the owner still connected."""
    path = tmp_path / "voice" / "memory.sqlite"
    path.parent.mkdir()
    owner = sqlite3.connect(path)
    owner.execute("PRAGMA journal_mode=WAL")
    owner.execute(
        "CREATE TABLE history (conversation TEXT, person TEXT, role TEXT, text TEXT, updated REAL)"
    )
    owner.executemany(
        "INSERT INTO history VALUES (?,?,?,?,?)",
        [
            ("c1", "Sam Tech", "user", "Close the faucet job", 1000.0),
            ("c1", "Sam Tech", "assistant", "Done, it is closed", 1001.5),
            ("c2", "Ana Field", "user", "What is on my schedule", 2000.0),
            ("c3", "", "user", "A call with nobody named", 3000.0),
        ],
    )
    owner.commit()
    yield path, owner
    owner.close()


def test_one_record_per_row_of_the_query(database):
    path, _owner = database
    source = SqliteSource("voice", str(path), [spec()])
    assert isinstance(source, Source)
    records = {r.doc_id: r for r in source.scan()}
    assert set(records) == {"call/c1", "call/c2"}
    first = records["call/c1"]
    assert first.source_type == "voice_call"
    assert first.natural_key == "call/c1"
    assert first.mtime == 1001.5
    assert first.metadata["person"] == "Sam Tech"
    text = "user: Close the faucet job\nassistant: Done, it is closed"
    assert first.metadata["_text"] == text
    assert first.size == len(text.encode())
    assert first.change_hash == hashlib.blake2b(text.encode(), digest_size=16).hexdigest()
    extracted = source.extract(first)
    assert extracted.full_text == text
    assert extracted.frontmatter == {"person": "Sam Tech", "conversation": "c1"}
    source.close()


def test_rows_the_owner_wrote_a_moment_ago_are_read(database):
    path, owner = database
    source = SqliteSource("voice", str(path), [spec()])
    assert len(list(source.scan())) == 2
    owner.execute("INSERT INTO history VALUES ('c4','Sam Tech','user','One more',4000.0)")
    owner.commit()
    assert {r.doc_id for r in source.scan()} == {"call/c1", "call/c2", "call/c4"}


def test_the_file_is_never_written_or_renamed(database):
    path, _owner = database
    before = (path.read_bytes(), sorted(p.name for p in path.parent.iterdir()))
    source = SqliteSource("voice", str(path), [spec()])
    list(source.scan())
    connection = source._connect()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM history")
    connection.close()
    assert (path.read_bytes(), sorted(p.name for p in path.parent.iterdir())) == before


def test_a_scan_holds_nothing_open_afterwards(database):
    path, owner = database
    source = SqliteSource("voice", str(path), [spec()])
    scan = source.scan()
    next(scan)
    scan.close()  # the flow may abandon a scan half way
    # A reader left inside a transaction would block this.
    owner.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert owner.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0


def test_a_missing_file_fails_the_scan(tmp_path):
    source = SqliteSource("voice", str(tmp_path / "nothing.sqlite"), [spec()])
    with pytest.raises(FileNotFoundError, match="voice"):
        list(source.scan())
    assert not (tmp_path / "nothing.sqlite").exists()


def test_a_broken_query_fails_the_scan(database):
    path, _owner = database
    source = SqliteSource("voice", str(path), [spec("SELECT nothing FROM nowhere")])
    with pytest.raises(sqlite3.OperationalError):
        list(source.scan())


def test_mtime_as_iso_text(database):
    path, owner = database
    owner.execute("CREATE TABLE notes (id INTEGER, body TEXT, at TEXT)")
    owner.execute("INSERT INTO notes VALUES (1, 'Gate code is in the binder', '2026-12-28T15:30:00+00:00')")
    owner.commit()
    notes = spec(
        "SELECT id, body AS _text, at FROM notes",
        source_type="voice_note",
        id_template="note/{id}",
        mtime_column="at",
        metadata_columns=[],
    )
    (record,) = SqliteSource("voice", str(path), [notes]).scan()
    assert record.mtime == datetime(2026, 12, 28, 15, 30, tzinfo=UTC).timestamp()


def test_row_mtime_reads_every_kind_of_column():
    at = datetime(2026, 12, 28, 15, 30, tzinfo=UTC)
    assert row_mtime(at) == at.timestamp()
    assert row_mtime(at.timestamp()) == at.timestamp()
    assert row_mtime(1766935800) == 1766935800.0
    assert row_mtime("2026-12-28T15:30:00+00:00") == at.timestamp()
    assert row_mtime(None) == 0.0
    assert row_mtime("") == 0.0


def test_path_may_come_from_the_environment(database, monkeypatch):
    path, _owner = database
    monkeypatch.setenv("VOICE_MEMORY_DB", str(path))
    source = build_source(
        {"type": "sqlite", "name": "voice", "path": "${VOICE_MEMORY_DB}", "tables": [vars(spec())]}
    )
    assert isinstance(source, SqliteSource)
    assert source.name == "voice"
    assert len(list(source.scan())) == 2


def test_refuses_what_it_cannot_do(tmp_path, monkeypatch):
    monkeypatch.delenv("VOICE_MEMORY_DB", raising=False)
    with pytest.raises(ValueError, match="path not set"):
        SqliteSource("voice", "${VOICE_MEMORY_DB}", [])
    with pytest.raises(ValueError, match="text_normalizer"):
        SqliteSource("voice", str(tmp_path / "x"), [spec(text_normalizer="zoho_cliq_mentions")])
    with pytest.raises(KeyError):
        build_source({"type": "sqlite", "name": "voice"})


def test_a_slow_owner_does_not_fail_the_scan(database):
    """The owner writes while the scan reads: WAL readers never wait for it."""
    path, owner = database
    owner.execute("BEGIN IMMEDIATE")
    owner.execute("INSERT INTO history VALUES ('c5','Sam Tech','user','Not committed',5000.0)")
    started = time.monotonic()
    records = list(SqliteSource("voice", str(path), [spec()]).scan())
    owner.rollback()
    assert {r.doc_id for r in records} == {"call/c1", "call/c2"}
    assert time.monotonic() - started < 5
