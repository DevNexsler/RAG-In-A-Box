"""A SQLite source through the real indexing flow, over a real store.

The file is another program's live database. What the index holds must follow
it — new rows indexed, removed rows dropped — and a moment in which the file
cannot be read must never be taken for "every row was deleted".
"""

import logging
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("prefect")
pytest.importorskip("llama_index")

import flow_index_vault as fiv
from lancedb_store import LanceDBStore
from providers.embed.base import EmbedProvider

CALLS = """
    SELECT conversation, MAX(person) AS person, MAX(updated) AS updated,
           'Talk call: ' || MAX(person) || char(10) ||
           group_concat(role || ': ' || text, char(10) ORDER BY updated) AS _text
    FROM history WHERE person <> '' GROUP BY conversation
"""


class _StubEmbedProvider(EmbedProvider):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 768 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 768


def _config(root: Path, index_root: Path, database: Path) -> dict:
    return {
        "index_root": str(index_root),
        "safety": {},
        "sources": [
            {
                "type": "filesystem",
                "name": "documents",
                "root": str(root),
                "scan": {"include": ["**/*.md"], "exclude": []},
            },
            {
                "type": "sqlite",
                "name": "voice_memory",
                "path": str(database),
                "tables": [
                    {
                        "source_type": "voice_call",
                        "query": CALLS,
                        "id_template": "talk/{conversation}",
                        "text_column": "_text",
                        "mtime_column": "updated",
                        "metadata_columns": ["person", "conversation"],
                    }
                ],
            },
        ],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "media": {"enabled": False},
        "dedupe": {"enabled": True},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "INFO"},
    }


def _run_flow(root: Path, index_root: Path, database: Path) -> None:
    store = LanceDBStore(str(index_root), "chunks")
    taxonomy = MagicMock()
    taxonomy.count.return_value = 0
    with patch("flow_index_vault.load_config", return_value=_config(root, index_root, database)), \
         patch("flow_index_vault.get_run_logger", return_value=logging.getLogger("test")), \
         patch("flow_index_vault.open_store_with_recovery", return_value=store), \
         patch("flow_index_vault.build_embed_provider", return_value=_StubEmbedProvider()), \
         patch("flow_index_vault.build_ocr_provider", return_value=None), \
         patch("flow_index_vault.build_media_provider", return_value=None), \
         patch("core.taxonomy.load_taxonomy_store", return_value=taxonomy):
        fiv.index_vault_flow.fn("dummy.yaml")


def _indexed(index_root: Path) -> set[str]:
    return set(LanceDBStore(str(index_root), "chunks").list_doc_mtimes())


def _calls(index_root: Path) -> set[str]:
    return {doc_id for doc_id in _indexed(index_root) if doc_id.startswith("voice_memory::")}


def test_the_index_follows_the_database_and_survives_its_absence(tmp_path, caplog):
    root = tmp_path / "documents"
    root.mkdir()
    (root / "note.md").write_text("a note beside the database source\n")
    index_root = tmp_path / "index"
    database = tmp_path / "voice" / "memory.sqlite"
    database.parent.mkdir()

    owner = sqlite3.connect(database)
    owner.execute("PRAGMA journal_mode=WAL")
    owner.execute(
        "CREATE TABLE history (conversation TEXT, person TEXT, role TEXT, text TEXT, updated REAL)"
    )
    owner.executemany(
        "INSERT INTO history VALUES (?,?,?,?,?)",
        [
            ("c1", "Sam Tech", "user", "Close the kitchen faucet job", 1000.0),
            ("c1", "Sam Tech", "assistant", "Done, the faucet job is closed", 1001.0),
            ("c2", "Ana Field", "user", "What is on my schedule today", 2000.0),
        ],
    )
    owner.commit()
    before = sorted(p.name for p in database.parent.iterdir())

    # The owner is connected and writing; the flow reads beside it.
    _run_flow(root, index_root, database)
    assert _calls(index_root) == {"voice_memory::talk/c1", "voice_memory::talk/c2"}
    assert len(_indexed(index_root)) == 3  # and the note
    store = LanceDBStore(str(index_root), "chunks")
    chunks = store.get_doc_chunks("voice_memory::talk/c1")
    text = " ".join(chunk.text for chunk in chunks)
    assert "Sam Tech" in text and "faucet job is closed" in text
    assert {chunk.source_type for chunk in chunks} == {"voice_call"}
    # Nothing was written beside the database and it was not renamed.
    assert sorted(p.name for p in database.parent.iterdir()) == before

    # The owner goes away cleanly and its file is taken off line: the scan
    # fails, and that is not read as two deleted calls.
    owner.close()
    parked = database.with_name("parked.sqlite")
    database.rename(parked)
    caplog.set_level(logging.INFO)
    _run_flow(root, index_root, database)
    assert _calls(index_root) == {"voice_memory::talk/c1", "voice_memory::talk/c2"}
    assert any(
        "failed_sources=voice_memory" in record.getMessage() for record in caplog.records
    )

    # Back again with one call trimmed away and one new: the index follows.
    parked.rename(database)
    owner = sqlite3.connect(database)
    owner.execute("DELETE FROM history WHERE conversation = 'c2'")
    owner.execute("INSERT INTO history VALUES ('c3','Sam Tech','user','Reopen the porch light',3000.0)")
    owner.commit()
    _run_flow(root, index_root, database)
    assert _calls(index_root) == {"voice_memory::talk/c1", "voice_memory::talk/c3"}
    assert len(_indexed(index_root)) == 3
    owner.close()
