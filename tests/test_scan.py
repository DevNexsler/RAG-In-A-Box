"""Tests for scan_vault_task and glob matching."""

import os
import inspect
import logging
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import flow_index_vault as fiv

from flow_index_vault import (
    scan_vault_task,
    _matches_any,
    _split_markdown_by_headings,
    _build_chunk_context,
    _split_section,
    _RUNTIME,
    TaxonomyUsageAccumulator,
    _flush_taxonomy_usage,
    write_index_metadata_task,
)


def test_full_writer_loads_config_once_and_clears_runtime_after_lock(tmp_path):
    config = {
        "index_root": str(tmp_path / "index"),
        "lancedb": {"table": "chunks"},
    }
    seen = {}

    class ObservedLock:
        def __enter__(self):
            assert _RUNTIME == {"active": "targeted"}

        def __exit__(self, *_args):
            return False

    @fiv._serialize_index_writer(blocking=True)
    def core(config_path="config.yaml"):
        seen["config"] = fiv._LOCKED_INDEX_CONFIG.get()
        seen["runtime"] = dict(_RUNTIME)

    _RUNTIME.clear()
    _RUNTIME["active"] = "targeted"
    with patch("flow_index_vault.load_config", return_value=config) as load, patch(
        "flow_index_vault.index_write_lock", return_value=ObservedLock()
    ):
        core("config.yaml")

    load.assert_called_once_with("config.yaml")
    assert seen == {"config": config, "runtime": {}}


def test_full_flow_public_signature_hides_internal_locked_config():
    assert list(inspect.signature(fiv.index_vault_flow.fn).parameters) == [
        "config_path",
        "source_name",
    ]


def test_no_change_source_scoped_sweep_drains_other_source_queue(tmp_path):
    from core.index_request_queue import IndexRequestQueue

    config = {
        "index_root": str(tmp_path / "index"),
        "lancedb": {"table": "chunks"},
        "sources": [
            {"name": "documents", "type": "filesystem", "root": "/docs"},
            {"name": "mail", "type": "filesystem", "root": "/mail"},
        ],
    }
    queue = IndexRequestQueue(config["index_root"])
    queue.enqueue("chunks", "mail", "inbound.pdf")
    store = MagicMock()
    registry = MagicMock()

    @fiv._serialize_index_writer(blocking=True)
    def no_change_core(
        config_path="config.yaml",
        source_name=None,
    ):
        assert source_name == "documents"
        _RUNTIME["store"] = store
        _RUNTIME["doc_id_store"] = registry

    def process(loaded_config, request, passed_store, passed_registry):
        assert loaded_config is config
        assert request.source_name == "mail"
        assert passed_store is store
        assert passed_registry is registry
        return {"status": "indexed", "target": request.target}

    with patch("flow_index_vault.load_config", return_value=config), patch(
        "flow_index_vault._index_document_unlocked", side_effect=process
    ) as worker:
        no_change_core("config.yaml", source_name="documents")

    worker.assert_called_once()
    assert queue.pending("chunks", limit=10) == []


# --- _matches_any ---

def test_matches_md_root():
    assert _matches_any("note.md", ["**/*.md"]) is True

def test_matches_md_nested():
    assert _matches_any("sub/folder/note.md", ["**/*.md"]) is True

def test_no_match_txt():
    assert _matches_any("note.txt", ["**/*.md"]) is False

def test_matches_pdf():
    assert _matches_any("docs/file.pdf", ["**/*.pdf"]) is True

def test_exclude_obsidian():
    assert _matches_any(".obsidian/config.json", [".obsidian/**"]) is True

def test_exclude_trash():
    assert _matches_any(".trash/old.md", [".trash/**"]) is True

def test_exclude_ds_store():
    assert _matches_any("folder/.DS_Store", ["**/.DS_Store"]) is True

def test_no_exclude_normal():
    assert _matches_any("notes/hello.md", [".obsidian/**", ".trash/**"]) is False


# --- scan_vault_task ---

@pytest.fixture(autouse=True)
def _clear_doc_id_store():
    """Ensure scan tests run without a doc_id_store (tests expect rel_path as doc_id)."""
    saved = _RUNTIME.pop("doc_id_store", None)
    yield
    if saved is not None:
        _RUNTIME["doc_id_store"] = saved


def test_scan_finds_md_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "note1.md").write_text("hello")
        (root / "note2.md").write_text("world")
        sub = root / "sub"
        sub.mkdir()
        (sub / "note3.md").write_text("nested")
        (root / "ignore.txt").write_text("skip me")

        records = scan_vault_task.fn(root, ["**/*.md"], [])
        doc_ids = {r["doc_id"] for r in records}
        assert doc_ids == {"note1.md", "note2.md", "sub/note3.md"}


def test_scan_excludes_patterns():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "good.md").write_text("keep")
        trash = root / ".trash"
        trash.mkdir()
        (trash / "old.md").write_text("discard")

        records = scan_vault_task.fn(root, ["**/*.md"], [".trash/**"])
        doc_ids = {r["doc_id"] for r in records}
        assert doc_ids == {"good.md"}


def test_scan_empty_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        records = scan_vault_task.fn(tmpdir, ["**/*.md"], [])
        assert records == []


def test_scan_record_fields():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "test.md").write_text("content")

        records = scan_vault_task.fn(root, ["**/*.md"], [])
        assert len(records) == 1
        r = records[0]
        assert r["doc_id"] == "test.md"
        assert r["ext"] == "md"
        assert r["size"] > 0
        assert r["mtime"] > 0
        assert Path(r["abs_path"]).exists()


def test_scan_marks_zero_byte_files_for_skip_ledger():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        empty = root / "empty.pdf"
        empty.write_bytes(b"")
        (root / "note.md").write_text("content")

        records = scan_vault_task.fn(root, ["**/*.pdf", "**/*.md"], [])

        by_id = {r["doc_id"]: r for r in records}
        assert set(by_id) == {"empty.pdf", "note.md"}
        assert by_id["empty.pdf"]["skip_reason"] == "empty_file"
        assert by_id["empty.pdf"]["change_hash"].startswith("empty_file:")
        assert empty.exists()


def test_full_flow_suppresses_unchanged_empty_file_until_changed(tmp_path, caplog):
    root = tmp_path / "documents"
    root.mkdir()
    empty = root / "empty@00emp@.pdf"
    empty.write_bytes(b"")
    index_root = tmp_path / "index"
    config = {
        "index_root": str(index_root),
        "sources": [
            {
                "type": "filesystem",
                "name": "documents",
                "root": str(root),
                "scan": {"include": ["**/*.pdf"], "exclude": []},
            }
        ],
        "chunking": {
            "max_chars": 1800,
            "overlap": 200,
            "semantic": {"enabled": False},
        },
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "media": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }
    store = MagicMock()
    store.list_doc_ids.return_value = []
    store.list_doc_mtimes.return_value = {}
    store.list_doc_change_hashes.return_value = {}
    store.count_chunks.return_value = 0
    store.fts_available.return_value = True
    store.vector_index_available.return_value = True
    store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}
    taxonomy = MagicMock()
    taxonomy.count.return_value = 0

    with patch("flow_index_vault.load_config", return_value=config), \
         patch("flow_index_vault.get_run_logger", return_value=logging.getLogger("test")), \
         patch("flow_index_vault.open_store_with_recovery", return_value=store), \
         patch("flow_index_vault.build_embed_provider", return_value=MagicMock()), \
         patch("flow_index_vault.build_ocr_provider", return_value=None), \
         patch("flow_index_vault.build_media_provider", return_value=None), \
         patch("core.taxonomy.load_taxonomy_store", return_value=taxonomy), \
         patch("flow_index_vault.process_doc_task") as process, \
         patch("flow_index_vault.delete_docs_task"), \
         patch("flow_index_vault.index_stats_task"), \
         patch("flow_index_vault.write_index_metadata_task"):
        fiv.index_vault_flow.fn("dummy.yaml")
        first_entry = fiv._load_skip_ledger(index_root)["docs"]["documents::00emp"]
        fiv.index_vault_flow.fn("dummy.yaml")
        empty.write_bytes(b"%PDF-1.4 now populated")
        fiv.index_vault_flow.fn("dummy.yaml")

    assert first_entry["reasons"] == ["empty_file"]
    assert first_entry["change_key"].startswith("empty_file:")
    process.assert_called_once()
    assert "documents::00emp" not in fiv._load_skip_ledger(index_root)["docs"]
    warnings = [
        record
        for record in caplog.records
        if record.getMessage().startswith("Skipping empty file:")
    ]
    assert len(warnings) == 1
    store.upsert_nodes.assert_not_called()


def _terminal_cap_flow_config(root, index_root) -> dict:
    """Minimal single-source flow config for the terminal-cap flow tests."""
    return {
        "index_root": str(index_root),
        "sources": [{
            "type": "filesystem",
            "name": "documents",
            "root": str(root),
            "scan": {"include": ["**/*.json"], "exclude": []},
        }],
        "chunking": {
            "max_chars": 1800,
            "overlap": 200,
            "semantic": {"enabled": False},
        },
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "media": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }


def test_full_flow_surfaces_parked_provider_error_without_self_heal_claim(
    tmp_path, caplog
):
    root = tmp_path / "documents"
    root.mkdir()
    artifact = root / "photo.jpg.vl@001Og@.json"
    artifact.write_text(
        '{"server":"qwen3-vl","tool":"vl_describe",'
        '"error":"provider offline","issue":{"kind":"offline"}}'
    )
    scanned = scan_vault_task.fn(root, ["**/*.json"], [])
    assert len(scanned) == 1
    index_root = tmp_path / "index"
    index_root.mkdir()
    fiv._save_degraded_ledger(index_root, {"version": 2, "docs": {
        "documents::001Og": {
            "reasons": ["vision_sidecar_failed:blocked_on_upstream"],
            "attempts": 0,
            "blocked_attempts": 3,
            "change_key": fiv._change_key(scanned[0]),
            "last_attempt_at": 1.0,
        }
    }})
    config = _terminal_cap_flow_config(root, index_root)
    store = MagicMock()
    store.list_doc_ids.return_value = []
    store.list_doc_mtimes.return_value = {}
    store.list_doc_change_hashes.return_value = {}
    store.count_chunks.return_value = 0
    store.fts_available.return_value = True
    store.vector_index_available.return_value = True
    store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}
    taxonomy = MagicMock()
    taxonomy.count.return_value = 0

    with patch("flow_index_vault.load_config", return_value=config), \
         patch("flow_index_vault.get_run_logger", return_value=logging.getLogger("test")), \
         patch("flow_index_vault.open_store_with_recovery", return_value=store), \
         patch("flow_index_vault.build_embed_provider", return_value=MagicMock()), \
         patch("flow_index_vault.build_ocr_provider", return_value=None), \
         patch("flow_index_vault.build_media_provider", return_value=None), \
         patch("core.taxonomy.load_taxonomy_store", return_value=taxonomy), \
         patch("flow_index_vault.process_doc_task") as process, \
         patch("flow_index_vault.delete_docs_task"), \
         patch("flow_index_vault.index_stats_task"), \
         patch("flow_index_vault.write_index_metadata_task"):
        fiv.index_vault_flow.fn("dummy.yaml")

    process.assert_not_called()
    assert "parked at terminal cap" in caplog.text
    assert "vision_sidecar_failed:blocked_on_upstream" in caplog.text
    assert "will self-heal next run" not in caplog.text


def test_unchanged_terminal_cap_set_is_not_re_reported_every_run(tmp_path, caplog):
    """#2101: a terminal cap is a standing state, so only its transitions are
    ERRORs. Two consecutive runs over an unchanged ledger used to emit the
    byte-identical 'parked at terminal cap' ERROR twice (117 of 118 ERROR
    lines in a 24h production window)."""
    root = tmp_path / "documents"
    root.mkdir()
    artifact = root / "photo.jpg.vl@001Og@.json"
    artifact.write_text(
        '{"server":"qwen3-vl","tool":"vl_describe",'
        '"error":"provider offline","issue":{"kind":"offline"}}'
    )
    scanned = scan_vault_task.fn(root, ["**/*.json"], [])
    index_root = tmp_path / "index"
    index_root.mkdir()
    fiv._save_degraded_ledger(index_root, {"version": 2, "docs": {
        "documents::001Og": {
            "reasons": ["vision_sidecar_failed:blocked_on_upstream"],
            "attempts": 0,
            "blocked_attempts": 3,
            "change_key": fiv._change_key(scanned[0]),
            "last_attempt_at": 1.0,
        }
    }})
    config = _terminal_cap_flow_config(root, index_root)
    store = MagicMock()
    store.list_doc_ids.return_value = []
    store.list_doc_mtimes.return_value = {}
    store.list_doc_change_hashes.return_value = {}
    store.count_chunks.return_value = 0
    store.fts_available.return_value = True
    taxonomy = MagicMock()
    taxonomy.count.return_value = 0

    caplog.set_level(logging.INFO)
    with patch("flow_index_vault.load_config", return_value=config), \
         patch("flow_index_vault.get_run_logger", return_value=logging.getLogger("test")), \
         patch("flow_index_vault.open_store_with_recovery", return_value=store), \
         patch("flow_index_vault.build_embed_provider", return_value=MagicMock()), \
         patch("flow_index_vault.build_ocr_provider", return_value=None), \
         patch("flow_index_vault.build_media_provider", return_value=None), \
         patch("core.taxonomy.load_taxonomy_store", return_value=taxonomy), \
         patch("flow_index_vault.process_doc_task"), \
         patch("flow_index_vault.delete_docs_task"), \
         patch("flow_index_vault.index_stats_task"), \
         patch("flow_index_vault.write_index_metadata_task"):
        fiv.index_vault_flow.fn("dummy.yaml")
        fiv.index_vault_flow.fn("dummy.yaml")

    parked_errors = [
        record for record in caplog.records
        if record.levelno == logging.ERROR
        and "parked at terminal cap" in record.getMessage()
    ]
    assert len(parked_errors) == 1, [r.getMessage() for r in parked_errors]
    # The per-run INFO summary still carries the standing count.
    assert len([
        record for record in caplog.records
        if "Degraded ledger: 1 entries" in record.getMessage()
    ]) == 2


def test_terminal_cap_set_change_re_reports(tmp_path, caplog):
    """Entering, changing or leaving the terminal set must still be an ERROR."""
    root = tmp_path / "documents"
    root.mkdir()
    for name in ("photo.jpg.vl@001Og@.json", "scan.jpg.vl@001Oo@.json"):
        (root / name).write_text(
            '{"server":"qwen3-vl","tool":"vl_describe",'
            '"error":"provider offline","issue":{"kind":"offline"}}'
        )
    # scan_vault_task yields bare rel_path ids; the flow namespaces them later.
    scanned = {
        "documents::" + str(r["doc_id"]).split("@")[1]: r
        for r in scan_vault_task.fn(root, ["**/*.json"], [])
    }
    index_root = tmp_path / "index"
    index_root.mkdir()

    def park(*doc_ids):
        fiv._save_degraded_ledger(index_root, {"version": 2, "docs": {
            doc_id: {
                "reasons": ["vision_sidecar_failed:blocked_on_upstream"],
                "attempts": 0,
                "blocked_attempts": 3,
                "change_key": fiv._change_key(scanned[doc_id]),
                "last_attempt_at": 1.0,
            }
            for doc_id in doc_ids
        }})

    config = _terminal_cap_flow_config(root, index_root)
    store = MagicMock()
    store.list_doc_ids.return_value = []
    store.list_doc_mtimes.return_value = {}
    store.list_doc_change_hashes.return_value = {}
    store.count_chunks.return_value = 0
    store.fts_available.return_value = True
    taxonomy = MagicMock()
    taxonomy.count.return_value = 0

    caplog.set_level(logging.INFO)
    with patch("flow_index_vault.load_config", return_value=config), \
         patch("flow_index_vault.get_run_logger", return_value=logging.getLogger("test")), \
         patch("flow_index_vault.open_store_with_recovery", return_value=store), \
         patch("flow_index_vault.build_embed_provider", return_value=MagicMock()), \
         patch("flow_index_vault.build_ocr_provider", return_value=None), \
         patch("flow_index_vault.build_media_provider", return_value=None), \
         patch("core.taxonomy.load_taxonomy_store", return_value=taxonomy), \
         patch("flow_index_vault.process_doc_task"), \
         patch("flow_index_vault.delete_docs_task"), \
         patch("flow_index_vault.index_stats_task"), \
         patch("flow_index_vault.write_index_metadata_task"):
        park("documents::001Og")
        fiv.index_vault_flow.fn("dummy.yaml")       # enters  -> ERROR
        park("documents::001Og", "documents::001Oo")
        fiv.index_vault_flow.fn("dummy.yaml")       # changes -> ERROR
        park("documents::001Og", "documents::001Oo")
        fiv.index_vault_flow.fn("dummy.yaml")       # unchanged -> silent
        fiv._save_degraded_ledger(index_root, {"version": 2, "docs": {}})
        fiv.index_vault_flow.fn("dummy.yaml")       # leaves  -> reported

    parked_errors = [
        record for record in caplog.records
        if record.levelno == logging.ERROR
        and "parked at terminal cap" in record.getMessage()
    ]
    assert len(parked_errors) == 2
    assert "documents::001Oo" in parked_errors[1].getMessage()
    assert any(
        "Terminal cap cleared" in record.getMessage()
        for record in caplog.records
    )


def test_unchanged_permanent_skip_set_is_not_re_warned_every_run(tmp_path, caplog):
    """#2101 acceptance: the `corrupt_mangled_binary` permanent-skip WARNING
    follows the terminal cap's rule — byte-identical on 116 of 116 runs
    before, one announcement per transition after."""
    import json

    root = tmp_path / "documents"
    root.mkdir()
    (root / "note.json").write_text('{"body": "fine"}')
    index_root = tmp_path / "index"
    index_root.mkdir()
    (index_root / "skip_docs.json").write_text(json.dumps({"docs": {
        "documents::001sp": {
            "reasons": ["corrupt_mangled_binary"],
            "change_key": "h1",
            "skipped_at": 1000.0,
        }
    }}))
    config = _terminal_cap_flow_config(root, index_root)
    store = MagicMock()
    store.list_doc_ids.return_value = []
    store.list_doc_mtimes.return_value = {}
    store.list_doc_change_hashes.return_value = {}
    store.count_chunks.return_value = 0
    store.fts_available.return_value = True
    taxonomy = MagicMock()
    taxonomy.count.return_value = 0

    caplog.set_level(logging.INFO)
    with patch("flow_index_vault.load_config", return_value=config), \
         patch("flow_index_vault.get_run_logger", return_value=logging.getLogger("test")), \
         patch("flow_index_vault.open_store_with_recovery", return_value=store), \
         patch("flow_index_vault.build_embed_provider", return_value=MagicMock()), \
         patch("flow_index_vault.build_ocr_provider", return_value=None), \
         patch("flow_index_vault.build_media_provider", return_value=None), \
         patch("core.taxonomy.load_taxonomy_store", return_value=taxonomy), \
         patch("flow_index_vault.process_doc_task"), \
         patch("flow_index_vault.delete_docs_task"), \
         patch("flow_index_vault.index_stats_task"), \
         patch("flow_index_vault.write_index_metadata_task"):
        fiv.index_vault_flow.fn("dummy.yaml")
        fiv.index_vault_flow.fn("dummy.yaml")

    warnings = [
        record for record in caplog.records
        if "permanent actionable skips" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "documents::001sp" in warnings[0].getMessage()


def test_taxonomy_usage_accumulator_flushes_once_serially():
    """Index workers queue taxonomy usage; one writer drains it after the batch."""
    accumulator = TaxonomyUsageAccumulator()
    accumulator.add("tag:urgent")
    accumulator.add("tag:urgent")
    accumulator.add("folder:Projects/Renovation")

    class FakeTaxonomyStore:
        def __init__(self):
            self.calls = []

        def increment_usage_many(self, counts):
            self.calls.append(dict(counts))

    taxonomy_store = FakeTaxonomyStore()
    logger = MagicMock()

    _flush_taxonomy_usage(taxonomy_store, accumulator, logger)

    assert taxonomy_store.calls == [
        {"folder:Projects/Renovation": 1, "tag:urgent": 2}
    ]
    assert accumulator.snapshot() == {}
    logger.warning.assert_not_called()


def test_taxonomy_usage_accumulator_retains_counts_when_flush_fails():
    accumulator = TaxonomyUsageAccumulator()
    accumulator.add("tag:urgent")

    class FailingTaxonomyStore:
        def increment_usage_many(self, counts):
            raise RuntimeError("taxonomy writer busy")

    logger = MagicMock()

    _RUNTIME.clear()
    _flush_taxonomy_usage(FailingTaxonomyStore(), accumulator, logger)

    assert accumulator.snapshot() == {"tag:urgent": 1}
    assert _RUNTIME["_warnings"] == ["taxonomy_usage_failed:taxonomy writer busy"]
    logger.warning.assert_called_once()


# --- _split_markdown_by_headings ---

def test_heading_split_no_headings():
    text = "Just some plain text\nwith multiple lines."
    sections = _split_markdown_by_headings(text)
    assert len(sections) == 1
    assert sections[0][0] == ""
    assert "plain text" in sections[0][1]


def test_heading_split_single_heading():
    text = "# Title\nSome content here."
    sections = _split_markdown_by_headings(text)
    assert len(sections) == 1
    assert sections[0][0] == "Title"
    assert "# Title" in sections[0][1]


def test_heading_split_hierarchy():
    text = "Preamble\n\n# Intro\nIntro text\n\n## Setup\nSetup text\n\n### Prereqs\nPrereq list\n\n## Config\nConfig text"
    sections = _split_markdown_by_headings(text)
    assert len(sections) == 5
    assert sections[0] == ("", "Preamble")
    assert sections[1][0] == "Intro"
    assert sections[2][0] == "Intro > Setup"
    assert sections[3][0] == "Intro > Setup > Prereqs"
    assert sections[4][0] == "Intro > Config"


def test_heading_split_h2_resets_h3():
    text = "# A\ntext\n## B\ntext\n### C\ntext\n## D\ntext"
    sections = _split_markdown_by_headings(text)
    breadcrumbs = [s[0] for s in sections]
    assert "A > B > C" in breadcrumbs
    assert "A > D" in breadcrumbs


# --- _build_chunk_context ---

def test_context_basic():
    """Header includes title; excludes type/folder/tags/author to stay lean."""
    meta = {"title": "Report", "source_type": "pdf", "folder": "2-Area", "tags": "tax,2023"}
    ctx = _build_chunk_context(meta)
    assert ctx.startswith("[")
    assert "Document: Report" in ctx
    assert ctx.endswith("\n\n")
    # These should NOT be in the header (kept lean for FTS quality)
    assert "Type:" not in ctx
    assert "Folder:" not in ctx
    assert "Tags:" not in ctx


def test_context_with_page():
    meta = {"title": "Report", "source_type": "pdf"}
    ctx = _build_chunk_context(meta, page=5)
    assert "Page: 5" in ctx


def test_context_with_section():
    meta = {"title": "Note", "source_type": "md"}
    ctx = _build_chunk_context(meta, section="Setup > Prerequisites")
    assert "Section: Setup > Prerequisites" in ctx


def test_context_empty_meta():
    ctx = _build_chunk_context({})
    assert ctx == ""


def test_context_with_topics():
    meta = {"title": "Report", "source_type": "pdf", "enr_topics": "soil analysis, foundation design"}
    ctx = _build_chunk_context(meta)
    assert "Topics: soil analysis, foundation design" in ctx


def test_context_with_summary():
    meta = {"title": "Report", "source_type": "pdf", "enr_summary": "A geotechnical report."}
    ctx = _build_chunk_context(meta)
    assert "Summary: A geotechnical report." in ctx
    lines = ctx.strip().split("\n")
    assert len(lines) == 2
    assert lines[1] == "Summary: A geotechnical report."


def test_context_no_summary_no_extra_line():
    meta = {"title": "Report", "source_type": "pdf", "enr_summary": ""}
    ctx = _build_chunk_context(meta)
    assert "Summary" not in ctx


def test_context_excludes_description():
    """Description is stored in metadata columns, not in chunk header."""
    meta = {"title": "Report", "source_type": "pdf", "description": "A detailed geotechnical study."}
    ctx = _build_chunk_context(meta)
    assert "Description" not in ctx


def test_context_excludes_author():
    """Author is stored in metadata columns, not in chunk header."""
    meta = {"title": "Report", "source_type": "pdf", "author": "Dan Park"}
    ctx = _build_chunk_context(meta)
    assert "Author" not in ctx


def test_context_only_title_topics_summary():
    """Full example: header has title + topics bracket line, then summary."""
    meta = {"title": "Report", "source_type": "pdf", "folder": "2-Area",
            "enr_topics": "geotechnical", "enr_summary": "Findings."}
    ctx = _build_chunk_context(meta)
    assert "Document: Report" in ctx
    assert "Topics: geotechnical" in ctx
    assert "Summary: Findings." in ctx
    # Excluded metadata
    assert "Folder:" not in ctx
    assert "Type:" not in ctx


# --- _split_section ---

class _FakeSplitter:
    """Mimics SentenceSplitter: returns the text as one chunk if short enough."""
    def __init__(self, max_chars=100):
        self._max = max_chars

    def split_text(self, text):
        if len(text) <= self._max:
            return [text]
        chunks = []
        for i in range(0, len(text), self._max):
            chunks.append(text[i:i + self._max])
        return chunks


class _FakeSemanticSplitter:
    """Mimics SemanticSplitterNodeParser: splits text at double-newlines."""
    def get_nodes_from_documents(self, docs):
        from types import SimpleNamespace
        text = docs[0].text
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        return [SimpleNamespace(text=p) for p in parts]


def test_split_section_no_semantic():
    """Without semantic splitter, falls back to SentenceSplitter."""
    splitter = _FakeSplitter(max_chars=50)
    chunks = _split_section("short text", splitter)
    assert chunks == ["short text"]


def test_split_section_below_threshold():
    """Text below threshold uses SentenceSplitter even if semantic is available."""
    splitter = _FakeSplitter(max_chars=50)
    semantic = _FakeSemanticSplitter()
    chunks = _split_section("short text", splitter, semantic, semantic_threshold=1000)
    assert chunks == ["short text"]


def test_split_section_above_threshold():
    """Text above threshold uses semantic splitter then SentenceSplitter."""
    long_text = "Topic one about animals. " * 20 + "\n\n" + "Topic two about machines. " * 20
    splitter = _FakeSplitter(max_chars=200)
    semantic = _FakeSemanticSplitter()
    chunks = _split_section(long_text, splitter, semantic, semantic_threshold=100)
    assert len(chunks) >= 2
    assert any("animals" in c for c in chunks)
    assert any("machines" in c for c in chunks)


def test_document_chunk_budget_caps_and_reports_degradation():
    logger = MagicMock()
    fiv.begin_degradation_capture()
    budget = fiv._DocumentChunkBudget("comm_messages::mail/large", 2, logger)

    assert budget.take(["one", "two", "three"]) == ["one", "two"]
    assert budget.take(["four"]) == []

    logger.warning.assert_called_once()
    assert [item.reason for item in fiv.collect_degradations()] == [
        "chunk_expansion_limited"
    ]


# --- process_doc_task communication context ---


def test_index_flow_builds_context_provider_from_scanned_records():
    from communication_context import (
        build_context_provider_from_records,
        communication_item_from_record,
    )
    from sources.base import SourceRecord

    records = [
        {
            "doc_id": "comm::1",
            "source_name": "comm",
            "source_type": "pg_message",
            "rel_path": "zoho/1",
        },
        {
            "doc_id": "comm::2",
            "source_name": "comm",
            "source_type": "pg_message",
            "rel_path": "zoho/2",
        },
    ]
    source_records = {
        "comm::1": SourceRecord(
            doc_id="1",
            source_type="pg_message",
            natural_key="zoho/1",
            mtime=1.0,
            size=6,
            metadata={
                "_text": "Unit E",
                "source": "zoho_cliq",
                "source_message_id": "s1",
                "message_id": "1",
                "channel_id": "chan",
                "sent_at": "2026-01-01T10:00:00Z",
                "sender": "A",
            },
        ),
        "comm::2": SourceRecord(
            doc_id="2",
            source_type="pg_message",
            natural_key="zoho/2",
            mtime=2.0,
            size=9,
            metadata={
                "_text": "Also this",
                "source": "zoho_cliq",
                "source_message_id": "s2",
                "message_id": "2",
                "channel_id": "chan",
                "sent_at": "2026-01-01T10:00:10Z",
                "sender": "A",
            },
        ),
    }

    provider = build_context_provider_from_records(records, source_records, {})
    assert provider is not None

    item = communication_item_from_record(
        records[1],
        source_records["comm::2"].metadata,
    )
    assert item is not None
    envelope = provider.get_context_envelope(item)

    assert envelope.nearest_nonempty_before.text == "Unit E"


def test_process_doc_task_passes_context_to_enrichment(monkeypatch):
    """Communication context reaches enrichment and stored metadata."""
    from communication_context import (
        CommunicationMessage,
        ContextEnvelope,
    )
    from extractors import ExtractionResult
    from flow_index_vault import process_doc_task
    from sources.base import SourceRecord

    captured = {}

    class FakeSource:
        name = "documents"

        def extract(self, record):
            return ExtractionResult.from_text("image description", frontmatter={})

    class FakeProvider:
        def get_context_envelope(self, item):
            captured["item"] = item
            return ContextEnvelope(
                primary_item=item,
                same_channel_before=[
                    CommunicationMessage(
                        message_id="m1",
                        source_message_id="src-m1",
                        sender="Joycelyn",
                        sent_at="2026-01-01T10:00:00Z",
                        text="This is for Unit E",
                    )
                ],
                same_channel_after=[
                    CommunicationMessage(
                        message_id="m3",
                        sent_at="2026-01-01T10:00:03Z",
                        text="",
                    )
                ],
            )

    class FakeStore:
        def upsert_nodes(self, nodes):
            captured["metadata"] = nodes[0].metadata

    class FakeEmbed:
        def embed_texts(self, texts):
            return [[0.1] * 768 for _ in texts]

    def fake_enrich_document(*args, **kwargs):
        captured["context_text"] = kwargs.get("context_text", "")
        return {
            "enr_summary": "summary",
            "enr_doc_type": "image",
            "enr_entities_people": "",
            "enr_entities_places": "",
            "enr_entities_orgs": "",
            "enr_entities_dates": "",
            "enr_topics": "",
            "enr_keywords": "",
            "enr_key_facts": "",
            "enr_suggested_tags": "",
            "enr_suggested_folder": "",
            "enr_importance": "0.5",
            "enr_atomic_entities_people": "",
            "enr_atomic_entities_places": "",
            "enr_atomic_entities_orgs": "",
            "enr_atomic_entities_dates": "",
            "enr_atomic_topics": "",
            "enr_context_entities_people": "",
            "enr_context_entities_places": "Unit E",
            "enr_context_entities_orgs": "",
            "enr_context_entities_dates": "",
            "enr_context_topics": "",
            "enr_context_key_facts": "",
            "enr_context_relationship": "batch_label",
            "enr_context_confidence": "high",
            "enr_context_source_message_ids": "m1",
            "enr_context_warning": "",
        }

    monkeypatch.setattr("flow_index_vault.enrich_document", fake_enrich_document)
    monkeypatch.setattr("flow_index_vault.get_run_logger", lambda: MagicMock())
    _RUNTIME.clear()
    _RUNTIME.update(
        {
            "store": FakeStore(),
            "embed_provider": FakeEmbed(),
            "splitter": _FakeSplitter(),
            "config": {},
            "sources_by_name": {"documents": FakeSource()},
            "source_records_by_ns_doc_id": {
                "documents::photo": SourceRecord(
                    doc_id="photo",
                    source_type="img",
                    natural_key="photo.jpg",
                    mtime=1.0,
                    size=10,
                    metadata={
                        "source": "zoho_cliq",
                        "channel_id": "chan",
                        "sent_at": "2026-01-01T10:00:01Z",
                        "message_id": "m2",
                    },
                )
            },
            "communication_context_provider": FakeProvider(),
            "llm_generator": object(),
        }
    )

    process_doc_task.fn(
        {
            "doc_id": "documents::photo",
            "rel_path": "photo.jpg",
            "mtime": 1.0,
            "size": 10,
            "source_type": "img",
            "source_name": "documents",
        }
    )

    assert captured["item"].origin_source == "zoho_cliq"
    assert "BEFORE" in captured["context_text"]
    assert "This is for Unit E" in captured["context_text"]
    assert "message_id=m1" in captured["context_text"]
    assert captured["metadata"]["enr_context_entities_places"] == "Unit E"
    assert captured["metadata"]["enr_context_confidence"] == "high"
    assert captured["metadata"]["context_before_message_ids"] == "m1"
    assert captured["metadata"]["context_nearest_before_message_id"] == "m1"


def test_process_doc_task_embeds_conversation_context_into_search_text(monkeypatch):
    """Attachment context gets its own short searchable chunk.

    Context remains in the media-content chunk for hybrid queries, while the
    short context chunk prevents long descriptions from diluting exact nearby
    message searches.
    """
    from communication_context import CommunicationMessage, ContextEnvelope
    from doc_enrichment import empty_enrichment
    from extractors import ExtractionResult
    from flow_index_vault import process_doc_task
    from sources.base import SourceRecord

    captured = {}

    class FakeSource:
        name = "documents"

        def extract(self, record):
            return ExtractionResult.from_text("image description", frontmatter={})

    class FakeProvider:
        def get_context_envelope(self, item):
            return ContextEnvelope(
                primary_item=item,
                same_channel_before=[
                    CommunicationMessage(
                        message_id="m1",
                        source_message_id="src-m1",
                        sender="Rafael",
                        sent_at="2026-07-20T12:21:57Z",
                        text="16 N Main Phillipsburg NJ 08865",
                    )
                ],
                same_channel_after=[],
            )

    class FakeStore:
        def upsert_nodes(self, nodes):
            captured["node_texts"] = [n.text for n in nodes]
            captured["nodes"] = [
                ((n.metadata or {}).get("loc", ""), n.text) for n in nodes
            ]

    class FakeEmbed:
        def embed_texts(self, texts):
            captured.setdefault("embedded", []).extend(texts)
            return [[0.1] * 768 for _ in texts]

    monkeypatch.setattr(
        "flow_index_vault.enrich_document", lambda *a, **k: dict(empty_enrichment())
    )
    monkeypatch.setattr("flow_index_vault.get_run_logger", lambda: MagicMock())
    _RUNTIME.clear()
    _RUNTIME.update(
        {
            "store": FakeStore(),
            "embed_provider": FakeEmbed(),
            "splitter": _FakeSplitter(),
            "config": {},
            "sources_by_name": {"documents": FakeSource()},
            "source_records_by_ns_doc_id": {
                "documents::photo": SourceRecord(
                    doc_id="photo",
                    source_type="img",
                    natural_key="photo.jpg",
                    mtime=1.0,
                    size=10,
                    metadata={
                        "source": "zoho_cliq",
                        "channel_id": "chan",
                        "sent_at": "2026-07-20T12:22:01Z",
                        "message_id": "m2",
                    },
                )
            },
            "communication_context_provider": FakeProvider(),
            "llm_generator": object(),
        }
    )

    process_doc_task.fn(
        {
            "doc_id": "documents::photo",
            "rel_path": "photo.jpg",
            "mtime": 1.0,
            "size": 10,
            "source_type": "img",
            "source_name": "documents",
        }
    )

    # The neighbor message text must be embedded and stored — i.e. genuinely
    # searchable, not just fed to the enrichment LLM.
    assert any("16 N Main" in t for t in captured["embedded"])
    assert any("16 N Main" in t for t in captured["node_texts"])

    context_nodes = [
        text for loc, text in captured["nodes"] if loc == "context:c:0"
    ]
    assert len(context_nodes) == 1
    assert "Image attachment" in context_nodes[0]
    assert "16 N Main Phillipsburg NJ 08865" in context_nodes[0]


def test_process_doc_task_indexes_context_when_media_policy_skips_body(monkeypatch):
    """Oversized media remains searchable through same-channel before/after text."""
    from communication_context import CommunicationMessage, ContextEnvelope
    from doc_enrichment import empty_enrichment
    from extractors import (
        ExtractionResult,
        begin_degradation_capture,
        collect_skips,
        note_skip,
    )
    from flow_index_vault import process_doc_task
    from sources.base import SourceRecord

    captured = {}

    class FakeSource:
        name = "documents"

        def extract(self, record):
            note_skip("media_policy_rejected")
            return ExtractionResult.from_text("", frontmatter={"media_type": "video"})

    class FakeProvider:
        def get_context_envelope(self, item):
            return ContextEnvelope(
                primary_item=item,
                same_channel_before=[
                    CommunicationMessage(
                        message_id="before",
                        source_message_id="src-before",
                        sender="Rafael",
                        sent_at="2026-07-20T12:21:57Z",
                        text="16 N Main Phillipsburg NJ 08865",
                    )
                ],
                same_channel_after=[
                    CommunicationMessage(
                        message_id="after",
                        source_message_id="src-after",
                        sender="Rafael",
                        sent_at="2026-07-20T12:23:11Z",
                        text="I turned the flash on because there is no electric",
                    )
                ],
            )

    class FakeStore:
        def upsert_nodes(self, nodes):
            captured["node_texts"] = [node.text for node in nodes]

    class FakeEmbed:
        def embed_texts(self, texts):
            captured["embedded"] = list(texts)
            return [[0.1] * 768 for _ in texts]

    monkeypatch.setattr(
        "flow_index_vault.enrich_document", lambda *a, **k: dict(empty_enrichment())
    )
    monkeypatch.setattr("flow_index_vault.get_run_logger", lambda: MagicMock())
    _RUNTIME.clear()
    _RUNTIME.update(
        {
            "store": FakeStore(),
            "embed_provider": FakeEmbed(),
            "splitter": _FakeSplitter(),
            "config": {},
            "sources_by_name": {"documents": FakeSource()},
            "source_records_by_ns_doc_id": {
                "documents::video": SourceRecord(
                    doc_id="video",
                    source_type="video",
                    natural_key="walkthrough.mp4",
                    mtime=1.0,
                    size=131_850_259,
                    metadata={
                        "source": "zoho_cliq",
                        "channel_id": "tenant-showings",
                        "sent_at": "2026-07-20T12:22:01Z",
                        "message_id": "video-message",
                    },
                )
            },
            "communication_context_provider": FakeProvider(),
        }
    )

    begin_degradation_capture()
    process_doc_task.fn(
        {
            "doc_id": "documents::video",
            "rel_path": "walkthrough.mp4",
            "mtime": 1.0,
            "size": 131_850_259,
            "source_type": "video",
            "source_name": "documents",
        }
    )

    assert any("16 N Main" in text for text in captured["embedded"])
    assert any("no electric" in text for text in captured["node_texts"])
    assert collect_skips() == ["media_policy_rejected"]


def test_process_doc_task_includes_attachment_message_body_in_enrichment(monkeypatch):
    """Same-message attachment captions become primary enrichment text."""
    from extractors import ExtractionResult
    from flow_index_vault import process_doc_task
    from sources.base import SourceRecord

    captured = {}

    class FakeSource:
        name = "documents"

        def extract(self, record):
            return ExtractionResult.from_text("image shows a kitchen wall", frontmatter={})

    class FakeStore:
        def upsert_nodes(self, nodes):
            captured["metadata"] = nodes[0].metadata

    class FakeEmbed:
        def embed_texts(self, texts):
            captured["embedded_text"] = texts[0]
            return [[0.1] * 768 for _ in texts]

    def fake_enrich_document(*args, **kwargs):
        captured["enrichment_text"] = kwargs["text"] if "text" in kwargs else args[0]
        return {
            "enr_summary": "summary",
            "enr_doc_type": "image",
            "enr_entities_people": "",
            "enr_entities_places": "",
            "enr_entities_orgs": "",
            "enr_entities_dates": "",
            "enr_topics": "",
            "enr_keywords": "",
            "enr_key_facts": "",
            "enr_suggested_tags": "",
            "enr_suggested_folder": "",
            "enr_importance": "0.5",
            "enr_atomic_entities_people": "",
            "enr_atomic_entities_places": "",
            "enr_atomic_entities_orgs": "",
            "enr_atomic_entities_dates": "",
            "enr_atomic_topics": "",
            "enr_context_entities_people": "",
            "enr_context_entities_places": "",
            "enr_context_entities_orgs": "",
            "enr_context_entities_dates": "",
            "enr_context_topics": "",
            "enr_context_key_facts": "",
            "enr_context_relationship": "",
            "enr_context_confidence": "",
            "enr_context_source_message_ids": "",
            "enr_context_warning": "",
        }

    monkeypatch.setattr("flow_index_vault.enrich_document", fake_enrich_document)
    monkeypatch.setattr("flow_index_vault.get_run_logger", lambda: MagicMock())
    _RUNTIME.clear()
    _RUNTIME.update(
        {
            "store": FakeStore(),
            "embed_provider": FakeEmbed(),
            "splitter": _FakeSplitter(),
            "config": {},
            "sources_by_name": {"documents": FakeSource()},
            "source_records_by_ns_doc_id": {
                "documents::photo": SourceRecord(
                    doc_id="photo",
                    source_type="img",
                    natural_key="photo.jpg",
                    mtime=1.0,
                    size=10,
                    metadata={
                        "message_body": "163 washington # 2",
                        "source": "zoho_cliq",
                        "channel_id": "chan",
                        "sent_at": "2026-05-05T19:30:00Z",
                        "message_id": "13579",
                    },
                )
            },
            "llm_generator": object(),
        }
    )

    process_doc_task.fn(
        {
            "doc_id": "documents::photo",
            "rel_path": "photo.jpg",
            "mtime": 1.0,
            "size": 10,
            "source_type": "img",
            "source_name": "documents",
        }
    )

    assert "Communication message/caption: 163 washington # 2" in captured["enrichment_text"]
    assert "Attachment content:" in captured["enrichment_text"]
    assert "image shows a kitchen wall" in captured["enrichment_text"]
    assert captured["metadata"]["message_body"] == "163 washington # 2"
    assert "163 washington # 2" in captured["embedded_text"]


def test_repair_communication_sidecars_writes_context_and_returns_doc_ids(tmp_path):
    import json
    import flow_index_vault as fiv
    from communication_context import CommunicationMessage, ContextEnvelope
    from sources.base import SourceRecord

    assert hasattr(fiv, "_repair_communication_sidecars")

    sidecar = tmp_path / "photo.json"
    sidecar.write_text(
        json.dumps(
            {
                "source": "zoho_cliq",
                "message": {"source_message_id": "photo-1"},
                "channel": {"source_channel_id": "chan-1"},
                "media": {"original_filename": "photo.jpg"},
            }
        )
    )
    scanned = [
        {
            "doc_id": "documents::photo",
            "source_name": "documents",
            "source_type": "img",
            "rel_path": "photo.jpg",
        }
    ]
    source_records = {
        "documents::photo": SourceRecord(
            doc_id="photo",
            source_type="img",
            natural_key="photo.jpg",
            mtime=1.0,
            size=10,
            metadata={
                "source": "zoho_cliq",
                "source_message_id": "photo-1",
                "source_channel_id": "chan-1",
                "sent_at": "2026-01-01T10:00:10Z",
                "sidecar_path": str(sidecar),
            },
        )
    }

    class FakeProvider:
        def get_context_envelope(self, item):
            assert item.channel_id == "chan-1"
            return ContextEnvelope(
                primary_item=item,
                same_channel_before=[
                    CommunicationMessage(
                        source_message_id="before-1",
                        text="before text",
                    )
                ],
            )

    repaired = fiv._repair_communication_sidecars(
        scanned,
        source_records,
        FakeProvider(),
    )

    updated = json.loads(sidecar.read_text())
    assert repaired == {"documents::photo"}
    assert updated["context"]["same_channel_before"][0]["text"] == "before text"


def test_refresh_repaired_sidecar_docs_uses_embedding_only_path(tmp_path, monkeypatch):
    import flow_index_vault as fiv
    from sources.base import SourceRecord

    sidecar = tmp_path / "photo.json"
    sidecar.write_text("{}")
    scanned = [{"doc_id": "documents::photo", "source_type": "img"}]
    records = {
        "documents::photo": SourceRecord(
            doc_id="photo",
            source_type="img",
            natural_key="photo.jpg",
            mtime=1.0,
            size=1,
            metadata={"sidecar_path": str(sidecar), "source": "chat"},
        )
    }
    store = MagicMock()
    embed = MagicMock()
    context = MagicMock(return_value="BEFORE MESSAGES\n[BEFORE] 482 #6")
    refresh = MagicMock(return_value={"documents::photo"})
    monkeypatch.setattr(fiv, "context_text_from_sidecar", context, raising=False)
    monkeypatch.setattr(fiv, "refresh_documents_context", refresh, raising=False)

    changed, failed = fiv._refresh_repaired_sidecar_docs(
        scanned,
        records,
        {"documents::photo"},
        store,
        embed,
    )

    assert (changed, failed) == (1, 0)
    context.assert_called_once_with(
        sidecar,
        doc_id="documents::photo",
        max_time_window_minutes=15,
    )
    refresh.assert_called_once_with(
        store,
        embed,
        {"documents::photo": "BEFORE MESSAGES\n[BEFORE] 482 #6"},
    )


def test_refresh_repaired_sidecar_docs_stops_at_budget_and_defers_rest(
    tmp_path, monkeypatch, caplog
):
    """#3760: an upstream sender-name flip repaired 558 sidecars at once and the
    serial re-embed (8-12 s/doc) held new-message processing for ~2 h. The phase
    stops at its time budget and hands the unrefreshed docs to the next run."""
    import flow_index_vault as fiv
    from sources.base import SourceRecord

    doc_ids = [f"documents::photo-{index}" for index in range(5)]
    scanned = [{"doc_id": doc_id, "source_type": "img"} for doc_id in doc_ids]
    records = {}
    for doc_id in doc_ids:
        sidecar = tmp_path / f"{doc_id.split('::')[1]}.json"
        sidecar.write_text("{}")
        records[doc_id] = SourceRecord(
            doc_id=doc_id.split("::")[1],
            source_type="img",
            natural_key=f"{doc_id}.jpg",
            mtime=1.0,
            size=1,
            metadata={"sidecar_path": str(sidecar), "source": "chat"},
        )

    now = [0.0]
    refreshed = []

    def slow_refresh(store, embed, contexts):
        refreshed.extend(contexts)
        now[0] += 120.0  # default budget is 300 s
        return set(contexts)

    monkeypatch.setattr(fiv.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        fiv, "context_text_from_sidecar", MagicMock(return_value="BEFORE MESSAGES")
    )
    monkeypatch.setattr(fiv, "refresh_documents_context", slow_refresh)
    monkeypatch.setitem(fiv._RUNTIME, "context_refresh_deferred", set())

    with caplog.at_level(logging.INFO):
        changed, failed = fiv._refresh_repaired_sidecar_docs(
            scanned,
            records,
            set(doc_ids),
            MagicMock(),
            MagicMock(),
            batch_size=1,
        )

    assert (changed, failed) == (3, 0)
    assert refreshed == doc_ids[:3]
    assert fiv._RUNTIME["context_refresh_deferred"] == set(doc_ids[3:])
    assert "deferring 2 to the next run" in caplog.text


def test_refresh_repaired_sidecar_docs_embeds_and_commits_once_per_batch(
    tmp_path, monkeypatch
):
    """#3775: the refresh paid one embedding round trip and one Lance commit
    per doc. On the live route a single-input embed costs 0.6-8.8 s while a
    50-input call costs ~7 s, so 558 docs took ~2 h. A batch of docs is
    embedded in one call and written in one Lance commit."""
    import lance
    from lancedb_store import LanceDBStore
    from sources.base import SourceRecord
    from tests.test_store import _make_node

    index_root = tmp_path / "index"
    store = LanceDBStore(index_root, "chunks")
    doc_ids = [f"documents::photo-{index}" for index in range(5)]
    store.upsert_nodes(
        [_make_node(doc_id, "img:c:0", f"photo {doc_id}", [0.1] * 768) for doc_id in doc_ids]
    )
    records = {}
    for doc_id in doc_ids:
        sidecar = tmp_path / f"{doc_id.split('::')[1]}.json"
        sidecar.write_text("{}")
        records[doc_id] = SourceRecord(
            doc_id=doc_id.split("::")[1],
            source_type="img",
            natural_key=f"{doc_id}.jpg",
            mtime=1.0,
            size=1,
            metadata={"sidecar_path": str(sidecar), "source": "chat"},
        )
    embed = MagicMock()
    embed.embed_texts.side_effect = lambda texts: [[0.2] * 768 for _ in texts]
    monkeypatch.setattr(
        fiv, "context_text_from_sidecar", MagicMock(return_value="BEFORE: 482 #6")
    )
    version_before = lance.dataset(str(index_root / "chunks.lance")).version

    changed, failed = fiv._refresh_repaired_sidecar_docs(
        [{"doc_id": doc_id, "source_type": "img"} for doc_id in doc_ids],
        records,
        set(doc_ids),
        store,
        embed,
    )

    assert (changed, failed) == (5, 0)
    assert embed.embed_texts.call_count == 1
    assert len(embed.embed_texts.call_args.args[0]) == 5
    assert lance.dataset(str(index_root / "chunks.lance")).version == version_before + 1
    for doc_id in doc_ids:
        assert store.get_chunk(doc_id, "img:c:0").text == (
            f"photo {doc_id}\n\n[Conversation context]\nBEFORE: 482 #6"
        )


def test_refresh_repaired_sidecar_docs_isolates_a_failing_doc_in_its_batch(
    tmp_path, monkeypatch
):
    """One doc that the provider rejects must not fail the rest of its batch."""
    import flow_index_vault as fiv
    from sources.base import SourceRecord

    doc_ids = ["documents::a", "documents::bad", "documents::c"]
    records = {}
    for doc_id in doc_ids:
        sidecar = tmp_path / f"{doc_id.split('::')[1]}.json"
        sidecar.write_text("{}")
        records[doc_id] = SourceRecord(
            doc_id=doc_id.split("::")[1],
            source_type="img",
            natural_key=f"{doc_id}.jpg",
            mtime=1.0,
            size=1,
            metadata={"sidecar_path": str(sidecar), "source": "chat"},
        )

    def refresh(store, embed, contexts):
        if "documents::bad" in contexts:
            raise RuntimeError("provider rejected input")
        return set(contexts)

    monkeypatch.setattr(
        fiv, "context_text_from_sidecar", MagicMock(return_value="BEFORE MESSAGES")
    )
    monkeypatch.setattr(fiv, "refresh_documents_context", refresh)

    changed, failed = fiv._refresh_repaired_sidecar_docs(
        [{"doc_id": doc_id, "source_type": "img"} for doc_id in doc_ids],
        records,
        set(doc_ids),
        MagicMock(),
        MagicMock(),
    )

    assert (changed, failed) == (2, 1)


def _context_refresh_inputs(tmp_path, names):
    from sources.base import SourceRecord

    doc_ids = [f"documents::{name}" for name in names]
    records = {}
    for doc_id in doc_ids:
        sidecar = tmp_path / f"{doc_id.split('::')[1]}.json"
        sidecar.write_text("{}")
        records[doc_id] = SourceRecord(
            doc_id=doc_id.split("::")[1],
            source_type="img",
            natural_key=f"{doc_id}.jpg",
            mtime=1.0,
            size=1,
            metadata={"sidecar_path": str(sidecar), "source": "chat"},
        )
    scanned = [{"doc_id": doc_id, "source_type": "img"} for doc_id in doc_ids]
    return doc_ids, scanned, records


def test_refresh_repaired_sidecar_docs_defers_batches_during_provider_outage(
    tmp_path, monkeypatch
):
    """A transient failure fails every doc alike: retrying each doc alone would
    pay one retry ladder per doc and blow the #3760 budget, then drop the docs.
    The batch goes to the next run's ledger instead."""
    from core.resilience import TransientError

    doc_ids, scanned, records = _context_refresh_inputs(
        tmp_path, [f"d{index}" for index in range(7)]
    )
    calls = []

    def refresh(store, embed, contexts):
        calls.append(set(contexts))
        raise TransientError("provider 503")

    monkeypatch.setattr(fiv, "_RUNTIME", {})
    monkeypatch.setattr(
        fiv, "context_text_from_sidecar", MagicMock(return_value="BEFORE MESSAGES")
    )
    monkeypatch.setattr(fiv, "refresh_documents_context", refresh)

    changed, failed = fiv._refresh_repaired_sidecar_docs(
        scanned, records, set(doc_ids), MagicMock(), MagicMock(), batch_size=3
    )

    assert (changed, failed) == (0, 0)
    assert len(calls) == 3
    assert fiv._RUNTIME["context_refresh_deferred"] == set(doc_ids)


def test_refresh_repaired_sidecar_docs_per_doc_retry_stops_at_transient_failure(
    tmp_path, monkeypatch
):
    """A permanent batch failure retries docs one by one; once the provider
    fails transiently, the untried rest of the batch is deferred, not failed."""
    from core.resilience import TransientError

    doc_ids, scanned, records = _context_refresh_inputs(
        tmp_path, ["a", "bad", "c", "d"]
    )
    calls = []

    def refresh(store, embed, contexts):
        calls.append(set(contexts))
        if "documents::bad" in contexts:
            raise RuntimeError("provider rejected input")
        if contexts.keys() == {"documents::c"}:
            raise TransientError("provider 503")
        return set(contexts)

    monkeypatch.setattr(fiv, "_RUNTIME", {})
    monkeypatch.setattr(
        fiv, "context_text_from_sidecar", MagicMock(return_value="BEFORE MESSAGES")
    )
    monkeypatch.setattr(fiv, "refresh_documents_context", refresh)

    changed, failed = fiv._refresh_repaired_sidecar_docs(
        scanned, records, set(doc_ids), MagicMock(), MagicMock()
    )

    assert (changed, failed) == (1, 1)
    assert {"documents::d"} not in calls
    assert fiv._RUNTIME["context_refresh_deferred"] == {
        "documents::c",
        "documents::d",
    }


def test_context_refresh_candidates_carry_deferred_docs_to_next_run(tmp_path):
    import flow_index_vault as fiv

    fiv._save_context_refresh_pending(tmp_path, {"documents::a", "documents::gone"})
    pending = fiv._load_context_refresh_pending(tmp_path)

    assert pending == {"documents::a", "documents::gone"}
    # Carried-over docs join this run's repairs; docs that left the store or
    # are fully reprocessed this run (fresh context) drop out.
    assert fiv._context_refresh_candidates(
        repaired={"documents::b", "documents::c"},
        pending=pending,
        stored_doc_ids={"documents::a", "documents::b", "documents::c"},
        full_processing_doc_ids={"documents::c"},
    ) == {"documents::a", "documents::b"}

    (tmp_path / "context_refresh_pending.json").write_text("not json")
    assert fiv._load_context_refresh_pending(tmp_path) == set()


@pytest.mark.parametrize(
    ("insert_doc_ids", "expected_write_mode"),
    [
        ({"documents::photo"}, "insert"),
        (set(), "upsert"),
    ],
)
def test_process_doc_task_queues_taxonomy_usage_without_worker_write(
    monkeypatch, insert_doc_ids, expected_write_mode
):
    """Document workers queue taxonomy usage instead of writing taxonomy.lance."""
    from extractors import ExtractionResult
    from flow_index_vault import process_doc_task
    from sources.base import SourceRecord

    captured = {}
    accumulator = TaxonomyUsageAccumulator()

    class FakeSource:
        name = "documents"

        def extract(self, record):
            return ExtractionResult.from_text("renovation photo", frontmatter={})

    class FakeStore:
        def upsert_nodes(self, nodes):
            captured["write_mode"] = "upsert"
            captured["metadata"] = nodes[0].metadata

        def insert_nodes(self, nodes, *, known_absent=False):
            captured["write_mode"] = "insert"
            captured["known_absent"] = known_absent
            captured["metadata"] = nodes[0].metadata

    class FakeEmbed:
        def embed_texts(self, texts):
            return [[0.1] * 768 for _ in texts]

    def fake_enrich_document(*args, **kwargs):
        captured["record_taxonomy_usage"] = kwargs.get("record_taxonomy_usage")
        return {
            "enr_summary": "",
            "enr_doc_type": "image",
            "enr_entities_people": "",
            "enr_entities_places": "",
            "enr_entities_orgs": "",
            "enr_entities_dates": "",
            "enr_topics": "",
            "enr_keywords": "",
            "enr_key_facts": "",
            "enr_suggested_tags": "renovation, urgent",
            "enr_suggested_folder": "Projects/Renovation",
            "enr_importance": "0.5",
        }

    monkeypatch.setattr("flow_index_vault.enrich_document", fake_enrich_document)
    monkeypatch.setattr("flow_index_vault.get_run_logger", lambda: MagicMock())
    _RUNTIME.clear()
    _RUNTIME.update(
        {
            "store": FakeStore(),
            "embed_provider": FakeEmbed(),
            "splitter": _FakeSplitter(),
            "config": {},
            "sources_by_name": {"documents": FakeSource()},
            "source_records_by_ns_doc_id": {
                "documents::photo": SourceRecord(
                    doc_id="photo",
                    source_type="img",
                    natural_key="photo.jpg",
                    mtime=1.0,
                    size=10,
                    metadata={},
                )
            },
            "llm_generator": object(),
            "taxonomy_store": object(),
            "taxonomy_usage": accumulator,
            "storage_insert_doc_ids": insert_doc_ids,
        }
    )

    process_doc_task.fn(
        {
            "doc_id": "documents::photo",
            "rel_path": "photo.jpg",
            "mtime": 1.0,
            "size": 10,
            "source_type": "img",
            "source_name": "documents",
        }
    )

    assert captured["record_taxonomy_usage"] is False
    assert captured["write_mode"] == expected_write_mode
    if expected_write_mode == "insert":
        assert captured["known_absent"] is True
    assert accumulator.snapshot() == {
        "doc_type:image": 1,
        "folder:Projects/Renovation": 1,
        "tag:renovation": 1,
        "tag:urgent": 1,
    }
    assert captured["metadata"]["enr_suggested_folder"] == "Projects/Renovation"


# --- Symlink cycle guard ---


def test_scan_symlink_cycle_does_not_hang():
    """A symlink cycle (a/link -> a) should not cause an infinite loop."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        sub = root / "a"
        sub.mkdir()
        (sub / "note.md").write_text("hello")

        # Create a symlink cycle: a/link -> a
        link = sub / "link"
        os.symlink(str(sub), str(link))

        # Should complete without hanging (timeout protects CI)
        import signal

        def _timeout_handler(signum, frame):
            raise TimeoutError("scan_vault_task hung on symlink cycle")

        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(5)  # 5 second timeout
        try:
            records = scan_vault_task.fn(root, ["**/*.md"], [])
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        doc_ids = {r["doc_id"] for r in records}
        # Should find the file once (not duplicated via cycle)
        assert "a/note.md" in doc_ids
        assert len(records) == 1


# --- _RUNTIME cleared at flow start (Fix 3) ---


def test_runtime_not_cleared_until_full_writer_acquires_session():
    """A waiting/failed full writer must not erase an active targeted runtime."""
    _RUNTIME["stale_key"] = "leftover"
    _RUNTIME["_warnings"] = ["old warning"]

    # Mock get_run_logger (no Prefect context in unit tests) and
    # make load_config raise early so we don't need a real vault.
    import logging
    with patch("flow_index_vault.get_run_logger", return_value=logging.getLogger("test")):
        with patch("flow_index_vault.load_config", side_effect=ValueError("test abort")):
            with pytest.raises(ValueError, match="test abort"):
                from flow_index_vault import index_vault_flow
                index_vault_flow.fn("dummy.yaml")

    assert _RUNTIME["stale_key"] == "leftover"
    assert _RUNTIME["_warnings"] == ["old warning"]


def test_missing_fts_rebuilds_on_noop_index_update(tmp_path):
    """No-op index updates should rebuild FTS if the index health check is red."""
    from sources.base import SourceRecord
    from flow_index_vault import index_vault_flow

    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::doc-1"]
    fake_store.list_doc_mtimes.return_value = {"documents::doc-1": 1.0}
    fake_store.count_chunks.return_value = 1
    fake_store.fts_available.return_value = False
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1

    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0

    class _FakeSource:
        name = "documents"

        def scan(self):
            return iter([
                SourceRecord(
                    doc_id="doc-1",
                    natural_key="doc-1.txt",
                    source_type="txt",
                    mtime=1.0,
                    size=4,
                    metadata={"abs_path": str(tmp_path / "doc-1.txt"), "ext": "txt"},
                )
            ])

        def set_ocr_provider(self, provider):
            return None

        def close(self):
            return None

    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [{"type": "filesystem", "name": "documents", "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.open_store_with_recovery", return_value=fake_store):
                with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                    with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                        with patch("flow_index_vault.build_ocr_provider", return_value=None):
                            with patch("sources.build_source", return_value=_FakeSource()):
                                with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                    with patch("flow_index_vault.diff_index_task", return_value=([], [])):
                                        with patch("flow_index_vault.process_doc_task"):
                                            with patch("flow_index_vault.delete_docs_task"):
                                                with patch("flow_index_vault.index_stats_task"):
                                                    with patch("flow_index_vault.write_index_metadata_task"):
                                                        index_vault_flow.fn("dummy.yaml")

    fake_store.rebuild_fts_index.assert_called_once_with()


def _run_flow_with_fts_store(
    tmp_path,
    fake_store,
    diff_result,
    *,
    process_side_effect=None,
    delete_side_effect=None,
    memory_observer=None,
    source_name=None,
):
    """Run index_vault_flow with a mocked store and pipeline.

    Returns the write_index_metadata_task mock so callers can assert on the
    warnings recorded for the run.
    """
    from sources.base import SourceRecord
    from flow_index_vault import index_vault_flow

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1

    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0

    class _FakeSource:
        name = "documents"

        def scan(self):
            return iter([
                SourceRecord(
                    doc_id="doc-1",
                    natural_key="doc-1.txt",
                    source_type="txt",
                    mtime=2.0,
                    size=4,
                    metadata={"abs_path": str(tmp_path / "doc-1.txt"), "ext": "txt"},
                )
            ])

        def set_ocr_provider(self, provider):
            return None

        def close(self):
            return None

    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [{"type": "filesystem", "name": "documents", "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    process_patch = (
        {"side_effect": process_side_effect}
        if process_side_effect is not None
        else {"return_value": []}
    )
    delete_patch = (
        {"side_effect": delete_side_effect}
        if delete_side_effect is not None
        else {}
    )
    observer = memory_observer or MagicMock()

    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.MemoryObserver.from_config", return_value=observer):
            with patch("flow_index_vault.load_config", return_value=config):
                with patch("flow_index_vault.open_store_with_recovery", return_value=fake_store):
                    with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                        with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                            with patch("flow_index_vault.build_ocr_provider", return_value=None):
                                with patch("sources.build_source", return_value=_FakeSource()):
                                    with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                        with patch("flow_index_vault.diff_index_task", return_value=diff_result):
                                            with patch("flow_index_vault._process_docs", **process_patch):
                                                with patch("flow_index_vault.delete_docs_task", **delete_patch):
                                                    with patch("flow_index_vault.index_stats_task"):
                                                        with patch("flow_index_vault.write_index_metadata_task") as meta_mock:
                                                            index_vault_flow.fn(
                                                                "dummy.yaml",
                                                                source_name=source_name,
                                                            )
    return meta_mock


def _changed_doc_diff():
    """diff_index_task result with one changed doc (and no deletes)."""
    return (
        [{
            "doc_id": "documents::doc-1",
            "rel_path": "doc-1.txt",
            "abs_path": "doc-1.txt",
            "mtime": 2.0,
            "change_hash": "",
            "size": 4,
        }],
        [],
    )


def test_existing_changed_store_prunes_before_processing_and_finalizes_without_retry(
    tmp_path,
):
    events: list[str] = []
    observer = MagicMock()

    def sample(event, **fields):
        phase = fields.get("phase")
        if phase in {"pre_index_maintenance", "process", "finalize"}:
            events.append(f"{event}:{phase}")

    observer.sample.side_effect = sample
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::doc-1", "documents::old"]
    fake_store.list_doc_mtimes.return_value = {
        "documents::doc-1": 1.0,
        "documents::old": 1.0,
    }
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 2
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}
    fake_store.prepare_indexing_maintenance.side_effect = lambda: events.append(
        "prepare"
    )
    fake_store.ensure_fts_index.side_effect = lambda **_kwargs: events.append("ensure")

    changed, _ = _changed_doc_diff()
    _run_flow_with_fts_store(
        tmp_path,
        fake_store,
        (changed, ["documents::old"]),
        process_side_effect=lambda *_args, **_kwargs: events.append("process") or [],
        delete_side_effect=lambda *_args, **_kwargs: events.append("delete"),
        memory_observer=observer,
    )

    assert events.index("phase_start:pre_index_maintenance") < events.index("prepare")
    assert events.index("prepare") < events.index("phase_finish:pre_index_maintenance")
    assert events.index("phase_finish:pre_index_maintenance") < events.index(
        "phase_start:process"
    )
    assert events.index("process") < events.index("delete") < events.index("ensure")
    fake_store.prepare_indexing_maintenance.assert_called_once_with()
    fake_store.ensure_fts_index.assert_called_once_with()


def test_flow_carries_budget_deferred_context_refresh_to_next_run(tmp_path):
    """#3760: a sidecar is repaired once, so a doc the budget defers is only
    refreshed later if the flow persists it and feeds it into the next run."""
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::a", "documents::b"]
    fake_store.list_doc_mtimes.return_value = {
        "documents::a": 1.0,
        "documents::b": 1.0,
    }
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 2
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    repairs = iter([{"documents::a", "documents::b"}, set(), set()])
    refreshed_per_run: list[set[str]] = []

    def budgeted_refresh(_scanned, _records, doc_ids, *_args, **_kwargs):
        refreshed_per_run.append(set(doc_ids))
        # The first run's budget runs out after one doc.
        if len(refreshed_per_run) == 1:
            fiv._RUNTIME["context_refresh_deferred"].add("documents::b")
        return len(doc_ids), 0

    with patch(
        "flow_index_vault._repair_communication_sidecars",
        side_effect=lambda *_args, **_kwargs: next(repairs),
    ), patch(
        "flow_index_vault._refresh_repaired_sidecar_docs",
        side_effect=budgeted_refresh,
    ):
        for _ in range(3):
            _run_flow_with_fts_store(tmp_path, fake_store, ([], []))

    assert refreshed_per_run == [{"documents::a", "documents::b"}, {"documents::b"}]
    assert fiv._load_context_refresh_pending(tmp_path / "index") == set()


def test_fresh_store_skips_pre_index_maintenance_and_creates_fts_after_processing(tmp_path):
    events: list[str] = []
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = []
    fake_store.list_doc_mtimes.return_value = {}
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 0
    fake_store.fts_available.return_value = False
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    _run_flow_with_fts_store(
        tmp_path,
        fake_store,
        _changed_doc_diff(),
        process_side_effect=lambda *_args, **_kwargs: events.append("process") or [],
    )

    assert events == ["process"]
    fake_store.prepare_indexing_maintenance.assert_not_called()
    fake_store.ensure_fts_index.assert_called_once_with()


@pytest.mark.parametrize(
    ("stored_mtimes", "expected_insert_ids"),
    [
        ({}, {"documents::doc-1"}),
        ({"documents::doc-1": 1.0}, set()),
    ],
)
def test_flow_derives_storage_write_mode_from_authoritative_snapshot(
    tmp_path, stored_mtimes, expected_insert_ids
):
    """Only docs absent from the pre-run store snapshot use insert semantics."""
    captured: list[set[str]] = []
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = list(stored_mtimes)
    fake_store.list_doc_mtimes.return_value = stored_mtimes
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = len(stored_mtimes)
    fake_store.fts_available.return_value = bool(stored_mtimes)

    _run_flow_with_fts_store(
        tmp_path,
        fake_store,
        _changed_doc_diff(),
        process_side_effect=lambda *_args, **_kwargs: captured.append(
            set(_RUNTIME["storage_insert_doc_ids"])
        ) or [],
    )

    assert captured == [expected_insert_ids]


def test_new_source_in_populated_shared_table_still_prunes_before_processing(
    tmp_path,
):
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["other::existing"]
    fake_store.list_doc_mtimes.return_value = {"other::existing": 1.0}
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 1
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    _run_flow_with_fts_store(
        tmp_path,
        fake_store,
        _changed_doc_diff(),
        source_name="documents",
    )

    fake_store.prepare_indexing_maintenance.assert_called_once_with()
    fake_store.ensure_fts_index.assert_called_once_with()


def test_delete_only_run_deletes_before_final_index_maintenance(tmp_path):
    events: list[str] = []
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::old"]
    fake_store.list_doc_mtimes.return_value = {"documents::old": 1.0}
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 1
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}
    fake_store.ensure_fts_index.side_effect = lambda **_kwargs: events.append("ensure")

    _run_flow_with_fts_store(
        tmp_path,
        fake_store,
        ([], ["documents::old"]),
        process_side_effect=lambda *_args, **_kwargs: [],
        delete_side_effect=lambda *_args, **_kwargs: events.append("delete"),
    )

    assert events == ["delete", "ensure"]
    fake_store.prepare_indexing_maintenance.assert_not_called()
    fake_store.ensure_fts_index.assert_called_once_with()


def test_incremental_fts_failure_falls_back_to_full_rebuild(tmp_path):
    """A failed incremental FTS update must self-heal via full rebuild.

    The Lance-native incremental merge (table.optimize()) panics forever once
    the on-disk inverted index is inconsistent (#0106) — retrying it next run
    can never succeed, so the flow must fall back to rebuild_fts_index() in the
    same run instead of leaving keyword search silently stale.
    """
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::doc-1"]
    fake_store.list_doc_mtimes.return_value = {"documents::doc-1": 1.0}
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 1
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}
    fake_store.ensure_fts_index.side_effect = RuntimeError(
        "rust future panicked: unknown error"
    )

    meta_mock = _run_flow_with_fts_store(tmp_path, fake_store, _changed_doc_diff())

    fake_store.ensure_fts_index.assert_called_once_with()
    # #1630: the fallback goes through rebuild_fts_index so the full rebuild
    # finishes the same restore-point/prune lifecycle a merge does.
    fake_store.rebuild_fts_index.assert_called_once_with()
    warnings = meta_mock.call_args[0][4] or []
    assert any(w.startswith("fts_incremental_update_failed:") for w in warnings)
    # The rebuild succeeded, so the run must NOT count as an FTS failure.
    assert not any(w.startswith("fts_rebuild_failed") for w in warnings)


def test_fts_full_rebuild_fallback_failure_records_warning(tmp_path):
    """If the full-rebuild fallback ALSO fails, fts_rebuild_failed is recorded."""
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::doc-1"]
    fake_store.list_doc_mtimes.return_value = {"documents::doc-1": 1.0}
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 1
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}
    fake_store.ensure_fts_index.side_effect = RuntimeError(
        "rust future panicked: unknown error"
    )
    fake_store.rebuild_fts_index.side_effect = RuntimeError("still broken")

    meta_mock = _run_flow_with_fts_store(tmp_path, fake_store, _changed_doc_diff())

    fake_store.rebuild_fts_index.assert_called_once_with()
    warnings = meta_mock.call_args[0][4] or []
    assert any(w.startswith("fts_rebuild_failed:") for w in warnings)


def test_forced_rebuild_uses_shadow_table_and_preserves_active_store(tmp_path):
    """An EXPLICIT full rebuild (safety.force_full_rebuild) populates a shadow
    table and swaps it in once ready. Shadow is never auto-inferred from diff
    size — only this deliberate flag triggers it."""
    from sources.base import SourceRecord
    from flow_index_vault import index_vault_flow

    active_store = MagicMock()
    active_store.list_doc_ids.return_value = ["documents::old-1"]
    active_store.list_doc_mtimes.return_value = {"documents::old-1": 1.0}
    active_store.count_chunks.return_value = 10
    active_store.fts_available.return_value = True
    active_store.vector_index_available.return_value = True
    active_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    shadow_store = MagicMock()
    shadow_store.list_doc_ids.return_value = ["documents::new-1"]
    shadow_store.list_doc_mtimes.return_value = {}
    shadow_store.count_chunks.return_value = 12
    shadow_store.fts_available.return_value = False
    shadow_store.vector_index_available.return_value = True
    shadow_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1

    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0

    class _FakeSource:
        name = "documents"

        def scan(self):
            records = [
                SourceRecord(
                    doc_id=f"doc-{i}",
                    natural_key=f"doc-{i}.txt",
                    source_type="txt",
                    mtime=float(i),
                    size=4,
                    metadata={"abs_path": str(tmp_path / f"doc-{i}.txt"), "ext": "txt"},
                )
                for i in range(1100)
            ]
            records.append(
                SourceRecord(
                    doc_id="empty",
                    natural_key="empty.pdf",
                    source_type="pdf",
                    mtime=1.0,
                    size=0,
                    metadata={
                        "abs_path": str(tmp_path / "empty.pdf"),
                        "ext": "pdf",
                        "skip_reason": "empty_file",
                    },
                    change_hash="empty_file:0:1",
                )
            )
            return iter(records)

        def set_ocr_provider(self, provider):
            return None

        def close(self):
            return None

    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [{"type": "filesystem", "name": "documents", "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
        "safety": {"force_full_rebuild": True},
    }

    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.open_store_with_recovery", return_value=active_store):
                with patch("flow_index_vault.LanceDBStore", return_value=shadow_store):
                    with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                        with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                            with patch("flow_index_vault.build_ocr_provider", return_value=None):
                                with patch("sources.build_source", return_value=_FakeSource()):
                                    with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                        with patch(
                                            "flow_index_vault._process_docs",
                                            return_value=[],
                                        ) as process_mock:
                                            with patch("flow_index_vault.delete_docs_task") as delete_mock:
                                                with patch("flow_index_vault.index_stats_task"):
                                                    with patch("flow_index_vault.write_index_metadata_task"):
                                                        index_vault_flow.fn("dummy.yaml")

    shadow_store.ensure_fts_index.assert_called_once_with()
    shadow_store.reset_table.assert_called_once_with()
    active_store.promote_table.assert_called_once_with("chunks__shadow")
    delete_mock.assert_not_called()
    processed = process_mock.call_args.args[0]
    assert len(processed) == 1100
    assert all(not doc.get("skip_reason") for doc in processed)


def test_large_degraded_requeue_does_not_trigger_shadow_rebuild(tmp_path):
    """A big degraded-docs self-heal must NOT trip the full shadow rebuild.

    Re-queued degraded docs heal already-indexed rows in place; counting them
    as 'changed' was reprocessing the whole corpus to fix a few thousand
    transient OCR/enrichment failures. The shadow decision must use the
    genuine diff only.
    """
    from sources.base import SourceRecord
    from flow_index_vault import index_vault_flow, _save_degraded_ledger

    index_root = tmp_path / "index"
    index_root.mkdir(parents=True, exist_ok=True)

    # 1200 docs already stored & unchanged; 3000 of them sit in the degraded
    # ledger (transient failures). Genuine diff is ~0.
    stored = {f"documents::doc-{i}": float(i) for i in range(1200)}
    _save_degraded_ledger(index_root, {
        "docs": {f"documents::doc-{i}": {"reasons": ["ocr_describe_failed"], "attempts": 1}
                 for i in range(3000)}  # > 1100 of these also exist in scan
    })

    active_store = MagicMock()
    active_store.list_doc_ids.return_value = list(stored.keys())
    active_store.list_doc_mtimes.return_value = stored
    active_store.count_chunks.return_value = 1200
    active_store.fts_available.return_value = True
    active_store.vector_index_available.return_value = True
    active_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1
    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0

    class _FakeSource:
        name = "documents"

        def scan(self):
            return iter([
                SourceRecord(
                    doc_id=f"doc-{i}", natural_key=f"doc-{i}.txt", source_type="txt",
                    mtime=float(i), size=4,
                    metadata={"abs_path": str(tmp_path / f"doc-{i}.txt"), "ext": "txt"},
                )
                for i in range(1200)  # all unchanged vs stored mtimes
            ])

        def set_ocr_provider(self, provider):
            return None

        def close(self):
            return None

    config = {
        "index_root": str(index_root),
        "sources": [{"type": "filesystem", "name": "documents", "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    shadow_ctor = MagicMock()
    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.open_store_with_recovery", return_value=active_store):
                with patch("flow_index_vault.LanceDBStore", shadow_ctor):
                    with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                        with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                            with patch("flow_index_vault.build_ocr_provider", return_value=None):
                                with patch("sources.build_source", return_value=_FakeSource()):
                                    with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                        with patch("flow_index_vault._process_docs", return_value=[]):
                                            with patch("flow_index_vault.delete_docs_task"):
                                                with patch("flow_index_vault.index_stats_task"):
                                                    with patch("flow_index_vault.write_index_metadata_task"):
                                                        index_vault_flow.fn("dummy.yaml")

    # No shadow table constructed, no promote — degraded heal stayed in place
    shadow_ctor.assert_not_called()
    active_store.promote_table.assert_not_called()


def _run_flow_over_scan(tmp_path, index_root, scanned_doc_ids, source_name="documents", retired_ids=()):
    """Drive index_vault_flow over a fake source that yields `scanned_doc_ids`.

    Every doc is already stored at the same mtime, so the genuine diff is
    empty and the run exercises the degraded-ledger reconciliation only.
    """
    from sources.base import SourceRecord
    from flow_index_vault import index_vault_flow, write_index_metadata_task

    stored = {f"{source_name}::{d}": 1.0 for d in scanned_doc_ids}

    active_store = MagicMock()
    active_store.list_doc_ids.return_value = list(stored.keys())
    active_store.list_doc_mtimes.return_value = stored
    active_store.count_chunks.return_value = len(stored)
    active_store.fts_available.return_value = True
    active_store.vector_index_available.return_value = True
    active_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    from doc_id_store import DocIDStore
    fake_registry = DocIDStore(index_root / "doc_registry.db")
    for doc_id in retired_ids:
        fake_registry.register(doc_id, doc_id, source_name=source_name)
        fake_registry.delete(doc_id)
    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0

    class _FakeSource:
        name = source_name

        def scan(self):
            return iter([
                SourceRecord(
                    doc_id=d, natural_key=f"{d}.txt", source_type="txt",
                    mtime=1.0, size=4,
                    metadata={"abs_path": str(tmp_path / f"{d}.txt"), "ext": "txt"},
                )
                for d in scanned_doc_ids
            ])

        def set_ocr_provider(self, provider):
            return None

        def close(self):
            return None

    config = {
        "index_root": str(index_root),
        "sources": [{"type": "filesystem", "name": source_name, "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    logger = MagicMock()
    with patch("flow_index_vault.get_run_logger", return_value=logger):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.open_store_with_recovery", return_value=active_store):
                with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                    with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                        with patch("flow_index_vault.build_ocr_provider", return_value=None):
                            with patch("sources.build_source", return_value=_FakeSource()):
                                with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                    with patch("flow_index_vault._process_docs", return_value=[]):
                                        with patch("flow_index_vault.delete_docs_task"):
                                            with patch("flow_index_vault.index_stats_task"):
                                                with patch("flow_index_vault.write_index_metadata_task",
                                                           side_effect=write_index_metadata_task.fn):
                                                    index_vault_flow.fn("dummy.yaml")

    return logger


def test_flow_records_degraded_entries_missing_from_successful_scan(tmp_path):
    """Ticket #0618: a ledger entry whose source row leaves the configured
    scan query is stranded forever — never re-queued, never cleared, and
    absent from the 'Re-queued N' count.

    Production instance: 16 comm_messages entries recorded before upstream
    dedupe (migration 029) set `canonical_message_id`, which removed those
    rows from the source query. The reconciliation must notice the miss and
    age the entry rather than silently ignoring it.
    """
    from flow_index_vault import _load_degraded_ledger, _save_degraded_ledger

    index_root = tmp_path / "index"
    index_root.mkdir(parents=True, exist_ok=True)
    stranded = "documents::vanished"
    _save_degraded_ledger(index_root, {"version": 2, "docs": {
        "documents::present": {"reasons": ["enrichment_failed"], "attempts": 1},
        stranded: {"reasons": ["enrichment_failed"], "attempts": 1},
    }})

    _run_flow_over_scan(tmp_path, index_root, ["present"])

    entry = _load_degraded_ledger(index_root)["docs"][stranded]
    assert entry["unresolved_runs"] == 1, (
        "an active ledger entry the scan cannot resolve must be counted, "
        f"not silently skipped — got {entry!r}"
    )


def test_index_flow_syncs_folder_taxonomy_from_sources(tmp_path):
    """Index flow should sync real folder paths into taxonomy before enrichment."""
    from sources.base import SourceRecord
    from flow_index_vault import index_vault_flow

    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = []
    fake_store.list_doc_mtimes.return_value = {}
    fake_store.count_chunks.return_value = 0
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1

    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 1

    class _FakeSource:
        name = "documents"

        def scan(self):
            return iter([
                SourceRecord(
                    doc_id="doc-1",
                    natural_key="folder/doc-1.txt",
                    source_type="txt",
                    mtime=1.0,
                    size=4,
                    metadata={"abs_path": str(tmp_path / "folder" / "doc-1.txt"), "ext": "txt"},
                )
            ])

        def set_ocr_provider(self, provider):
            return None

        def close(self):
            return None

    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [{"type": "filesystem", "name": "documents", "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.LanceDBStore", return_value=fake_store):
                with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                    with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                        with patch("flow_index_vault.build_ocr_provider", return_value=None):
                            with patch("sources.build_source", return_value=_FakeSource()):
                                with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                    with patch("core.taxonomy.sync_folder_taxonomy_from_sources", return_value={
                                        "sources": 1,
                                        "discovered": 1,
                                        "added": 1,
                                        "existing": 0,
                                    }) as sync_mock:
                                        with patch("flow_index_vault.diff_index_task", return_value=([], [])):
                                            with patch("flow_index_vault.delete_docs_task"):
                                                with patch("flow_index_vault.index_stats_task"):
                                                    with patch("flow_index_vault.write_index_metadata_task"):
                                                        index_vault_flow.fn("dummy.yaml")

    sync_mock.assert_called_once()


def test_index_flow_logs_taxonomy_sync_stats_when_added_is_zero(tmp_path):
    """No-op taxonomy syncs must still log sync_stats (and separate load/sync timings)."""
    from flow_index_vault import index_vault_flow

    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = []
    fake_store.list_doc_mtimes.return_value = {}
    fake_store.count_chunks.return_value = 0
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {
        "available": True,
        "name": "vector_idx",
        "index_type": "IVF_FLAT",
        "num_indices": 1,
        "indexed_rows": 1,
        "unindexed_rows": 0,
        "stale": False,
    }

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1
    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 506

    class _FakeSource:
        name = "documents"

        def scan(self):
            return iter([])

        def set_ocr_provider(self, provider):
            return None

        def close(self):
            return None

    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [{"type": "filesystem", "name": "documents", "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }
    logger = MagicMock()

    with patch("flow_index_vault.get_run_logger", return_value=logger):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.LanceDBStore", return_value=fake_store):
                with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                    with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                        with patch("flow_index_vault.build_ocr_provider", return_value=None):
                            with patch("sources.build_source", return_value=_FakeSource()):
                                with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                    with patch(
                                        "core.taxonomy.sync_folder_taxonomy_from_sources",
                                        return_value={
                                            "sources": 1,
                                            "discovered": 506,
                                            "added": 0,
                                            "existing": 506,
                                            "skipped": 1,
                                        },
                                    ):
                                        with patch("flow_index_vault.diff_index_task", return_value=([], [])):
                                            with patch("flow_index_vault.delete_docs_task"):
                                                with patch("flow_index_vault.index_stats_task"):
                                                    with patch("flow_index_vault.write_index_metadata_task"):
                                                        index_vault_flow.fn("dummy.yaml")

    loaded = [
        c for c in logger.info.call_args_list
        if c.args and "Taxonomy store loaded" in c.args[0] and "load=" in c.args[0]
    ]
    assert loaded, [c.args[0] for c in logger.info.call_args_list if c.args]
    assert loaded[0].args[1] == 506

    sync_calls = [
        c for c in logger.info.call_args_list
        if c.args and str(c.args[0]).startswith("Taxonomy folder sync added=")
    ]
    assert sync_calls, [c.args[0] for c in logger.info.call_args_list if c.args]
    assert sync_calls[0].args[1:] == (0, 506, 506, 1, 1)


def test_index_flow_source_scope_deletes_only_selected_source(tmp_path):
    """Source-scoped indexing must not delete rows from unscanned sources."""
    from sources.base import SourceRecord
    from flow_index_vault import index_vault_flow

    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = []
    fake_store.list_doc_mtimes.return_value = {
        "documents::old-doc": 1.0,
        "sor::old-task": 1.0,
    }
    fake_store.count_chunks.return_value = 0
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1

    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0

    class _FakeSource:
        def __init__(self, name, records):
            self.name = name
            self.records = records
            self.scanned = False

        def scan(self):
            self.scanned = True
            return iter(self.records)

        def set_ocr_provider(self, provider):
            return None

        def set_media_provider(self, provider):
            return None

    documents_source = _FakeSource(
        "documents",
        [
            SourceRecord(
                doc_id="new-doc",
                natural_key="new-doc.md",
                source_type="md",
                mtime=2.0,
                size=7,
                metadata={"abs_path": str(tmp_path / "new-doc.md"), "ext": "md"},
            )
        ],
    )
    sor_source = _FakeSource(
        "sor",
        [
            SourceRecord(
                doc_id="new-task",
                natural_key="task/1",
                source_type="task",
                mtime=2.0,
                size=7,
                metadata={"abs_path": "task/1", "ext": "task"},
            )
        ],
    )

    def build_fake_source(source_cfg, registry, pdf_config):
        return {"documents": documents_source, "sor": sor_source}[source_cfg["name"]]

    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [
            {"type": "filesystem", "name": "documents", "root": str(tmp_path)},
            {"type": "postgres", "name": "sor"},
        ],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "media": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.open_store_with_recovery", return_value=fake_store):
                with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                    with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                        with patch("flow_index_vault.build_ocr_provider", return_value=None):
                            with patch("flow_index_vault.build_media_provider", return_value=None):
                                with patch("sources.build_source", side_effect=build_fake_source):
                                    with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                        with patch("core.taxonomy.sync_folder_taxonomy_from_sources", return_value={
                                            "sources": 1,
                                            "discovered": 0,
                                            "added": 0,
                                            "existing": 0,
                                        }):
                                            with patch("flow_index_vault._process_docs", return_value=[]):
                                                with patch("flow_index_vault.delete_docs_task") as delete_mock:
                                                    with patch("flow_index_vault.index_stats_task"):
                                                        with patch("flow_index_vault.write_index_metadata_task"):
                                                            index_vault_flow.fn("dummy.yaml", source_name="sor")

    assert documents_source.scanned is False
    assert sor_source.scanned is True
    delete_mock.assert_called_once_with(["sor::old-task"])


def test_index_flow_source_scope_skips_global_empty_registry_migration(tmp_path):
    """A source-scoped run must never wipe the whole table for registry migration."""
    from flow_index_vault import index_vault_flow

    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::old-doc"]
    fake_store.list_doc_mtimes.return_value = {}
    fake_store.count_chunks.return_value = 0
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    fake_registry = MagicMock()
    fake_registry.count.return_value = 0

    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0

    class _FakeSource:
        name = "sor"

        def scan(self):
            return iter([])

        def set_ocr_provider(self, provider):
            return None

        def set_media_provider(self, provider):
            return None

    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [{"type": "postgres", "name": "sor"}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "media": {"enabled": False},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.open_store_with_recovery", return_value=fake_store):
                with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                    with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                        with patch("flow_index_vault.build_ocr_provider", return_value=None):
                            with patch("flow_index_vault.build_media_provider", return_value=None):
                                with patch("sources.build_source", return_value=_FakeSource()):
                                    with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                        with patch("core.taxonomy.sync_folder_taxonomy_from_sources", return_value={
                                            "sources": 1,
                                            "discovered": 0,
                                            "added": 0,
                                            "existing": 0,
                                        }):
                                            with patch("flow_index_vault._process_docs", return_value=[]):
                                                with patch("flow_index_vault.delete_docs_task"):
                                                    with patch("flow_index_vault.index_stats_task"):
                                                        with patch("flow_index_vault.write_index_metadata_task"):
                                                            with patch("lancedb.connect") as connect_mock:
                                                                index_vault_flow.fn("dummy.yaml", source_name="sor")

    connect_mock.assert_not_called()


def test_index_flow_injects_media_provider_into_sources(tmp_path):
    """Index flow should inject optional media provider into filesystem sources."""
    from flow_index_vault import index_vault_flow

    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = []
    fake_store.list_doc_mtimes.return_value = {}
    fake_store.count_chunks.return_value = 0
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = {"available": True, "name": "vector_idx", "index_type": "IVF_FLAT", "num_indices": 1, "indexed_rows": 1, "unindexed_rows": 0, "stale": False}

    fake_registry = MagicMock()
    fake_registry.count.return_value = 1

    fake_taxonomy = MagicMock()
    fake_taxonomy.count.return_value = 0
    fake_media_provider = object()

    class _FakeSource:
        name = "documents"

        def __init__(self):
            self.media_provider = None

        def scan(self):
            return iter([])

        def set_ocr_provider(self, provider):
            return None

        def set_media_provider(self, provider):
            self.media_provider = provider

        def close(self):
            return None

    fake_source = _FakeSource()
    config = {
        "index_root": str(tmp_path / "index"),
        "sources": [{"type": "filesystem", "name": "documents", "root": str(tmp_path)}],
        "chunking": {"max_chars": 1800, "overlap": 200, "semantic": {"enabled": False}},
        "enrichment": {"enabled": False},
        "ocr": {"enabled": False},
        "media": {"enabled": True},
        "lancedb": {"table": "chunks"},
        "pdf": {},
        "logging": {"level": "WARNING"},
    }

    with patch("flow_index_vault.get_run_logger", return_value=MagicMock()):
        with patch("flow_index_vault.load_config", return_value=config):
            with patch("flow_index_vault.LanceDBStore", return_value=fake_store):
                with patch("flow_index_vault.DocIDStore", return_value=fake_registry):
                    with patch("flow_index_vault.build_embed_provider", return_value=MagicMock()):
                        with patch("flow_index_vault.build_ocr_provider", return_value=None):
                            with patch("flow_index_vault.build_media_provider", return_value=fake_media_provider):
                                with patch("sources.build_source", return_value=fake_source):
                                    with patch("core.taxonomy.load_taxonomy_store", return_value=fake_taxonomy):
                                        with patch("flow_index_vault.diff_index_task", return_value=([], [])):
                                            with patch("flow_index_vault.delete_docs_task"):
                                                with patch("flow_index_vault.index_stats_task"):
                                                    with patch("flow_index_vault.write_index_metadata_task"):
                                                        index_vault_flow.fn("dummy.yaml")

    assert fake_source.media_provider is fake_media_provider


# --- zip strict=True catches length mismatch (Fix 4) ---


def test_zip_strict_catches_length_mismatch():
    """zip(strict=True) should raise ValueError when iterables differ in length.

    Documents the safety mechanism added to flow_index_vault.py.
    """
    with pytest.raises(ValueError):
        list(zip([1, 2, 3], [4, 5], strict=True))


def test_write_index_metadata_counts_warnings_separately(tmp_path):
    """Warning counts must not masquerade as document processing failures."""
    write_index_metadata_task.fn(
        tmp_path,
        doc_count=2,
        chunk_count=3,
        failed_docs=["broken.pdf"],
        warnings=[
            "enrichment_failed:sor::1:402 Payment Required",
            "enrichment_failed:sor::2:402 Payment Required",
            "fts_rebuild_failed:timeout",
        ],
    )

    import json

    meta = json.loads((tmp_path / "index_metadata.json").read_text())
    assert meta["failed_count"] == 1
    assert meta["warning_count"] == 3
    assert meta["warning_counts"] == {
        "enrichment_failed": 2,
        "fts_rebuild_failed": 1,
    }
    assert meta["enrichment_failed_count"] == 2


# ---------------------------------------------------------------------------
# Vector (ANN) index wiring in index_vault_flow
# ---------------------------------------------------------------------------


def _vector_index_stats(unindexed: int) -> dict:
    return {
        "available": True,
        "name": "vector_idx",
        "index_type": "IVF_FLAT",
        "num_indices": 1,
        "indexed_rows": 10,
        "unindexed_rows": unindexed,
        "stale": False,
    }


def _fake_store_for_vector_index_tests():
    fake_store = MagicMock()
    fake_store.list_doc_ids.return_value = ["documents::doc-1"]
    fake_store.list_doc_mtimes.return_value = {"documents::doc-1": 1.0}
    fake_store.list_doc_change_hashes.return_value = {}
    fake_store.count_chunks.return_value = 1
    fake_store.fts_available.return_value = True
    fake_store.vector_index_available.return_value = True
    fake_store.vector_index_stats.return_value = _vector_index_stats(0)
    return fake_store


def test_flow_ensures_the_vector_index_on_every_run(tmp_path):
    """The store never built an ANN index on its own; the flow must ask for one
    every run (a no-op once it exists) — the six-month gap that let every query
    brute-force scan the vector column."""
    fake_store = _fake_store_for_vector_index_tests()
    _run_flow_with_fts_store(tmp_path, fake_store, _changed_doc_diff())
    fake_store.ensure_vector_index.assert_called_once_with(
        index_type=None, num_partitions=None, num_sub_vectors=None
    )


def test_vector_index_failure_is_a_warning_not_a_failed_run(tmp_path):
    fake_store = _fake_store_for_vector_index_tests()
    fake_store.ensure_vector_index.side_effect = RuntimeError("kmeans exploded")

    meta_mock = _run_flow_with_fts_store(tmp_path, fake_store, _changed_doc_diff())

    warnings = meta_mock.call_args[0][4] or []
    assert any(w.startswith("vector_index_failed:") for w in warnings), warnings
    fake_store.ensure_fts_index.assert_called_once_with()  # the run went on


def test_noop_diff_still_merges_an_unindexed_vector_tail(tmp_path):
    """Rows the single-document path wrote since the last sweep are flat-scanned
    until merged. A sweep with nothing else to do must still run the
    incremental index step once that tail is due, or it grows forever."""
    from lancedb_store import INDEX_MERGE_TAIL_ROWS

    fake_store = _fake_store_for_vector_index_tests()
    fake_store.vector_index_stats.return_value = _vector_index_stats(INDEX_MERGE_TAIL_ROWS)

    _run_flow_with_fts_store(tmp_path, fake_store, ([], []))

    fake_store.ensure_fts_index.assert_called_once_with()
    fake_store.create_fts_index.assert_not_called()


def test_noop_diff_leaves_a_short_vector_tail_unmerged(tmp_path):
    """A merge rewrites the whole index set, so a no-op sweep does not start
    one (or log one) for a tail the store would only defer."""
    from lancedb_store import INDEX_MERGE_TAIL_ROWS

    fake_store = _fake_store_for_vector_index_tests()
    fake_store.vector_index_stats.return_value = _vector_index_stats(INDEX_MERGE_TAIL_ROWS - 1)

    _run_flow_with_fts_store(tmp_path, fake_store, ([], []))

    fake_store.ensure_fts_index.assert_not_called()
    fake_store.create_fts_index.assert_not_called()


def test_noop_diff_without_a_tail_skips_index_maintenance(tmp_path):
    fake_store = _fake_store_for_vector_index_tests()

    _run_flow_with_fts_store(tmp_path, fake_store, ([], []))

    fake_store.ensure_fts_index.assert_not_called()
    fake_store.create_fts_index.assert_not_called()

def test_write_index_metadata_reports_incomplete_doc_count(tmp_path):
    """Docs indexed without their primary content must be visible in the run
    summary, not only by tracing individual doc ids through the flow log."""
    write_index_metadata_task.fn(
        tmp_path,
        doc_count=57,
        chunk_count=57,
        docs_indexed_incomplete=57,
    )

    import json

    meta = json.loads((tmp_path / "index_metadata.json").read_text())
    assert meta["docs_indexed_incomplete"] == 57
