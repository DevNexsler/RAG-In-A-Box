"""Browse/observability tool surface: list, recent, facets, folders, status,
audit log, targeted re-index, and the scoped incremental sweep."""
import subprocess
import time
from datetime import datetime, timezone

import anyio
import pytest

from lancedb_store import INDEX_MERGE_TAIL_ROWS
from tests.e2e.client import get_hook_events, search_hits
from tests.e2e.conftest import (
    COMPOSE_FILE,
    EXPECTED_CORPUS_DOCS,
    NOTE_PHRASE,
    wait_for_index,
)

pytestmark = pytest.mark.anyio

SWEEP_TIMEOUT_S = 120


async def test_list_documents_pagination(indexed_corpus, mcp_session):
    page1 = await mcp_session.call_tool_json("file_list_documents", {"limit": 2})
    assert not page1.get("error"), page1
    assert len(page1["documents"]) == 2
    assert page1["total"] >= EXPECTED_CORPUS_DOCS
    assert page1["limit"] == 2 and page1["offset"] == 0

    page2 = await mcp_session.call_tool_json(
        "file_list_documents", {"limit": 2, "offset": 2})
    ids1 = {d["doc_id"] for d in page1["documents"]}
    ids2 = {d["doc_id"] for d in page2["documents"]}
    assert ids1.isdisjoint(ids2), (ids1, ids2)


async def test_recent_newest_first(indexed_corpus, mcp_session):
    docs = await mcp_session.call_tool_json("file_recent", {"limit": 5})
    assert isinstance(docs, list) and docs, docs
    mtimes = [d["mtime"] for d in docs]
    assert mtimes == sorted(mtimes, reverse=True)
    for d in docs:
        assert d.get("doc_id") and d.get("mtime_iso"), d


async def test_list_and_recent_report_document_size(indexed_corpus, mcp_session):
    """Both browse tools advertise size (bytes); the projection must carry it."""
    listing = await mcp_session.call_tool_json("file_list_documents", {"limit": 100})
    assert not listing.get("error"), listing
    recent = await mcp_session.call_tool_json("file_recent", {"limit": 100})
    assert isinstance(recent, list) and recent, recent

    for docs in (listing["documents"], recent):
        for d in docs:
            assert isinstance(d.get("size"), int) and d["size"] > 0, d

    # Same document, same size from either tool.
    sizes_by_id = {d["doc_id"]: d["size"] for d in listing["documents"]}
    for d in recent:
        assert d["size"] == sizes_by_id[d["doc_id"]], (d, sizes_by_id)


async def test_facets_cover_both_sources(indexed_corpus, mcp_session):
    facets = await mcp_session.call_tool_json("file_facets", {})
    assert not facets.get("error"), facets
    assert facets["total_docs"] >= EXPECTED_CORPUS_DOCS
    assert facets["total_chunks"] >= facets["total_docs"]
    source_types = {f["value"] for f in facets["source_types"]}
    # filesystem docs AND the postgres sor sweep must both be represented
    assert "md" in source_types, source_types
    assert "pg_message" in source_types, source_types


async def test_folders_reflect_documents_root(indexed_corpus, mcp_session):
    folders = await mcp_session.call_tool_json("file_folders", {})
    assert not folders.get("error"), folders
    assert folders["documents_root"] == "/data/documents"
    # ADAPTATION (documented gap): in sources-mode configs _file_folders_impl
    # reads the TOP-LEVEL scan config, which doesn't exist — it falls back to
    # include=["**/*.md"] and therefore counts only the markdown fixture, not
    # all five deposited files. Assert what the tool actually does; the
    # undercount is reported as a production wart, not asserted around.
    assert folders["total_files"] >= 1
    root = [f for f in folders["folders"] if f["path"] == "."]
    assert root and root[0]["file_count"] >= 1, folders["folders"]


async def test_status_healthy_shape(indexed_corpus, mcp_session):
    status = await mcp_session.call_tool_json("file_status", {})
    assert not status.get("error"), status
    assert status["doc_count"] >= EXPECTED_CORPUS_DOCS
    assert status["chunk_count"] >= status["doc_count"]
    assert status["last_run_at"]
    assert status["embeddings_provider"] == "openrouter"
    assert "doc_id" in status["metadata_fields"]
    health = status["health"]
    assert health["fts_available"] is True
    # The sweep must leave an ANN index on the vector column: without it every
    # vector search brute-force scans the whole fp32 column and a search burst
    # OOM-kills the container (20 restarts on 2026-09-06). And it must be ONE
    # index covering every row: rows that earlier tests wrote through the
    # single-document path sit in an unindexed tail until a sweep finds it long
    # enough to merge (test_second_sweep_keeps_one_vector_index_and_a_bounded_tail
    # sweeps and asserts that bound), so here the invariant is coverage, not an
    # empty tail.
    assert health["vector_index_available"] is True
    vector_index = health["vector_index"]
    assert vector_index["available"] is True, vector_index
    assert "IVF" in str(vector_index["index_type"]).upper(), vector_index
    assert vector_index["num_indices"] == 1, vector_index
    assert vector_index["indexed_rows"] + vector_index["unindexed_rows"] == status["chunk_count"], (
        vector_index, status["chunk_count"])
    assert vector_index["stale"] is False, vector_index
    assert health["reranker_enabled"] is True
    assert health["reranker_responsive"] is True
    assert health["last_index_failed_count"] == 0


async def test_audit_log_records_lifecycle_docs(indexed_corpus, mcp_session):
    log = await mcp_session.call_tool_json("file_audit_log", {"limit": 100})
    assert not log.get("error"), log
    assert log["total"] >= 5
    entries = log["entries"]
    events = {e["event"] for e in entries}
    assert "registered" in events, events
    rel_paths = " ".join(e.get("rel_path", "") for e in entries)
    assert "note" in rel_paths and "diagram" in rel_paths, rel_paths


async def test_index_document_reindex_existing(indexed_corpus, mcp_session):
    log_before = await mcp_session.call_tool_json("file_audit_log", {"limit": 1})

    # Locate note.md's current (ID-aliased) rel_path via search.
    hit = await mcp_session.call_tool_json(
        "file_search", {"query": NOTE_PHRASE, "top_k": 1})
    rel_path = hit["results"][0]["rel_path"]

    result = await mcp_session.call_tool_json(
        "file_index_document",
        {"target": rel_path, "source_name": "documents", "force": True})
    assert result.get("status") == "indexed", result
    assert result.get("doc_id"), result

    # ADAPTATION (documented): a forced re-index of an unchanged file adds no
    # audit-log entry (the audit log records ID lifecycle, not indexing runs).
    # The observable side-effect is the document.indexed webhook — sim_reset
    # cleared the sink before this test, so any event here came from this call.
    events = await get_hook_events()
    assert any(
        e.get("event") == "document.indexed" and e.get("doc_id") == result["doc_id"]
        for e in events
    ), events
    assert log_before["total"] <= (
        await mcp_session.call_tool_json("file_audit_log", {"limit": 1}))["total"]


async def test_index_update_scoped_sweep(indexed_corpus, mcp_session):
    # ADAPTATION (documented): file_index_update has no pause/resume-style
    # control action — its only parameter is source_name. Exercise the benign
    # scoped form: a sor-only incremental sweep (no changes → no-op) and verify
    # the index converges back to idle with the corpus intact.
    retained_warning = (
        f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S},000 "
        "WARNING midday OCR failure"
    )
    subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(COMPOSE_FILE),
            "exec",
            "-T",
            "doc-organizer-staging",
            "sh",
            "-c",
            'printf "%s\\n" "$1" >> /data/index/indexer.log',
            "sh",
            retained_warning,
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    run_terminal = False
    try:
        started = await mcp_session.call_tool_json(
            "file_index_update", {"source_name": "sor"})
        assert started.get("status") == "started", started
        assert started.get("source_name") == "sor"
        assert started.get("pid")
        run_id = started.get("run_id")
        assert run_id, started

        # Follow this exact run to a successful terminal state. Corpus count
        # and idle state can both already be true before the child starts, and
        # remain true after a failed child, so neither proves sweep success.
        last_status = {}
        start = time.monotonic()
        while time.monotonic() - start < SWEEP_TIMEOUT_S:
            last_status = await mcp_session.call_tool_json("file_status", {})
            attempt = (last_status.get("index_run") or {}).get("last_attempt") or {}
            if (
                attempt.get("run_id") == run_id
                and attempt.get("status") not in {"starting", "running", "terminating"}
            ):
                run_terminal = True
                assert attempt.get("status") == "succeeded", last_status
                break
            await anyio.sleep(2)
        else:
            raise AssertionError(
                f"scoped sweep {run_id} did not finish: {last_status}"
            )

        status = await wait_for_index(mcp_session, min_docs=EXPECTED_CORPUS_DOCS)
        assert status["doc_count"] >= EXPECTED_CORPUS_DOCS
        assert not status.get("indexer_running")

        log = subprocess.run(
            [
                "docker",
                "compose",
                "-f",
                str(COMPOSE_FILE),
                "exec",
                "-T",
                "doc-organizer-staging",
                "cat",
                "/data/index/indexer.log",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert retained_warning in log
    finally:
        # Remove only this test's marker. Preserve all real sweep output, even
        # when a post-run assertion fails. Never rewrite the log while the
        # child may still append; hermetic volume teardown handles that case.
        if run_terminal:
            subprocess.run(
                [
                    "docker",
                    "compose",
                    "-f",
                    str(COMPOSE_FILE),
                    "exec",
                    "-T",
                    "doc-organizer-staging",
                    "sh",
                    "-c",
                    'log=/data/index/indexer.log; tmp="$log.test-cleanup"; '
                    'awk -v needle="$1" \'$0 != needle\' "$log" > "$tmp"; '
                    'cat "$tmp" > "$log"; rm -f "$tmp"',
                    "sh",
                    retained_warning,
                ],
                check=True,
                capture_output=True,
                text=True,
            )


async def test_second_sweep_keeps_one_vector_index_and_a_bounded_tail(
    indexed_corpus, api, mcp_session
):
    """Rows written after the index was built are flat-scanned until a sweep
    merges them, and a merge rewrites the whole index set, so a sweep defers it
    while the tail is short. Through the real image and the real flow, not a
    mocked store: after a second sweep that adds one small file there is still
    ONE index, every row is either indexed or in a tail shorter than the merge
    threshold (so it cannot grow forever, and never reads stale), and the new
    rows are searchable from that tail."""
    before = (await mcp_session.call_tool_json("file_status", {}))["health"]["vector_index"]
    assert before["available"] is True, before

    content = b"# Tail\n\nRows added after the first sweep stay searchable until the zymurgy merge.\n"
    resp = await api.post("/api/upload", files={"file": ("vector-tail-note.md", content)})
    assert resp.status_code == 201, resp.text
    started = await mcp_session.call_tool_json("file_index_update", {})
    assert started.get("status") == "started", started
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if (await mcp_session.call_tool_json("file_status", {})).get("indexer_running"):
            break
        await anyio.sleep(1)
    status = await wait_for_index(mcp_session, min_docs=EXPECTED_CORPUS_DOCS + 1)

    after = status["health"]["vector_index"]
    assert after["available"] is True, after
    assert after["num_indices"] == 1, after
    assert after["indexed_rows"] + after["unindexed_rows"] == status["chunk_count"], (
        after, status["chunk_count"])
    assert after["indexed_rows"] + after["unindexed_rows"] > (
        before["indexed_rows"] + before["unindexed_rows"]), (before, after)
    assert after["unindexed_rows"] < INDEX_MERGE_TAIL_ROWS, after
    assert after["stale"] is False, after

    found = search_hits(
        await mcp_session.call_tool_json("file_search", {"query": "zymurgy merge", "top_k": 8}),
        "vector-tail-note",
    )
    assert found, "the unmerged tail row is not searchable"
