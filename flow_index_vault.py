"""Prefect flow: scan vault, diff with store, process docs, delete removed, log stats.

Uses LlamaIndex for chunking (SentenceSplitter) and embeddings.
Storage via our LanceDBStore (which wraps LlamaIndex's LanceDBVectorStore).
Extraction via extractors.py (Markdown, PDF, images, audio/video, documents,
spreadsheets, plain text).

Chunking enhancements:
- Contextual headers: each chunk is prepended with document metadata
  (title, type, folder, tags, page/section) before embedding so that
  chunks are self-describing and retrieve better in isolation.
- Heading-aware splitting for Markdown: text is first split at heading
  boundaries (h1-h3), then SentenceSplitter runs within each section.
  Each chunk carries its heading hierarchy as context.

LLM document enrichment (optional):
- When enrichment.enabled is true, the configured LLM provider extracts
  structured metadata (summary, doc_type, entities, topics, keywords,
  key_facts) from every new/modified document before chunking.
- Summary and topics are prepended to chunk contextual headers.
- All enrichment fields are stored in LanceDB for filtering and search.

Auto-recovery:
- After indexing, the flow validates the table is readable.
- If LanceDB corruption is detected (missing files from interrupted writes),
  it walks versions backward, exports data from the last clean version,
  and recreates the table automatically.

Complex objects (store, embed_provider, splitter, ocr_provider, media_provider) are built inside
the flow and passed to tasks via a shared module-level dict (_RUNTIME) rather
than as task arguments.  This avoids Prefect 3's input-serialisation warnings
while keeping the flow easy to read.
"""

from document_acceptance import STAGING_PREFIX, identity_scan

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Executor, wait
from contextlib import nullcontext
from contextvars import ContextVar, copy_context
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence

from prefect import flow, task
from prefect.logging import get_run_logger


def _get_logger():
    """Get a Prefect run logger if available, otherwise fall back to stdlib."""
    try:
        return get_run_logger()
    except Exception:
        return logging.getLogger(__name__)

from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
from llama_index.core.node_parser import SentenceSplitter

from communication_context import (
    SidecarContextProvider,
    build_context_provider_from_records,
    communication_item_from_record,
    envelope_metadata,
    format_context_envelope_for_prompt,
    repair_sidecar_context,
)
from attachment_context_refresh import (
    context_text_from_sidecar,
    refresh_documents_context,
)
from core import enrichment_telemetry, lance_session
from core.config import filesystem_source_roots, load_config
from core.index_freshness import content_timestamp, record_indexed_content
from core.index_request_queue import IndexRequest, IndexRequestQueue
from core.index_write_lock import IndexWriteLockBusy, index_write_lock
from core.artifacts import is_communication_sidecar
from core.dedupe import compute_file_identity
from core.resilience import CircuitOpenError, TransientError, is_transient
from core import degraded_policy, standing_conditions
from core.skip_policy import (
    actionable_skip_docs,
    content_terminal_skip_reasons,
    is_permanent_skip_entry,
)
from core.sensitive_content import (
    redact_sensitive_text,
    sanitize_metadata,
    sanitize_sensitive_content,
)
from core.source_types import SOURCE_TYPE_BY_EXTENSION, canonical_source_type
from core.suggested_folder import REASON_SNAPPED, is_case_folder
from doc_enrichment import (
    ENRICHMENT_FIELDS,
    ENRICHMENT_INPUT_HASH_FIELD,
    enrich_document,
    empty_enrichment,
)
from core.doc_type_vocabulary import sync_doc_type_taxonomy
from extractors import (
    CONTENT_MISSING,
    Degradation,
    begin_degradation_capture,
    collapse_runaway_repetition,
    collect_degradations,
    collect_skips,
    note_skip,
    derive_folder,
    extract_text,
    extract_title,
    normalize_tags,
    note_degradation,
)
from providers.embed import build_embed_provider
from providers.embed.base import EmbedProvider
from providers.media import DEFAULT_VIDEO_MODEL, build_media_provider
from providers.ocr import build_ocr_provider
from doc_id_store import (
    DocIDStore, StrandedCohortError, document_origin, extract_id_from_filename,
    inject_id_into_filename,
    strip_id_from_filename as _strip_id_from_filename,
)
from core.tracing import get_tracer, setup_tracing
from memory_observer import MemoryObserver
from core.hook_outbox import HookOutbox
from hooks.delivery import drain_due, queue_event, send_enqueued
from hooks.events import build_document_indexed_event, build_document_not_indexable_event
from lancedb_store import (
    LanceDBStore,
    compaction_is_due,
    index_merge_due,
    open_store_with_recovery,
    vector_index_settings_from_config,
)
from markdown_link_repair import build_doc_id_aliases, repair_markdown_links

# Lazy tracer: module-level caching is safe, it resolves the provider per call.
# Spans are no-ops unless setup_tracing() ran with tracing.enabled: true.
_tracer = get_tracer("pipeline")


# Module-level runtime context populated by the flow, read by tasks.
# Avoids passing unpickleable objects as Prefect task arguments.
_RUNTIME: dict[str, Any] = {}
_LOCKED_INDEX_CONFIG: ContextVar[dict | None] = ContextVar(
    "locked_index_config",
    default=None,
)
_DEFAULT_MAX_CHUNKS_PER_DOCUMENT = 64


def _measure_index_memory(subphase: str, doc_id: str):
    observer = _RUNTIME.get("memory_observer")
    measure = getattr(observer, "measure", None)
    if not callable(measure):
        return nullcontext()
    return measure(subphase, doc_id=doc_id)


# --- Helpers ---


class TaxonomyUsageAccumulator:
    """Thread-safe in-memory queue for taxonomy usage increments."""

    def __init__(self) -> None:
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def add(self, entry_id: str) -> None:
        entry_id = (entry_id or "").strip()
        if not entry_id:
            return
        with self._lock:
            self._counts[entry_id] += 1

    def add_many(self, entry_ids) -> None:
        for entry_id in entry_ids:
            self.add(str(entry_id))

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))

    def drain(self) -> dict[str, int]:
        with self._lock:
            counts = dict(sorted(self._counts.items()))
            self._counts.clear()
            return counts

    def discard(self, counts: dict[str, int]) -> None:
        """Remove counts only after the external taxonomy write succeeds."""
        with self._lock:
            for entry_id, delta in counts.items():
                remaining = self._counts.get(entry_id, 0) - int(delta)
                if remaining > 0:
                    self._counts[entry_id] = remaining
                else:
                    self._counts.pop(entry_id, None)


def _taxonomy_usage_ids_from_enrichment(
    enrichment: dict[str, str],
    case_folder_patterns: Iterable[str] | None = None,
) -> list[str]:
    ids: list[str] = []
    for tag in (enrichment.get("enr_suggested_tags") or "").split(","):
        tag = tag.strip()
        if tag:
            ids.append(f"tag:{tag}")
    folder = (enrichment.get("enr_suggested_folder") or "").strip()
    # A model pick never raises a person/case folder's usage_count. The most
    # used folders are injected into every enrichment prompt, so counting a
    # wrong case pick advertised that case to the next unrelated document.
    if folder and not is_case_folder(folder, case_folder_patterns):
        ids.append(f"folder:{folder}")
    for doc_type in (enrichment.get("enr_doc_type") or "").split(","):
        doc_type = doc_type.strip()
        if doc_type:
            ids.append(f"doc_type:{doc_type}")
    return ids


def _note_enrichment_counter(name: str, delta: int = 1) -> None:
    if delta <= 0:
        return
    counters = _RUNTIME.setdefault("_enrichment_counters", {})
    counters[name] = int(counters.get(name, 0)) + int(delta)


def _existing_enrichment_from_store(store, doc_id: str) -> dict[str, str]:
    """Read previously stored enrichment fields for stickiness / input-hash reuse."""
    if store is None or not doc_id:
        return {}
    try:
        chunks = store.get_doc_chunks(doc_id)
    except Exception:
        return {}
    if not chunks:
        return {}
    hit = chunks[0]
    result: dict[str, str] = {}
    for field in ENRICHMENT_FIELDS:
        value = getattr(hit, field, None)
        if value is None and getattr(hit, "extra_metadata", None):
            value = hit.extra_metadata.get(field)
        result[field] = "" if value is None else str(value)
    hash_value = getattr(hit, ENRICHMENT_INPUT_HASH_FIELD, None)
    if hash_value is None and getattr(hit, "extra_metadata", None):
        hash_value = hit.extra_metadata.get(ENRICHMENT_INPUT_HASH_FIELD)
    if hash_value:
        result[ENRICHMENT_INPUT_HASH_FIELD] = str(hash_value)
    return result


def _strip_enrichment_internal_keys(enrichment: dict[str, str]) -> dict[str, str]:
    """Drop counter/diagnostic keys that must not be written into chunk metadata."""
    return {
        key: value
        for key, value in enrichment.items()
        if not key.startswith("_")
    }


def _queue_taxonomy_usage(
    enrichment: dict[str, str],
    accumulator: TaxonomyUsageAccumulator | None,
    case_folder_patterns: Iterable[str] | None = None,
) -> None:
    if accumulator is not None:
        accumulator.add_many(
            _taxonomy_usage_ids_from_enrichment(enrichment, case_folder_patterns)
        )


def _flush_taxonomy_usage(taxonomy_store, accumulator: TaxonomyUsageAccumulator | None, logger) -> None:
    if taxonomy_store is None or accumulator is None:
        return
    counts = accumulator.snapshot()
    if not counts:
        return
    try:
        if hasattr(taxonomy_store, "increment_usage_many"):
            taxonomy_store.increment_usage_many(counts)
        else:
            for entry_id, delta in counts.items():
                for _ in range(delta):
                    taxonomy_store.increment_usage(entry_id)
        accumulator.discard(counts)
        logger.info("Taxonomy usage updated for %d entries", len(counts))
    except Exception as exc:
        _RUNTIME.setdefault("_warnings", []).append(f"taxonomy_usage_failed:{exc}")
        logger.warning("Failed to flush taxonomy usage: %s", exc)


_SOURCE_TYPE_MAP = SOURCE_TYPE_BY_EXTENSION


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
_COMMUNICATION_METADATA_KEYS = (
    "source",
    "origin_source",
    "message_id",
    "source_message_id",
    "channel_id",
    "source_channel_id",
    "channel_name",
    "thread_id",
    "sender",
    "sent_at",
    "batch_key",
    "attachment_index",
    "sidecar_path",
    "message_body",
    "media_type",
    "original_filename",
)


def _split_markdown_by_headings(text: str) -> list[tuple[str, str]]:
    """Split markdown at heading boundaries (h1-h3).

    Returns (heading_breadcrumb, section_text) pairs.  The breadcrumb tracks
    the heading hierarchy, e.g. "Setup > Prerequisites".  Text before the
    first heading gets an empty breadcrumb.  Each section includes its own
    heading line so the content is self-contained.
    """
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", preamble))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        heading_text = match.group(2).strip()

        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, heading_text))

        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()

        if section_text:
            breadcrumb = " > ".join(h[1] for h in heading_stack)
            sections.append((breadcrumb, section_text))

    return sections


def _communication_caption_text(metadata: dict[str, Any]) -> str:
    return str(metadata.get("message_body") or "").strip()


def _with_communication_caption(text: str, metadata: dict[str, Any]) -> str:
    caption = _communication_caption_text(metadata)
    if not caption:
        return text
    if text.strip():
        return f"Communication message/caption: {caption}\n\nAttachment content:\n{text}"
    return f"Communication message/caption: {caption}"


def _build_chunk_context(
    doc_meta: dict,
    page: int | None = None,
    section: str | None = None,
) -> str:
    """Build a minimal contextual header prepended to chunk text before embedding.

    Keeps only what's needed to situate the chunk within its parent document.
    Deliberately lean to avoid diluting lexical (FTS/BM25) retrieval with
    metadata terms — all metadata is stored in separate LanceDB columns and
    searchable via filters.

    Example output::

        [Document: TaxReturn | Topics: tax filing | Page: 31]
        Summary: Joint federal tax filing for 2022.

        <actual chunk text>
    """
    parts: list[str] = []
    if doc_meta.get("title"):
        parts.append(f"Document: {doc_meta['title']}")
    if doc_meta.get("enr_topics"):
        parts.append(f"Topics: {doc_meta['enr_topics']}")
    if page is not None:
        parts.append(f"Page: {page}")
    if section:
        parts.append(f"Section: {section}")
    if not parts:
        return ""

    header = f"[{' | '.join(parts)}]"
    summary = doc_meta.get("enr_summary", "")
    if summary:
        header += f"\nSummary: {summary}"
    return header + "\n\n"


def _semantic_subsplit(text: str, semantic_splitter) -> list[str]:
    """Use SemanticSplitterNodeParser to find topic boundaries in large text."""
    from llama_index.core.schema import Document as LIDocument

    doc = LIDocument(text=text)
    nodes = semantic_splitter.get_nodes_from_documents([doc])
    return [n.text for n in nodes if n.text.strip()]


# NLTK (seen on 3.10.4) runs the sentence tokenizer's regex under ONE wall-clock
# deadline (nltk.redos.DEFAULT_TIMEOUT, 5 s) for a whole text: the scan is lazy,
# so the deadline also covers the tokenizer's own per-sentence work and every
# moment this thread waits for the interpreter. A large table (a 24 MB workbook
# is ~44M characters, ~44 s of splitting) can never finish inside it, and a
# half-megabyte CSV misses it whenever the indexer is busy. The TimeoutError
# then read as a provider outage, so the document was deferred and retried on
# every run without ever being indexed. Handing the splitter bounded pieces
# keeps each scan a small fraction of the deadline however long the text is.
_SENTENCE_SPLIT_SEGMENT_CHARS = 200_000


def _bounded_text_segments(text: str, limit: int) -> list[str]:
    """Cut *text* into pieces of at most *limit* characters, preferring to cut
    after a newline, else after whitespace, else exactly at the limit."""
    if len(text) <= limit:
        return [text]
    segments: list[str] = []
    start = 0
    while len(text) - start > limit:
        window_end = start + limit
        cut = text.rfind("\n", start, window_end)
        if cut <= start:
            cut = text.rfind(" ", start, window_end)
        end = cut + 1 if cut > start else window_end
        segments.append(text[start:end])
        start = end
    if start < len(text):
        segments.append(text[start:])
    return segments


def _split_without_sentences(splitter, text: str) -> list[str]:
    """Chunk *text* on whitespace only, to the splitter's own size and overlap."""
    from llama_index.core.node_parser import TokenTextSplitter

    return TokenTextSplitter(
        chunk_size=splitter.chunk_size,
        chunk_overlap=splitter.chunk_overlap,
    ).split_text(text)


def _split_text_bounded(
    splitter, text: str, max_chunks: int | None = None
) -> list[str]:
    """``splitter.split_text`` that cannot fail on the sentence time limit.

    Text is split in bounded pieces (see _SENTENCE_SPLIT_SEGMENT_CHARS). A piece
    that still exceeds the tokenizer's deadline is chunked on whitespace instead:
    the limit is a property of the text and the load, never of a provider, so
    deferring the document for a later run cannot be relied on to help.

    With *max_chunks*, splitting stops at the first piece boundary after more
    than that many chunks exist. The caller keeps at most *max_chunks* of them,
    so the rest of a huge text is never split at all; returning one more than
    the cap keeps the caller able to tell that the text was cut short.
    """
    chunks: list[str] = []
    for segment in _bounded_text_segments(text, _SENTENCE_SPLIT_SEGMENT_CHARS):
        if max_chunks is not None and len(chunks) > max_chunks:
            break
        try:
            chunks.extend(splitter.split_text(segment))
        except TimeoutError:
            _get_logger().warning(
                "Sentence splitting exceeded its time limit on a %d-character "
                "piece; chunking that piece on whitespace instead",
                len(segment),
            )
            note_degradation("sentence_split_time_limit", transient=False)
            chunks.extend(_split_without_sentences(splitter, segment))
    return chunks


def _split_section(
    text: str,
    splitter,
    semantic_splitter=None,
    semantic_threshold: int = 0,
    max_chunks: int | None = None,
) -> list[str]:
    """Split a text section into chunks.

    *max_chunks* is how many the caller can still keep; see _split_text_bounded.

    If the section exceeds *semantic_threshold* and a semantic splitter is
    available, it first finds topic boundaries via embedding similarity,
    then runs SentenceSplitter within each topic sub-section.  Otherwise
    falls back to SentenceSplitter directly.
    """
    if semantic_splitter and semantic_threshold and len(text) > semantic_threshold:
        sub_sections = _semantic_subsplit(text, semantic_splitter)
        chunks: list[str] = []
        for sub in sub_sections:
            if max_chunks is not None and len(chunks) > max_chunks:
                break
            chunks.extend(
                _split_text_bounded(
                    splitter,
                    sub,
                    None if max_chunks is None else max_chunks - len(chunks),
                )
            )
        return chunks
    return _split_text_bounded(splitter, text, max_chunks)


class _DocumentChunkBudget:
    """Bound one document's embedding/write expansion across all split paths."""

    def __init__(self, doc_id: str, max_chunks: int, logger_obj):
        self._doc_id = doc_id
        self._max_chunks = max_chunks
        self._logger = logger_obj
        self._kept = 0
        self._reported = False

    @property
    def remaining(self) -> int:
        """How many more chunks this document may keep."""
        return max(0, self._max_chunks - self._kept)

    def take(self, chunks: list[str]) -> list[str]:
        remaining = self.remaining
        kept = chunks[:remaining]
        self._kept += len(kept)
        if len(chunks) > remaining and not self._reported:
            self._reported = True
            self._logger.warning(
                "Chunk expansion limited for %s: generated more than %d chunks; "
                "embedding and storage capped at configured limit",
                self._doc_id,
                self._max_chunks,
            )
            note_degradation("chunk_expansion_limited", transient=False)
        return kept


def _matches_any(rel_str: str, patterns: list[str]) -> bool:
    """Check if a vault-relative path matches any glob pattern (supports ** for any depth)."""
    import fnmatch
    for pat in patterns:
        # fnmatch doesn't handle ** well; expand: **/*.md should match both root and nested
        if pat.startswith("**/"):
            # Match the suffix at any depth: *.md for root, **/*.md for nested
            suffix = pat[3:]  # e.g. "*.md"
            if fnmatch.fnmatch(rel_str, suffix):
                return True
            if fnmatch.fnmatch(rel_str, pat):
                return True
            # Also try: any/path/*.md via full glob
            if fnmatch.fnmatch(rel_str, "*/" + suffix):
                return True
            # Recursive match via os-level
            parts = rel_str.split("/")
            if fnmatch.fnmatch(parts[-1], suffix):
                return True
        else:
            if fnmatch.fnmatch(rel_str, pat):
                return True
    return False


def _is_communication_sidecar(path: Path) -> bool:
    """True if a .json file is an attachment communication sidecar.

    Sidecars carry message/media/channel context for a sibling attachment and
    are consumed by the communication-context provider, not indexed as docs.
    Detected by the schema: a top-level 'media' object plus at least one other
    sidecar key. Parses the file (capped at 2 MB) rather than peeking a head
    window, because the 'context' block of nearby messages can push the marker
    keys arbitrarily far into the file.
    """
    return is_communication_sidecar(path)


# --- Tasks (one responsibility each) ---


def _file_matches_stored_identity(
    doc_id_store: DocIDStore, doc_id: str, full_path: Path
) -> bool:
    """True if full_path's bytes match the registry's recorded content identity.

    Rows that predate the dedupe pass carry no hash and cannot be checked —
    treat those as matching rather than refusing every legacy move.
    """
    stored = doc_id_store.stored_file_identity(doc_id)
    if stored is None:
        return True
    size_bytes, content_hash = stored
    try:
        if full_path.stat().st_size != size_bytes:
            return False
        return compute_file_identity(full_path).content_hash == content_hash
    except OSError:
        return False


class _SweepLedger:
    """Per-scan tally of contested filename tokens and how they were resolved.

    A stream of `ID collision` warnings cannot distinguish a sweep that cleared
    62 claims from one re-deciding the same 62 for the fourth time — which is
    how 62 / 0 / 43 / 117 across four scans of one unchanged vault read as
    progress (#0545). Every scan therefore states what it saw and what it
    actually changed, and the invariant ``contested == retokenized + remaining``
    holds: a claim is either cleared off the filename or still stamped on it.

    ``remaining`` is the number that must fall to zero for the sweep to have
    converged. It stays positive for deposit-owned paths, whose filenames an
    external producer owns and the scan may never rewrite — real, standing
    residue that must be visible rather than silently counted as resolved.
    """

    __slots__ = ("contested", "retokenized", "remaining")

    def __init__(self) -> None:
        self.contested = 0
        self.retokenized = 0
        self.remaining = 0

    def cleared(self) -> None:
        """A rejected claim whose file now carries its fresh ID on disk."""
        self.contested += 1
        self.retokenized += 1

    def unresolved(self) -> None:
        """A rejected claim whose stale token survives in the filename."""
        self.contested += 1
        self.remaining += 1

    def log_summary(self, logger) -> None:
        logger.info(
            "Doc-ID sweep: %d contested / %d re-tokenized / %d remaining",
            self.contested, self.retokenized, self.remaining,
        )


@identity_scan
def scan_filesystem_records(
    vault_root: str | Path,
    include: list[str],
    exclude: list[str],
    doc_id_store: DocIDStore | None = None,
    logger=None,
    no_rename_prefixes: list[str] | None = None,
) -> list[dict]:
    """Scan vault; return list of file records as dicts.

    Each file gets a persistent 5-char base-62 doc_id embedded in its filename
    as @XXXXX@. Files already carrying an ID keep it; new files get one assigned
    and are renamed on disk.

    Paths under no_rename_prefixes are deposit-owned (e.g. email-attachment
    capture dirs): an external process owns those filenames and re-deposits
    any file it no longer sees, so renaming creates an endless duplicate loop
    (deposit -> rename -> "missing" -> re-deposit). Those files keep their
    names; their doc_id lives only in the registry, keyed by relative path.

    A filename token is an identity *claim*, not a grant: external producers
    mint their own @NNNNN@ tokens (attachment counters, review copies), so a
    token is only honored when this registry issued it — and only re-pointed
    to a new path when the registered file is actually gone (a real move).
    Any other claim gets a fresh ID. The one exception is a scan over an
    empty registry (lost/rebuilt), where filenames are the only surviving
    ID record and every token is adopted as-is.
    """
    root = Path(vault_root)
    norm_prefixes = [p.strip("/") + "/" for p in (no_rename_prefixes or []) if p.strip("/")]
    if not root.exists():
        return []

    if logger is None:
        logger = _get_logger()

    adopt_unknown_ids = doc_id_store is not None and doc_id_store.count() == 0

    records = []
    ledger = _SweepLedger()
    renamed_paths: dict[str, str] = {}
    # Track IDs seen this scan to detect collisions (two files with same @XXXXX@)
    seen_ids: dict[str, str] = {}  # doc_id → rel_path of first file seen

    # os.walk with followlinks=True so symlinked directories (e.g. NAS mounts) are traversed.
    # Path.rglob does not follow symlinks in Python 3.13+.
    # Track visited real paths to guard against symlink cycles.
    #
    # Traversal is sorted, because walk order decides identity: it picks which
    # file wins a contested token and the order fresh IDs are drawn from the
    # counter. os.walk yields whatever the filesystem hands back, so two scans
    # of an unchanged vault could adjudicate it differently and each blame the
    # other's result (#0545). Sorting makes a rescan reproduce its predecessor.
    visited: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in visited:
            continue
        visited.add(real)
        dirnames.sort()
        for fname in sorted(filenames):
            full_path = Path(dirpath) / fname
            if fname.startswith(STAGING_PREFIX):
                # The identity lock excludes active uploads, and pending
                # journals were recovered before the walk. Remaining staging
                # files died before their journal committed (or after ACK).
                if doc_id_store:
                    full_path.unlink(missing_ok=True)
                continue
            rel_str = str(full_path.relative_to(root)).replace("\\", "/")
            if _matches_any(rel_str, exclude):
                continue
            if not _matches_any(rel_str, include):
                continue
            try:
                stat = full_path.stat()
            except OSError:
                continue
            empty_file = stat.st_size == 0

            # Communication sidecars are metadata, not standalone documents.
            # Tokenless sidecars can skip immediately. Token-bearing sidecars
            # still need global identity adjudication below: producer-minted
            # tokens otherwise survive every audit sweep and keep colliding
            # with live documents. They are excluded from records after any
            # required re-tokenization, so they are never indexed on their own.
            is_communication_sidecar = (
                fname.lower().endswith(".json")
                and _is_communication_sidecar(full_path)
            )
            if is_communication_sidecar and extract_id_from_filename(fname) is None:
                continue

            # --- Persistent doc_id assignment ---
            claimed_token = extract_id_from_filename(fname)
            existing_id = claimed_token
            # A path that already has a registered identity was adjudicated on
            # an earlier sweep: deposit-owned (no-rename) and rename-failed
            # files keep their stale token in the filename forever, and resolve
            # by path below. Re-logging the same collision every sweep would
            # bury the audit log — but the claim is still counted, so the
            # ledger keeps reporting the standing residue.
            path_adjudicated = False
            if existing_id and doc_id_store:
                path_adjudicated = doc_id_store.lookup_id(rel_str) is not None
                # Check for retired ID: was this ID previously deleted?
                # Copy-pasted files may carry a stale @XXXXX@ from a deleted doc.
                if doc_id_store.is_retired(existing_id):
                    if not path_adjudicated:
                        retired = doc_id_store.retired_info(existing_id)
                        last_path = retired["last_path"] if retired else "unknown"
                        logger.warning(
                            "Retired ID %s (was %s) found on %s — assigning fresh ID",
                            existing_id, last_path, rel_str,
                        )
                        doc_id_store.log_event(
                            DocIDStore.COLLISION, existing_id, rel_str,
                            detail=f"retired ID, previously used by {last_path}",
                        )
                    existing_id = None  # fall through to "no ID" path below
                # Check for collision: another file already claimed this ID
                elif existing_id in seen_ids:
                    # Collision! Re-assign a fresh ID to this file
                    if not path_adjudicated:
                        logger.warning(
                            "ID collision: %s already used by %s — re-assigning %s",
                            existing_id, seen_ids[existing_id], rel_str,
                        )
                        doc_id_store.log_event(
                            DocIDStore.COLLISION, existing_id, rel_str,
                            detail=f"already claimed by {seen_ids[existing_id]}",
                        )
                    existing_id = None  # fall through to "no ID" path below
                else:
                    stored_path = doc_id_store.lookup_path(existing_id)
                    if stored_path is None and not adopt_unknown_ids:
                        # Token this registry never issued (producer-minted or
                        # copied in from elsewhere) — not an identity claim.
                        # Adopting it would also plant a collision in the
                        # counter's future ID space.
                        if not path_adjudicated:
                            logger.warning(
                                "Unissued ID %s on %s — assigning fresh ID",
                                existing_id, rel_str,
                            )
                            doc_id_store.log_event(
                                DocIDStore.COLLISION, existing_id, rel_str,
                                detail="token never issued by this registry",
                            )
                        existing_id = None  # fall through to "no ID" path below
                    elif (
                        stored_path is not None
                        and stored_path != rel_str
                        and (root / stored_path).is_file()
                    ):
                        # The ID's registered file still exists elsewhere, so
                        # this is a copy or a forged claim, not a move — the
                        # registered owner keeps the ID regardless of which
                        # file the walk visits first.
                        if not path_adjudicated:
                            logger.warning(
                                "ID %s belongs to %s which still exists — re-assigning %s",
                                existing_id, stored_path, rel_str,
                            )
                            doc_id_store.log_event(
                                DocIDStore.COLLISION, existing_id, rel_str,
                                detail=f"still owned by {stored_path}",
                            )
                        existing_id = None  # fall through to "no ID" path below
                    elif (
                        stored_path is not None
                        and stored_path != rel_str
                        and not _file_matches_stored_identity(
                            doc_id_store, existing_id, full_path
                        )
                    ):
                        # The registered file is gone, but these bytes don't
                        # match the row's recorded content identity — a
                        # vanished owner's token re-surfacing on unrelated
                        # content (producer copy), not a move.
                        if not path_adjudicated:
                            logger.warning(
                                "ID %s vanished from %s but %s carries different "
                                "content — assigning fresh ID",
                                existing_id, stored_path, rel_str,
                            )
                            doc_id_store.log_event(
                                DocIDStore.COLLISION, existing_id, rel_str,
                                detail=f"content mismatch with vanished {stored_path}",
                            )
                        existing_id = None  # fall through to "no ID" path below
                    else:
                        doc_id = existing_id
                        seen_ids[doc_id] = rel_str
                        # Register/update mapping in SQLite (a real move, or a
                        # bootstrap adoption on an empty registry)
                        if stored_path != rel_str:
                            doc_id_store.register(doc_id, rel_str)

            # The token was rejected above: the file claimed an identity it is
            # not entitled to, and gets a fresh one below. Whether that fresh
            # ID also reaches the filename decides cleared vs. unresolved.
            claim_rejected = claimed_token is not None and existing_id is None

            # Preserve shared filenames while continuing registry-based indexing.
            # A configured but unavailable audit also preserves the filename.
            from core.share_guard import preserve_shared_path

            if existing_id is None and doc_id_store and (
                any(rel_str.startswith(p) for p in norm_prefixes)
                or preserve_shared_path(full_path)
            ):
                # Deposit-owned path: never rename. Identity comes from the
                # registry keyed by relative path.
                doc_id = doc_id_store.lookup_id(rel_str)
                if doc_id is None:
                    doc_id = doc_id_store.next_id()
                    doc_id_store.register(doc_id, rel_str)
                seen_ids[doc_id] = rel_str
                if claim_rejected:
                    # The producer owns this filename, so the contested token
                    # stays on disk no matter how often the sweep runs. Say so
                    # once, and keep counting it every scan.
                    if not path_adjudicated:
                        logger.warning(
                            "Claim %s on deposit-owned %s cannot be cleared from "
                            "the filename — identity is %s in the registry",
                            claimed_token, rel_str, doc_id,
                        )
                        doc_id_store.log_event(
                            DocIDStore.RETOKENIZED, doc_id, rel_str,
                            detail=(
                                f"replaces contested claim {claimed_token}; "
                                "filename is deposit-owned and unchanged"
                            ),
                        )
                    ledger.unresolved()
            elif existing_id is None and doc_id_store:
                # No ID in filename (or collision stripped it) — assign one and rename
                doc_id = doc_id_store.next_id()
                old_rel_str = rel_str
                # Strip any old @XXXXX@ from filename before injecting new one
                clean_fname = _strip_id_from_filename(fname)
                new_fname = inject_id_into_filename(clean_fname, doc_id)
                new_full_path = full_path.parent / new_fname
                try:
                    full_path.rename(new_full_path)
                except OSError as exc:
                    # Rename failed (permissions, read-only mount, etc.)
                    # Fall back to using rel_path as doc_id — file stays un-tagged
                    logger.warning("Cannot rename %s → %s: %s", fname, new_fname, exc)
                    doc_id_store.log_event(
                        DocIDStore.RENAME_FAILED, doc_id, rel_str,
                        detail=str(exc),
                    )
                    doc_id = rel_str
                    doc_id_store.register(doc_id, rel_str)
                    seen_ids[doc_id] = rel_str
                    if claim_rejected:
                        ledger.unresolved()
                else:
                    full_path = new_full_path
                    rel_str = str(full_path.relative_to(root)).replace("\\", "/")
                    renamed_paths[old_rel_str] = rel_str
                    doc_id_store.register(doc_id, rel_str)
                    seen_ids[doc_id] = rel_str
                    if claim_rejected:
                        # Record which ID actually replaced the rejected claim.
                        # The warnings above say only what the scan *will* do;
                        # without this an operator cannot tell a resolved claim
                        # from one re-decided every run (#0545).
                        logger.warning(
                            "Re-tokenized %s: rejected claim %s replaced by fresh ID %s",
                            rel_str, claimed_token, doc_id,
                        )
                        doc_id_store.log_event(
                            DocIDStore.RETOKENIZED, doc_id, rel_str,
                            detail=f"replaces contested claim {claimed_token}",
                        )
                        ledger.cleared()
            elif not doc_id_store:
                # Fallback: no doc_id_store (shouldn't happen in normal flow)
                doc_id = rel_str

            if is_communication_sidecar:
                continue

            record = {
                "doc_id": doc_id,
                "rel_path": rel_str,
                "abs_path": str(full_path.resolve()),
                "mtime": stat.st_mtime,
                "size": stat.st_size,
                "ext": full_path.suffix.lower().lstrip(".") or "bin",
            }
            if empty_file:
                # Keep terminal scan decisions in the normal record stream so
                # the flow can persist them in the skip ledger. The key changes
                # on either size or nanosecond mtime, immediately re-admitting
                # a producer artifact once content arrives.
                record["skip_reason"] = "empty_file"
                record["change_hash"] = (
                    f"empty_file:{stat.st_size}:{stat.st_mtime_ns}"
                )
            records.append(record)

    # A full scan repairs historical broken links from the registry.  A
    # targeted scan stays cheap unless it actually renamed a file, in which
    # case inbound links to that file must be repaired immediately.
    full_link_repair = "**/*.md" in include or "**/*.markdown" in include
    if doc_id_store and (renamed_paths or full_link_repair):
        registered_paths = (
            (row["rel_path"] for row in doc_id_store.list_rows())
            if full_link_repair
            else ()
        )
        aliases = build_doc_id_aliases(root, registered_paths, renamed_paths)
        repair = repair_markdown_links(root, aliases, exclude=exclude, logger=logger)
        if repair.changed_paths:
            changed = set(repair.changed_paths)
            # Link repair happens after the walk so refresh the metadata that
            # diff_index_task uses to detect changed Markdown documents.
            for record in records:
                if record["rel_path"] not in changed:
                    continue
                try:
                    repaired_stat = Path(record["abs_path"]).stat()
                except OSError:
                    continue
                record["mtime"] = repaired_stat.st_mtime
                record["size"] = repaired_stat.st_size

    ledger.log_summary(logger)
    return records


@task
def scan_vault_task(vault_root: str | Path, include: list[str], exclude: list[str]) -> list[dict]:
    """Prefect wrapper for filesystem scan."""
    with _tracer.start_as_current_span("scan"):
        return scan_filesystem_records(
            vault_root,
            include,
            exclude,
            doc_id_store=_RUNTIME.get("doc_id_store"),
            logger=_get_logger(),
        )


@task
def diff_index_task(
    scanned: list[dict],
    stored_doc_mtimes: dict[str, float],
    stored_change_hashes: dict[str, str] | None = None,
) -> tuple[list[dict], list[str]]:
    """Compare scanned docs vs stored docs. Return (to_add_or_update, to_delete).

    Change detection is content-hash-first, mtime-fallback:
      - New doc (not in store) -> add.
      - If both the scanned record AND the stored doc carry a content
        change_hash, compare ONLY the hash. This is churn-proof: an upstream
        job that bumps a timestamp field without changing content produces the
        same hash and is correctly skipped, no matter what mtime says.
      - Otherwise fall back to mtime (filesystem docs, or docs not yet
        re-indexed under the hash scheme).
    A doc is deleted if it is stored but no longer scanned.
    """
    stored_change_hashes = stored_change_hashes or {}
    scanned_ids = {r["doc_id"] for r in scanned}
    stored_ids = set(stored_doc_mtimes.keys())

    to_add_or_update = []
    for r in scanned:
        doc_id = r["doc_id"]
        if doc_id not in stored_ids:
            to_add_or_update.append(r)  # new
            continue
        new_hash = r.get("change_hash") or ""
        old_hash = stored_change_hashes.get(doc_id) or ""
        if new_hash and old_hash:
            if new_hash != old_hash:
                to_add_or_update.append(r)  # content genuinely changed
            # else: identical content — skip even if mtime/updated_at moved
        elif r["mtime"] != stored_doc_mtimes.get(doc_id, 0.0):
            to_add_or_update.append(r)  # mtime fallback

    to_delete = list(stored_ids - scanned_ids)
    return to_add_or_update, to_delete


def _repair_communication_sidecars(
    scanned: list[dict],
    source_records_by_ns_doc_id: dict[str, object],
    communication_context_provider: Any,
    *,
    logger: logging.Logger | None = None,
) -> set[str]:
    """Backfill adjacent same-channel context into attachment sidecars."""
    if communication_context_provider is None:
        return set()

    repaired: set[str] = set()
    logger = logger or logging.getLogger(__name__)
    for doc in scanned:
        doc_id = str(doc.get("doc_id", ""))
        if not doc_id:
            continue
        record = source_records_by_ns_doc_id.get(doc_id)
        if record is None:
            continue
        metadata = getattr(record, "metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        item = communication_item_from_record(
            doc,
            metadata,
        )
        if item is None or not item.sidecar_path:
            continue

        try:
            envelope = communication_context_provider.get_context_envelope(item)
            if repair_sidecar_context(Path(item.sidecar_path), envelope):
                repaired.add(doc_id)
        except Exception as exc:
            logger.warning(
                "Communication sidecar repair failed for '%s': %s",
                doc_id,
                exc,
            )
            _RUNTIME.setdefault("_warnings", []).append(
                f"communication_sidecar_repair_failed:{doc_id}:{exc}"
            )
    return repaired


# The context-only refresh runs ahead of document processing. An upstream
# sender-name flip once repaired 558 sidecars in a single run and held
# new-message indexing for ~2 h (#3760), so the phase stops at this budget and
# hands the rest to the next run. Docs are refreshed in batches of one embed
# call and one Lance commit: an embed round trip costs about the same for one
# input as for fifty, and paying it per doc was the 8-12 s/doc (#3775).
_CONTEXT_REFRESH_BUDGET_SECONDS = 300.0
_CONTEXT_REFRESH_BATCH_SIZE = 50


def _context_refresh_pending_path(index_root: Path) -> Path:
    return Path(index_root) / "context_refresh_pending.json"


def _load_context_refresh_pending(index_root: Path) -> set[str]:
    """Docs whose repaired sidecar context a budgeted run did not re-embed yet."""
    try:
        payload = json.loads(
            _context_refresh_pending_path(index_root).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return set()
    docs = payload.get("docs") if isinstance(payload, dict) else None
    return {str(doc_id) for doc_id in docs} if isinstance(docs, list) else set()


def _save_context_refresh_pending(index_root: Path, doc_ids: set[str]) -> None:
    path = _context_refresh_pending_path(index_root)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(
            json.dumps({"docs": sorted(doc_ids)}, indent=2), encoding="utf-8"
        )
        os.replace(tmp_path, path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        logging.getLogger(__name__).warning(
            "Failed to save context refresh pending ledger: %s", exc
        )


def _context_refresh_candidates(
    *,
    repaired: set[str],
    pending: set[str],
    stored_doc_ids: set[str],
    full_processing_doc_ids: set[str],
) -> set[str]:
    """Stored docs needing a context-only re-embed this run.

    A sidecar is repaired once, so a doc deferred by the budget is only found
    again through the pending ledger. Fully reprocessed docs get fresh context
    from the normal path and need no refresh."""
    return (repaired | pending) & stored_doc_ids - full_processing_doc_ids


def _refresh_repaired_sidecar_docs(
    scanned: list[dict],
    source_records_by_ns_doc_id: dict[str, object],
    repaired_doc_ids: set[str],
    store: Any,
    embed_provider: EmbedProvider,
    *,
    max_time_window_minutes: float = 15,
    budget_seconds: float = _CONTEXT_REFRESH_BUDGET_SECONDS,
    batch_size: int = _CONTEXT_REFRESH_BATCH_SIZE,
    logger: logging.Logger | None = None,
) -> tuple[int, int]:
    """Re-embed repaired context without re-extracting attachment media.

    Stops once `budget_seconds` have elapsed; the unrefreshed doc ids go to
    `_RUNTIME["context_refresh_deferred"]` for the next run."""
    logger = logger or logging.getLogger(__name__)
    records_by_doc_id = {
        str(record.get("doc_id", "")): record for record in scanned
    }
    changed = 0
    failed = 0
    ordered_doc_ids = sorted(repaired_doc_ids)
    started = time.monotonic()
    for position in range(0, len(ordered_doc_ids), batch_size):
        # Heartbeat: this phase runs before the process phase's per-doc stamps
        # and once ran ~87 min unstamped (#4056). Each batch is progress; a
        # hung embed stops the stamps and /health flips to 503.
        _write_heartbeat(_RUNTIME.get("index_root"))
        elapsed = time.monotonic() - started
        if elapsed >= budget_seconds:
            deferred = ordered_doc_ids[position:]
            _RUNTIME.setdefault("context_refresh_deferred", set()).update(deferred)
            logger.info(
                "Attachment context-only refresh budget %.0fs reached after "
                "%d/%d docs; deferring %d to the next run",
                budget_seconds, position, len(ordered_doc_ids), len(deferred),
            )
            break
        if position:
            logger.info(
                "Attachment context-only refresh progress %d/%d changed=%d "
                "failed=%d elapsed=%.0fs",
                position, len(ordered_doc_ids), changed, failed, elapsed,
            )
        contexts: dict[str, str] = {}
        for doc_id in ordered_doc_ids[position:position + batch_size]:
            doc = records_by_doc_id.get(doc_id)
            source_record = source_records_by_ns_doc_id.get(doc_id)
            if doc is None or source_record is None:
                continue
            metadata = getattr(source_record, "metadata", {})
            metadata = metadata if isinstance(metadata, dict) else {}
            item = communication_item_from_record(doc, metadata)
            if item is None or not item.sidecar_path:
                continue
            try:
                context_text = context_text_from_sidecar(
                    Path(item.sidecar_path),
                    doc_id=doc_id,
                    max_time_window_minutes=max_time_window_minutes,
                )
            except Exception as exc:
                failed += 1
                _warn_context_refresh_failed(logger, doc_id, exc)
                continue
            if context_text:
                contexts[doc_id] = context_text
        batch_changed, batch_failed = _refresh_context_batch(
            store, embed_provider, contexts, logger
        )
        changed += batch_changed
        failed += batch_failed
    return changed, failed


def _refresh_context_batch(
    store: Any,
    embed_provider: EmbedProvider,
    contexts: dict[str, str],
    logger: logging.Logger,
) -> tuple[int, int]:
    """Refresh one batch. Returns (changed, failed).

    A transient failure (provider down, rate-limited) would fail every doc
    alike, so the batch goes to the next run's ledger. Any other failure
    retries each doc alone so one bad doc cannot fail its neighbours; the
    retry stops at the first transient failure and defers the rest, keeping
    an outage to one retry ladder instead of one per doc."""
    if not contexts:
        return 0, 0
    failed = 0
    try:
        changed = len(refresh_documents_context(store, embed_provider, contexts))
    except Exception as exc:
        if is_transient(exc):
            _defer_context_refresh(logger, contexts, exc)
            return 0, 0
        if len(contexts) == 1:
            _warn_context_refresh_failed(logger, next(iter(contexts)), exc)
            return 0, 1
        logger.warning(
            "Attachment context refresh batch of %d failed, retrying per doc: %s",
            len(contexts),
            exc,
        )
        changed = 0
        doc_ids = list(contexts)
        for position, doc_id in enumerate(doc_ids):
            try:
                changed += len(
                    refresh_documents_context(
                        store, embed_provider, {doc_id: contexts[doc_id]}
                    )
                )
            except Exception as doc_exc:
                if is_transient(doc_exc):
                    _defer_context_refresh(
                        logger,
                        {rest: contexts[rest] for rest in doc_ids[position:]},
                        doc_exc,
                    )
                    break
                failed += 1
                _warn_context_refresh_failed(logger, doc_id, doc_exc)
    for _ in range(changed):
        _record_index_write(1)
    return changed, failed


def _defer_context_refresh(
    logger: logging.Logger, contexts: dict[str, str], exc: Exception
) -> None:
    _RUNTIME.setdefault("context_refresh_deferred", set()).update(contexts)
    logger.warning(
        "Attachment context refresh deferred %d docs to the next run after a "
        "transient failure: %s",
        len(contexts),
        exc,
    )


def _warn_context_refresh_failed(
    logger: logging.Logger, doc_id: str, exc: Exception
) -> None:
    logger.warning(
        "Attachment context refresh failed for '%s': %s",
        doc_id,
        exc,
    )
    _RUNTIME.setdefault("_warnings", []).append(
        f"attachment_context_refresh_failed:{doc_id}:{exc}"
    )


# The retry budgets and the terminal test live in core.degraded_policy: the
# health probe classifies the same ledger and must not re-derive them (#2101).
_DEGRADED_MAX_ATTEMPTS = degraded_policy.MAX_ATTEMPTS
_DEGRADED_MAX_BLOCKED_ATTEMPTS = degraded_policy.MAX_BLOCKED_ATTEMPTS
_BLOCKED_UPSTREAM_REASON_SUFFIX = degraded_policy.BLOCKED_UPSTREAM_REASON_SUFFIX

# The v1 ledger cap was 5. The v1->v2 migration keys "was this capped under v1"
# off this historical value, NOT the live cap above — otherwise raising the live
# cap silently stops reopening the outage-burned v1 docs the migration exists to
# rescue (#0251).
_DEGRADED_V1_CAP = 5

# Exponential backoff between re-queue attempts. Without this, every sweep
# re-attempts every degraded doc immediately — during a gateway outage that
# hammers the down provider on each run (transient failures retry forever by
# design, #0251). The window doubles per total try (doc-specific + transient),
# so a persistent outage backs off toward the cap instead of retrying hot.
_DEGRADED_RETRY_BASE_SECONDS = 300  # 5 min after the first failure
_DEGRADED_RETRY_CAP_SECONDS = 6 * 60 * 60  # never wait more than 6h


def _degraded_backoff_seconds(entry: dict) -> float:
    """Seconds to wait before re-queueing a degraded doc, by total tries.

    Total tries = doc-specific attempts + transient attempts, so a long
    provider outage (all transient) still widens the window even though it
    never charges the abandonment cap.
    """
    tries = (
        int(entry.get("attempts", 0))
        + int(entry.get("transient_attempts", 0))
        + int(entry.get("blocked_attempts", 0))
    )
    return min(_DEGRADED_RETRY_BASE_SECONDS * (2 ** tries), _DEGRADED_RETRY_CAP_SECONDS)


def _heartbeat_path(index_root: Path) -> Path:
    return Path(index_root) / "indexer.heartbeat"


def _initialize_run_progress() -> None:
    """Initialize process-local counters identified by the supervisor run id."""
    _RUNTIME["run_progress_lock"] = threading.Lock()
    _RUNTIME["run_progress"] = {
        "run_id": os.environ.get("INDEX_RUN_ID", "unmanaged"),
        "phase": "initialize",
        "queued": None,
        "processed": 0,
        "skipped": 0,
        # Written work, counted at the store write seam — never derived from the
        # queue, which counts documents *examined* (#1173).
        "indexed_docs": 0,
        "indexed_chunks": 0,
        "skip_reasons": {},
    }


def _update_run_progress(**updates: Any) -> None:
    """Set progress fields under one lock."""
    lock = _RUNTIME.get("run_progress_lock")
    progress = _RUNTIME.get("run_progress")
    if lock is None or not isinstance(progress, dict):
        return
    allowed = {"phase", "queued", "processed", "skipped"}
    with lock:
        for field, value in updates.items():
            if field in allowed:
                progress[field] = value


def _advance_run_progress(*, skip_reasons: Sequence[str] = ()) -> None:
    """Record one fully attempted queue item and why it was skipped, if it was.

    Reasons aggregate on their prefix ("duplicate_of:<id>" -> "duplicate_of"),
    matching the skip ledger summary, so the run report can say what the skips
    were without a line per document.
    """
    lock = _RUNTIME.get("run_progress_lock")
    progress = _RUNTIME.get("run_progress")
    if lock is None or not isinstance(progress, dict):
        return
    with lock:
        progress["processed"] = int(progress.get("processed") or 0) + 1
        if skip_reasons:
            progress["skipped"] = int(progress.get("skipped") or 0) + 1
            counts = progress.setdefault("skip_reasons", {})
            for reason in skip_reasons:
                key = str(reason).split(":", 1)[0]
                counts[key] = int(counts.get(key, 0)) + 1


def _record_index_write(chunk_count: int) -> None:
    """Record one document actually written to the index.

    Called at the store write seam — the same place the "Inserted/Upserted N
    chunks" line is emitted — so the run's throughput number counts writes.
    Deriving it from the queue instead reported work for runs that skipped
    every document they examined (#1173).
    """
    lock = _RUNTIME.get("run_progress_lock")
    progress = _RUNTIME.get("run_progress")
    if lock is None or not isinstance(progress, dict):
        return
    with lock:
        progress["indexed_docs"] = int(progress.get("indexed_docs") or 0) + 1
        progress["indexed_chunks"] = (
            int(progress.get("indexed_chunks") or 0) + int(chunk_count)
        )


def _record_freshness_watermark(doc_meta: Mapping[str, Any], mtime: float | None) -> None:
    """Stamp the durable freshness watermark for one written document.

    Sits next to _record_index_write because it answers the question the write
    counters cannot: a run that wrote 2,129 chunks of 2023 mail is indistinguishable
    from a current tail by count alone (#1625). Best-effort — freshness telemetry
    must never fail a document that was indexed successfully.
    """
    index_root = _RUNTIME.get("index_root")
    if index_root is None:
        return
    try:
        record_indexed_content(
            index_root,
            doc_id=str(doc_meta.get("doc_id", "")),
            content_at=content_timestamp(doc_meta, mtime=mtime),
        )
    except Exception:
        pass


def _run_progress_snapshot() -> dict[str, Any]:
    lock = _RUNTIME.get("run_progress_lock")
    progress = _RUNTIME.get("run_progress")
    if lock is None or not isinstance(progress, dict):
        return {}
    with lock:
        # Deep-copy the nested reason counts: the snapshot is serialized (and
        # read) outside the lock, while worker threads keep advancing it.
        return {**progress, "skip_reasons": dict(progress.get("skip_reasons") or {})}


def _write_heartbeat(index_root) -> None:
    """Stamp the indexer progress heartbeat. The /health endpoint reports the
    indexer as frozen (HTTP 503) when this file's age exceeds
    INDEXER_HEARTBEAT_MAX_AGE while an indexer pid is still alive — catching a
    silent stall that the log scanner can't see (a freeze logs nothing)."""
    if index_root is None:
        return
    try:
        payload = _run_progress_snapshot()
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        path = _heartbeat_path(index_root)
        temp_path = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        temp_path.write_text(json.dumps(payload, sort_keys=True))
        os.replace(temp_path, path)
    except Exception:
        pass


def _log_run_completion(
    logger: logging.Logger,
    *,
    run_id: str,
    queued: int,
    processed: int,
    skipped: int,
    indexed_docs: int,
    indexed_chunks: int,
    elapsed_seconds: float,
    actionable_skips: dict[str, list[str]] | None = None,
    failed_sources: Sequence[str] = (),
) -> None:
    # `completion` is queue drain: a skipped document counts as processed, so
    # 100% is reachable with zero work done. The indexed counts ride on the same
    # line so the percentage can never be read alone as "work happened" (#1173).
    completion = 100.0 if queued == 0 else processed * 100.0 / queued
    message = (
        "Index run completion: run_id=%s queued=%d processed=%d skipped=%d "
        "indexed_docs=%d indexed_chunks=%d elapsed=%.1fs completion=%.1f%%"
    )
    args: list[Any] = [
        run_id,
        queued,
        processed,
        skipped,
        indexed_docs,
        indexed_chunks,
        elapsed_seconds,
        completion,
    ]
    if failed_sources:
        # A cycle that covered only some of its sources is not a full cycle,
        # and `completion=` measures queue drain, not coverage — so the run
        # says which sources it never scanned, on the same line (#2020).
        message += " partial=true failed_sources=%s"
        args.append(",".join(failed_sources))
    logger.info(message, *args)
    # Only passed when the standing-condition announcement is due — an
    # unchanged permanent-skip set must not re-warn every run (#2101).
    if actionable_skips:
        logger.warning(
            "Index run has permanent actionable skips: %s", actionable_skips
        )
    enrichment_counters = _RUNTIME.get("_enrichment_counters") or {}
    if enrichment_counters:
        logger.info(
            "Enrichment facet counters: llm_call=%d cache_hit=%d "
            "doc_type_unknown_labels=%d doc_type_disagreement=%d "
            "folder_rejected=%d folder_snapped=%d",
            int(enrichment_counters.get("llm_call", 0)),
            int(enrichment_counters.get("cache_hit", 0)),
            int(enrichment_counters.get("unknown_label", 0)),
            int(enrichment_counters.get("disagreement", 0)),
            int(enrichment_counters.get("folder_rejected", 0)),
            int(enrichment_counters.get("folder_snapped", 0)),
        )


# How often the source scan re-stamps the heartbeat, in records. The scan is a
# long, per-doc-heartbeat-free phase (it runs before any doc is processed), so a
# large corpus can otherwise let the heartbeat age past INDEXER_HEARTBEAT_MAX_AGE
# and false-503 /health while the indexer is progressing normally (#0127).
_SCAN_HEARTBEAT_EVERY = 500


def _degraded_ledger_path(index_root: Path) -> Path:
    return Path(index_root) / "degraded_docs.json"


# v2: `attempts` only counts doc-specific failures; all-transient runs
# (provider down) accumulate in the observability-only `transient_attempts`.
_DEGRADED_LEDGER_VERSION = 2

# Failure-reason prefixes produced by the OCR/vision describe pipeline
# (ocr_describe_failed, ocr_page_failed:N, ocr_describe_empty_backfill,
# vision_describe_backfill).
_OCR_VISION_REASON_PREFIXES = ("ocr_", "vision_")


def _ledger_version(ledger: dict) -> int:
    try:
        return int(ledger.get("version", 1))
    except (TypeError, ValueError):
        return 1


def _migrate_degraded_ledger(ledger: dict) -> tuple[dict, int]:
    """v1 -> v2: reopen capped entries whose failures are all OCR/vision-shaped.

    Under v1 every degraded run charged `attempts`, so a vision-provider outage
    (connection refused — not a doc problem) burned docs to the cap in ~75min
    and abandoned them forever (#0251: 66 of 68 ocr_describe_failed docs).
    Those v1 attempts are ambiguous, so reset them: the doc re-queues, degrades
    transiently while the provider is still down (attempts stay 0), and heals
    on the first run after recovery; a doc that genuinely breaks OCR re-caps
    under v2's stricter counting. v2 caps are all doc-specific and are NOT
    reopened. Absorbs scripts/reopen_capped_ocr_docs.py into the flow."""
    reopened = 0
    if _ledger_version(ledger) >= _DEGRADED_LEDGER_VERSION:
        return ledger, reopened
    docs = ledger.get("docs", {})
    for entry in docs.values():
        reasons = entry.get("reasons", [])
        if (
            int(entry.get("attempts", 0)) >= _DEGRADED_V1_CAP
            and reasons
            and all(str(r).startswith(_OCR_VISION_REASON_PREFIXES) for r in reasons)
        ):
            entry["attempts"] = 0
            reopened += 1
    return {"version": _DEGRADED_LEDGER_VERSION, "docs": docs}, reopened


def _load_degraded_ledger(index_root: Path) -> dict:
    path = _degraded_ledger_path(index_root)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    if not (isinstance(payload, dict) and isinstance(payload.get("docs"), dict)):
        return {"version": _DEGRADED_LEDGER_VERSION, "docs": {}}
    if _ledger_version(payload) < _DEGRADED_LEDGER_VERSION:
        payload, reopened = _migrate_degraded_ledger(payload)
        _save_degraded_ledger(index_root, payload)  # stamp so this runs once
        if reopened:
            logging.getLogger(__name__).info(
                "Degraded ledger migrated to v%d: reopened %d capped "
                "OCR/vision docs (v1 attempts were outage-ambiguous)",
                _DEGRADED_LEDGER_VERSION, reopened,
            )
    return payload


def _save_degraded_ledger(index_root: Path, ledger: dict) -> None:
    try:
        _degraded_ledger_path(index_root).write_text(
            json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
        )
    except OSError as exc:
        logging.getLogger(__name__).warning("Failed to save degraded ledger: %s", exc)


# A ledger entry that a successful scan cannot resolve is aged, not ignored:
# after this many consecutive resolvable-but-missing runs it moves to the
# terminal ledger (#0618). The old reader intersected ledger ids with the scan
# and dropped the misses on the floor, so an entry whose source row left the
# configured query — e.g. the 16 comm_messages recorded before upstream dedupe
# set canonical_message_id — was never retried, never cleared, and never
# counted. Ageing bounds that: an entry either heals, caps, or escalates.
_DEGRADED_MAX_UNRESOLVED_RUNS = 3


def _degraded_unresolved_path(index_root: Path) -> Path:
    return Path(index_root) / "degraded_unresolved.json"


def _load_degraded_unresolved(index_root: Path) -> dict:
    path = _degraded_unresolved_path(index_root)
    try:
        fallback_time = path.stat().st_mtime
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    if not (isinstance(payload, dict) and isinstance(payload.get("docs"), dict)):
        return {"docs": {}}
    for entry in payload["docs"].values():
        entry.setdefault("escalated_at", fallback_time)
    return payload


def _save_degraded_unresolved(index_root: Path, ledger: dict) -> bool:
    """Persist the terminal ledger. Returns False if it could not be written.

    The caller drops the escalated entries from the ACTIVE ledger, so a
    swallowed write failure here would lose them from both files (this host has
    filled its disk before — #0232/#58). Report the failure instead.
    """
    try:
        _degraded_unresolved_path(index_root).write_text(
            json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
        )
        return True
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "Failed to save unresolved degraded ledger: %s", exc
        )
        return False


def _reconcile_degraded_docs(
    scanned: list[dict],
    to_add_or_update: list[dict],
    ledger: dict,
    scanned_sources: set[str],
    full_scan: bool,
    *,
    failed_sources: Collection[str] = (),
    now: float | None = None,
    is_retired: Callable[[str], bool] | None = None,
) -> tuple[list[dict], dict, dict]:
    """Re-queue docs that previously indexed with transient degradations
    (OCR/vision timeouts, enrichment failures) even though their mtime is
    unchanged — and account for every entry that is not re-queued.

    Each active entry lands in exactly one disjoint bucket, so the ledger's
    size always equals the sum of the reported counts and no entry can go
    missing without a log line:

    - ``already_queued`` — the genuine diff picked up a changed input, or an
                           unchanged input whose retry window elapsed
    - ``capped``         — past _DEGRADED_MAX_ATTEMPTS, or a stored provider
                           error unchanged for _DEGRADED_MAX_BLOCKED_ATTEMPTS:
                           persistent, deliberately not retried
    - ``backoff``        — resolvable and unchanged, but its exponential
                           backoff window has not elapsed yet, so a down
                           provider is not re-hit every sweep. Entries with
                           no ``last_attempt_at`` or change key are due
                           immediately.
    - ``requeued``       — resolved against this scan and forced back in
    - ``source_not_scanned`` — its source did not run this pass (a
                           source-scoped index, or its scan() raised and the
                           source is in ``failed_sources``); untouched, not
                           aged
    - ``retired``        — missing but deliberately deleted by the registry; cleared
    - ``unresolved``     — its source scanned fine but the id is gone, so
                           nothing can ever resolve it: age it, and after
                           _DEGRADED_MAX_UNRESOLVED_RUNS escalate it out to
                           the terminal ledger

    Returns (queue, active ledger after reconciliation, report). The report's
    ``terminal`` entries are the ones the caller must persist to the terminal
    ledger before it writes the returned active ledger.
    """
    docs = dict(ledger.get("docs", {}))
    report = {
        "total": len(docs),
        "already_queued": [],
        "capped": [],
        "backoff": [],
        "requeued": [],
        "source_not_scanned": [],
        "unresolved": [],
        "terminal": {},
        "retired": [],
    }
    if not docs:
        return to_add_or_update, ledger, report

    if now is None:
        now = time.time()
    existing = {str(r.get("doc_id", "")) for r in to_add_or_update}
    queued_by_id = {
        str(record.get("doc_id", "")): record for record in to_add_or_update
    }
    by_id = {str(r.get("doc_id", "")): r for r in scanned}
    queue = list(to_add_or_update)
    deferred: set[str] = set()

    for doc_id in sorted(docs):
        entry = dict(docs[doc_id])
        entry_source = str(doc_id).split("::", 1)[0]
        if (
            doc_id not in existing and doc_id not in by_id
            and entry_source not in failed_sources
            and (full_scan or entry_source in scanned_sources)
            and is_retired is not None and is_retired(doc_id)
        ):
            docs.pop(doc_id)
            report["retired"].append(doc_id)
            continue
        if doc_id in existing:
            stored_change_key = str(entry.get("change_key") or "")
            unchanged = (
                bool(stored_change_key)
                and stored_change_key == _change_key(queued_by_id[doc_id])
            )
            capped = degraded_policy.is_terminal_entry(entry)
            backoff_elapsed = (
                now - float(entry.get("last_attempt_at", 0.0))
            ) >= _degraded_backoff_seconds(entry)
            if unchanged and capped:
                deferred.add(doc_id)
                bucket = "capped"
            elif unchanged and not backoff_elapsed:
                deferred.add(doc_id)
                bucket = "backoff"
            else:
                bucket = "already_queued"
        elif degraded_policy.is_terminal_entry(entry):
            bucket = "capped"
        elif doc_id in by_id:
            # Resolvable — but only re-admit once the backoff window elapsed.
            if (now - float(entry.get("last_attempt_at", 0.0))) >= _degraded_backoff_seconds(entry):
                queue.append(by_id[doc_id])
                bucket = "requeued"
            else:
                bucket = "backoff"
        elif entry_source in failed_sources or (
            entry_source not in scanned_sources and not full_scan
        ):
            # No scan, no evidence — whether because this run was scoped to
            # another source, or because this source's scan() raised. Only a
            # scan that actually ran can conclude a namespace is gone; ageing
            # these would turn a provider outage into permanent dead-lettering
            # (#2020). A namespace missing from a *complete* full scan is a
            # different case and still ages below.
            bucket = "source_not_scanned"
        else:
            bucket = "unresolved"

        if bucket == "unresolved":
            runs = int(entry.get("unresolved_runs", 0)) + 1
            entry["unresolved_runs"] = runs
            report["unresolved"].append(doc_id)
            if runs >= _DEGRADED_MAX_UNRESOLVED_RUNS:
                entry.setdefault("escalated_at", now)
                report["terminal"][doc_id] = entry
                docs.pop(doc_id, None)
            else:
                docs[doc_id] = entry
        else:
            # It resolved (or was never a candidate this run) — a later miss
            # starts its own streak rather than inheriting a stale one.
            if entry.pop("unresolved_runs", None) is not None:
                docs[doc_id] = entry
            report[bucket].append(doc_id)

    if deferred:
        queue = [
            record
            for record in queue
            if str(record.get("doc_id", "")) not in deferred
        ]
    return queue, {**ledger, "docs": docs}, report


# Standing-condition keys (core.standing_conditions). Each names one
# operator-actionable state that no indexer run can clear by itself, so it is
# reported on transition and on a periodic digest instead of every run (#2101).
_STANDING_DEGRADED_CAPPED = "degraded_capped"
_STANDING_ACTIONABLE_SKIPS = "actionable_skips"


def _report_terminal_cap(
    logger: logging.Logger,
    index_root: Path,
    degraded_report: dict,
    ledger: dict,
) -> None:
    """Report the terminal-cap set when it appears, changes, clears or is due
    a digest — never on every run for an unchanged set.

    The prod set had not moved since 2026-08-11 and still produced 117 of a
    24h window's 118 ERROR lines, which is how the one real event in that
    window got lost (#2101). The per-run `Degraded ledger: … N capped …` INFO
    summary and the `degraded_capped:N` index-metadata warning keep carrying
    the standing count in between.
    """
    docs = ledger.get("docs", {}) if isinstance(ledger, dict) else {}
    capped_reasons = {
        doc_id: list(docs.get(doc_id, {}).get("reasons", []))
        for doc_id in degraded_report.get("capped", [])
    }
    announcement = standing_conditions.announce(
        index_root, _STANDING_DEGRADED_CAPPED, capped_reasons
    )
    if announcement.announce:
        logger.error(
            "%d degraded docs parked at terminal cap (%s); source change or "
            "manual action required: %s",
            len(capped_reasons),
            announcement.transition,
            capped_reasons,
        )
    elif announcement.cleared:
        logger.info("Terminal cap cleared: no degraded docs remain parked")


def _merge_degraded_ledger(
    ledger: dict,
    degraded_now: dict[str, list],
    clean_now: set[str],
    *,
    change_keys: dict[str, str] | None = None,
    now: float | None = None,
) -> dict:
    """Fold one run's outcomes into the ledger: clean docs drop out, degraded
    docs accumulate attempts — but only doc-specific failures charge the cap.
    A run degraded solely by transient (provider-down) failures keeps
    `attempts` untouched and counts in the observability-only
    `transient_attempts`, so a provider outage of any length can never
    abandon a doc (#0251); it retries every run and heals on recovery.
    Bare-string reasons (legacy callers) count as doc-specific."""
    if now is None:
        now = time.time()
    change_keys = change_keys or {}
    docs = dict(ledger.get("docs", {}))
    for doc_id in clean_now:
        docs.pop(doc_id, None)
    for doc_id, noted in degraded_now.items():
        degradations = [
            d if isinstance(d, Degradation) else Degradation(str(d)) for d in noted
        ]
        prev = docs.get(doc_id, {})
        entry = {
            "reasons": sorted({d.reason for d in degradations}),
            "attempts": int(prev.get("attempts", 0)),
            # Stamp the try so _include_degraded_docs can space out re-queues.
            "last_attempt_at": float(now),
        }
        change_key = str(change_keys.get(doc_id) or prev.get("change_key") or "")
        if change_key:
            entry["change_key"] = change_key
        transient_attempts = int(prev.get("transient_attempts", 0))
        blocked_on_upstream = bool(degradations) and all(
            d.reason.endswith(_BLOCKED_UPSTREAM_REASON_SUFFIX)
            for d in degradations
        )
        if blocked_on_upstream:
            same_source = bool(change_key) and change_key == str(
                prev.get("change_key") or ""
            )
            entry["blocked_attempts"] = (
                int(prev.get("blocked_attempts", 0)) if same_source else 0
            ) + 1
        elif degradations and all(d.transient for d in degradations):
            transient_attempts += 1
        else:
            entry["attempts"] += 1
        if transient_attempts:
            entry["transient_attempts"] = transient_attempts
        docs[doc_id] = entry
    return {"version": _DEGRADED_LEDGER_VERSION, "docs": docs}


# --- Skip ledger: docs intentionally NOT indexed (duplicate, oversized,
# corrupt). Without this, a skip-decided doc never lands in the table, so the
# diff sees it as "new" every run and re-processes it forever — pure waste.
# The ledger records each skip with the file's change key (content hash, else
# mtime); the diff excludes a skip-ledgered doc only while that key is
# unchanged, so a genuinely modified file is re-evaluated.

_SKIP_RETRY_SECONDS = 24 * 60 * 60


def _change_key(record: dict) -> str:
    return str(record.get("change_hash") or "") or f"mtime:{record.get('mtime', 0.0)}"


def _skip_retry_due_at(doc_id: str, skipped_at: float) -> float:
    """When a skip entry becomes due for its next bounded retry.

    The window is _SKIP_RETRY_SECONDS plus a per-doc offset spread over the
    same span, so entries stamped together do not come due together. Skips are
    merged in batches at the end of a run, so their stamps share a second by
    construction (#0480: 1081 entries on one second, 1056 on another) — a flat
    window turns that into a synchronized retry herd that re-admits the whole
    ledger to a single run. The offset is derived from the doc id so it is
    stable across processes and restarts; hash() is salted per interpreter and
    random jitter would re-roll the herd every run.
    """
    digest = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest()
    offset = int.from_bytes(digest, "big") % _SKIP_RETRY_SECONDS
    return skipped_at + _SKIP_RETRY_SECONDS + offset


def _skip_ledger_path(index_root: Path) -> Path:
    return Path(index_root) / "skip_docs.json"


def _load_skip_ledger(index_root: Path) -> dict:
    try:
        payload = json.loads(_skip_ledger_path(index_root).read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("docs"), dict):
            return payload
    except (OSError, json.JSONDecodeError):
        pass
    return {"docs": {}}


def _save_skip_ledger(index_root: Path, ledger: dict) -> bool:
    """Persist the ledger; False when the write failed (disk full, read-only)."""
    path = _skip_ledger_path(index_root)
    tmp_path = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(ledger, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        return True
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        logging.getLogger(__name__).warning("Failed to save skip ledger: %s", exc)
        return False


def _exclude_skipped_docs(
    to_add_or_update: list[dict],
    ledger: dict,
    now: float | None = None,
) -> tuple[list[dict], int]:
    """Drop docs whose change key still matches a skip-ledger entry — they were
    already decided 'do not index' and the file is unchanged. A doc whose key
    differs (file modified) is kept, so the skip decision is re-evaluated.

    Exclusion is bounded for ordinary skips: an entry past its
    _skip_retry_due_at is due for one re-attempt. Explicit actionable corruption
    stays parked while its source key is unchanged because retry cannot recover
    destroyed bytes. Every changed source is still re-evaluated immediately.
    Legacy entries with no skipped_at stamp are due immediately and get stamped
    by their next merge."""
    docs = ledger.get("docs", {})
    if not docs:
        return to_add_or_update, 0
    if now is None:
        now = time.time()
    kept, skipped = [], 0
    for r in to_add_or_update:
        doc_id = str(r.get("doc_id", ""))
        entry = docs.get(doc_id)
        if (
            entry is not None
            and entry.get("change_key") == _change_key(r)
            and (
                is_permanent_skip_entry(entry)
                or now < _skip_retry_due_at(
                    doc_id, float(entry.get("skipped_at") or 0.0)
                )
            )
        ):
            skipped += 1
        else:
            kept.append(r)
    return kept, skipped


def _apply_skip_ledger(
    index_root: Path,
    to_add_or_update: list[dict],
    now: float | None = None,
) -> tuple[list[dict], dict]:
    """Exclude unchanged skip-ledger docs, and claim the retries handed out.

    The retry lease is renewed when the retry is *handed out*, not when it is
    completed. Restamping only on re-skip (_merge_skip_ledger, at the end of
    the run) makes the protection conditional on the run surviving its queue —
    exactly the condition that fails when the queue is already too long. Runs
    killed mid-queue (#0472) then restamp nothing, so every due entry is handed
    straight back to the next run 15 minutes later and the 24h cadence
    degenerates into 'every run, forever' (#0480).

    So the due entries are restamped and persisted here, before any work: a
    killed run keeps the protection of everything it re-admitted. A doc that is
    re-skipped anyway gets a fresh stamp from the end-of-run merge; one that
    finally indexes cleanly is dropped from the ledger there.
    """
    ledger = _load_skip_ledger(index_root)
    docs = ledger.get("docs", {})
    if now is None:
        now = time.time()
    kept, excluded = _exclude_skipped_docs(to_add_or_update, ledger, now=now)
    # A kept doc that still matches its ledger entry is only kept because the
    # entry came due — that is the retry we are handing out this run. (A doc
    # whose key moved is a changed file, not a retry: leave its stamp alone.)
    due = []
    for r in kept:
        doc_id = str(r.get("doc_id", ""))
        entry = docs.get(doc_id)
        if entry is not None and entry.get("change_key") == _change_key(r):
            due.append(doc_id)
    restamped = 0
    if due:
        for doc_id in due:
            docs[doc_id] = {**docs[doc_id], "skipped_at": now}
        if _save_skip_ledger(index_root, ledger):
            restamped = len(due)
        else:
            # Claim persistence is the admission boundary. If the renewed
            # leases are not durable, fail closed for those due retries so a
            # disk-full/read-only run cannot hand out the same herd again.
            due_ids = set(due)
            kept = [r for r in kept if str(r.get("doc_id", "")) not in due_ids]
            excluded += len(due)
    stats = {
        "entries": len(docs),
        "excluded": excluded,
        "due": len(due),
        "restamped": restamped,
    }
    return kept, stats


def _merge_skip_ledger(
    ledger: dict,
    skip_now: dict[str, dict],
    skip_clean: set[str],
    now: float | None = None,
) -> dict:
    """Add this run's skip decisions; drop docs that indexed cleanly (no longer
    skipped — e.g. a duplicate's canonical was deleted, or a file was fixed).
    Entries are stamped skipped_at so exclusion expires after
    _SKIP_RETRY_SECONDS (bounded retry); a re-skipped doc gets a fresh stamp."""
    if now is None:
        now = time.time()
    docs = dict(ledger.get("docs", {}))
    for doc_id in skip_clean:
        docs.pop(doc_id, None)
    for doc_id, info in skip_now.items():
        docs[doc_id] = {**info, "skipped_at": now}
    return {"docs": docs}


def _skip_ledger_entry(doc: dict, reasons: Sequence[str]) -> dict:
    """Build one processed document's skip-ledger entry and log its outcome.

    Every terminal outcome a document can reach is recorded per document —
    `Inserted N chunks: <id>` for a write, `Skipping <id>: <reason> (<path>)`
    for a skip — so a run's log accounts for every document it processed. A
    skip reason used to exist only inside the per-run aggregate and
    `skip_docs.json`, which made a deliberate skip and a document dropped by a
    bug produce identical log output: `Processing:` and then nothing (#2100).

    The entry and the line are built together on purpose. The ledger and the
    log cannot drift, and a skip reason added anywhere in the document
    pipeline is attributable per document without touching this function.

    Callers persist the returned entry the way their lane does: the full flow
    accumulates entries and merges them once at the end of the run, the
    targeted single-document path merges immediately.
    """
    doc_id = str(doc["doc_id"])
    reason_list = sorted({str(reason) for reason in reasons})
    _get_logger().info(
        "Skipping %s: %s (%s)",
        doc_id,
        ", ".join(reason_list),
        doc.get("rel_path") or doc_id,
    )
    return {"reasons": reason_list, "change_key": _change_key(doc)}

def _record_permanent_skip(doc: dict, reasons: Sequence[str]) -> list[str]:
    """Quarantine one in-flight document; return the reasons the ledger stored.

    The single seam for every permanent-skip lane a queued document can take —
    an explicit skip collected from extraction (duplicate, oversized, no text)
    and a terminal, non-transient processing failure alike. Both record the doc
    with its change key so the diff stops re-fetching it every run, so both are
    skips as far as the run's own accounting is concerned. Returning the stored
    reasons is what lets the caller feed _advance_run_progress the same
    breakdown the ledger got: before this seam existed the terminal lane wrote
    a ledger entry without touching the counters, so a run with k terminal
    failures reported `skipped=N` on `Index stats:` and `N+k docs added to skip
    ledger` on the very next line (#2184).
    """

    # Built through the per-document seam so the terminal-failure lane gets the
    # same `Skipping <id>: <reason> (<path>)` line an explicit skip gets (#2100);
    # before, only the explicit lane was attributable per document.
    entry = _skip_ledger_entry(doc, reasons)
    # Same lock as the other ledgers: the flow processes documents concurrently.
    with _RUNTIME.get("degraded_lock") or nullcontext():
        doc_id = doc["doc_id"]
        _RUNTIME.setdefault("skip_now", {})[doc_id] = entry
        _RUNTIME.setdefault("degraded_clean", set()).add(doc_id)
    return entry["reasons"]


def _persist_scan_skips(index_root: Path, records: list[dict], logger) -> None:
    """Persist terminal scan decisions as one ledger update before extraction."""
    if not records:
        return
    skip_now = {}
    for record in records:
        reason = str(record["skip_reason"])
        doc_id = str(record["doc_id"])
        skip_now[doc_id] = {
            "reasons": [reason],
            "change_key": _change_key(record),
        }
        if reason == "empty_file":
            logger.warning(
                "Skipping empty file: %s", record.get("rel_path", doc_id)
            )
    updated = _merge_skip_ledger(
        _load_skip_ledger(index_root),
        skip_now,
        set(),
    )
    _save_skip_ledger(index_root, updated)


def _reap_vanished_registry_rows(
    doc_id_store: DocIDStore,
    scanned_ids: set[str],
    stored_ids: set[str],
    filesystem_roots: dict[str, Path],
    *,
    source_scope: str | None,
    failed_sources: Collection[str] = (),
    max_delete_ratio: float,
    min_docs_for_ratio: int,
    logger: logging.Logger,
) -> tuple[set[str], dict[str, tuple[int, int]]]:
    """Delete registry rows whose backing source object no longer exists.

    The store diff only reaps docs that made it into the Lance table
    (to_delete = stored - scanned). A doc that was never indexed —
    skip-ledgered, degraded-capped, duplicate, or deleted before its first
    successful run — has no store row, so when its backing object disappears
    its registry row survives forever and deep health counts it as an
    indexable gap (#0382).

    A row is reaped when its namespaced doc_id is neither scanned nor stored,
    UNLESS its source has a filesystem root and the backing file still exists
    (e.g. zero-byte files and communication sidecars the scan intentionally
    skips — presence means "intentionally excluded", which deep health
    classifies; only absence is lifecycle's job). A filesystem source whose
    root is unavailable (unmounted?) is left entirely alone: absence can't be
    proven there — and so is a source in ``failed_sources``, whose scan raised
    and therefore proved nothing about any of its rows (#2020).

    Deletion goes row by row through DocIDStore.delete() with each row's
    exact stored key — legacy bare + namespaced dual rows both die — and
    tombstones the ids in retired_ids, so a revived file carrying a stale
    @id@ gets a fresh identity.

    Mirrors the store diff's per-source mass-delete guard: a source whose
    orphan count exceeds max_delete_ratio of its registry rows (with at least
    min_docs_for_ratio rows) is skipped — a partial scan must not purge
    registry history.

    Returns (reaped namespaced ids, {source: (orphan_count, row_count)} for
    guarded sources).
    """
    rows_by_source: dict[str, list[dict]] = {}
    for row in doc_id_store.list_rows():
        source = row["namespaced_doc_id"].split("::", 1)[0]
        if source_scope is not None and source != source_scope:
            continue
        rows_by_source.setdefault(source, []).append(row)

    reaped: set[str] = set()
    blocked: dict[str, tuple[int, int]] = {}
    for source, rows in sorted(rows_by_source.items()):
        if source in failed_sources:
            logger.warning(
                "Skipping registry reap for source '%s' — its scan failed this run",
                source,
            )
            continue
        root = filesystem_roots.get(source)
        if root is not None and not root.is_dir():
            logger.warning(
                "Skipping registry reap for source '%s' — root %s unavailable",
                source, root,
            )
            continue
        source_stored_ids = {
            doc_id
            for doc_id in stored_ids
            if str(doc_id).split("::", 1)[0] == source
        }
        stored_missing_count = len(source_stored_ids - scanned_ids)
        store_delete_blocked = (
            len(source_stored_ids) >= min_docs_for_ratio
            and stored_missing_count > len(source_stored_ids) * max_delete_ratio
        )
        orphans = []
        for row in rows:
            ns_id = row["namespaced_doc_id"]
            if ns_id in scanned_ids or ns_id in stored_ids:
                continue
            if root is not None and (root / row["rel_path"]).exists():
                continue
            orphans.append(row)
        if not orphans:
            continue
        if store_delete_blocked or (
            len(rows) >= min_docs_for_ratio
            and len(orphans) > len(rows) * max_delete_ratio
        ):
            blocked[source] = (len(orphans), len(rows))
            continue
        for row in orphans:
            try:
                doc_id_store.delete(row["doc_id"])
            except Exception as exc:
                logger.warning(
                    "Registry reap failed for %s: %s", row["doc_id"], exc
                )
                continue
            reaped.add(row["namespaced_doc_id"])
    return reaped, blocked


_SIDECAR_ID_RE = re.compile(r"@[0-9A-Za-z]{5}@")


def _annotate_canonical_sidecar(
    docs_root: Path,
    canonical_rel: str,
    dup_doc: dict,
    logger,
) -> None:
    """Append a duplicate-delivery note to the canonical file's sidecar JSON.

    Sidecars are named like the binary with a .json suffix, possibly carrying
    their own @ID@ tag, so match on the ID-stripped stem.
    """
    import json as _json
    import time as _time

    try:
        canonical_abs = docs_root / canonical_rel
        stem = _SIDECAR_ID_RE.sub("", canonical_abs.stem)
        sidecar = None
        for cand in canonical_abs.parent.glob("*.json"):
            if _SIDECAR_ID_RE.sub("", cand.stem) == stem and cand != canonical_abs:
                sidecar = cand
                break
        if sidecar is None:
            return

        payload = _json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return
        deliveries = payload.setdefault("duplicate_deliveries", [])
        dup_rel = dup_doc.get("rel_path", dup_doc.get("doc_id", ""))
        if any(d.get("rel_path") == dup_rel for d in deliveries):
            return

        entry = {"rel_path": dup_rel, "noted_at": _time.time()}
        # If the duplicate itself has a sidecar, lift its message provenance
        dup_abs = Path(str(dup_doc.get("abs_path", "")))
        if dup_abs.is_file():
            dup_stem = _SIDECAR_ID_RE.sub("", dup_abs.stem)
            for cand in dup_abs.parent.glob("*.json"):
                if _SIDECAR_ID_RE.sub("", cand.stem) == dup_stem and cand != dup_abs:
                    try:
                        dup_payload = _json.loads(cand.read_text(encoding="utf-8"))
                        msg = dup_payload.get("message") or {}
                        entry["message"] = {
                            k: msg.get(k)
                            for k in ("source_message_id", "subject", "from", "sent_at")
                            if msg.get(k) is not None
                        }
                        entry["source"] = dup_payload.get("source")
                    except Exception:
                        pass
                    break
        deliveries.append(entry)
        sidecar.write_text(_json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Noted duplicate delivery on canonical sidecar: %s", sidecar.name)
    except Exception as exc:
        logger.warning("Canonical sidecar annotation failed: %s", exc)


def _index_duplicate_delivery_context(
    doc: dict,
    canonical_doc_id: str,
) -> bool:
    """Index one context-only alias for duplicate media without re-extraction."""
    doc_id = str(doc["doc_id"])
    source_records = _RUNTIME.get("source_records_by_ns_doc_id", {})
    source_record = source_records.get(doc_id)
    source_metadata = (
        getattr(source_record, "metadata", {}) if source_record is not None else {}
    )
    source_metadata = source_metadata if isinstance(source_metadata, dict) else {}
    source_metadata, _sensitive_metadata_kinds = sanitize_metadata(source_metadata)
    provider = _RUNTIME.get("communication_context_provider")
    item = communication_item_from_record(doc, source_metadata)
    if item is None or provider is None:
        return False

    logger = _get_logger()
    with _tracer.start_as_current_span(
        "attachment.context.duplicate_alias",
        attributes={"doc_id": doc_id, "canonical_doc_id": canonical_doc_id},
    ) as span:
        try:
            envelope = provider.get_context_envelope(item)
            context_text = format_context_envelope_for_prompt(envelope)
            context_meta = envelope_metadata(envelope)
        except Exception as exc:
            span.set_attribute("has_context", False)
            logger.warning(
                "Duplicate delivery context failed for '%s': %s",
                doc_id,
                exc,
            )
            _RUNTIME.setdefault("_warnings", []).append(
                f"duplicate_delivery_context_failed:{doc_id}:{exc}"
            )
            return False
        span.set_attribute("before_count", len(envelope.same_channel_before))
        span.set_attribute("after_count", len(envelope.same_channel_after))
        span.set_attribute("has_context", bool(context_text))
        if not context_text:
            return False

    source_type = canonical_source_type(doc.get("source_type") or doc.get("ext", ""))
    canonical_chunks = _RUNTIME["store"].get_doc_chunks(canonical_doc_id)
    if canonical_chunks:
        canonical_type = canonical_source_type(getattr(canonical_chunks[0], "source_type", ""))
        if canonical_type in {"img", "audio", "video"}:
            source_type = canonical_type
    rel_path = str(doc.get("rel_path") or doc_id)
    body = (
        f"{source_type.capitalize()} attachment delivery. "
        f"Canonical media attachment: {canonical_doc_id}\n\n"
        f"[Conversation context]\n{context_text}"
    )
    metadata = {
        "doc_id": doc_id,
        "rel_path": rel_path,
        "source_type": source_type,
        "source_name": str(doc.get("source_name") or "documents"),
        "mtime": float(doc.get("mtime") or 0.0),
        "size": int(doc.get("size") or 0),
        "title": doc_id,
        "folder": derive_folder(rel_path),
        "status": "active",
        "description": f"Context-only alias for {canonical_doc_id}",
        "loc": "context:c:0",
        "snippet": context_text[:200],
    }
    for key in _COMMUNICATION_METADATA_KEYS:
        value = source_metadata.get(key)
        if value:
            metadata[key] = str(value)
    metadata.update(context_meta)

    embed_provider: EmbedProvider = _RUNTIME["embed_provider"]
    store: LanceDBStore = _RUNTIME["store"]
    with _tracer.start_as_current_span("embed", attributes={"chunk_count": 1}):
        with _measure_index_memory("embed", doc_id):
            vector = embed_provider.embed_texts([body])[0]
    node = TextNode(
        text=body,
        id_=f"{doc_id}::context:c:0",
        embedding=vector,
        metadata=metadata,
    )
    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
    store.upsert_nodes([node])
    _record_index_write(1)
    logger.info(
        "Indexed duplicate delivery context alias %s -> %s",
        doc_id,
        canonical_doc_id,
    )
    return True


def _build_duplicate_document_indexed_event(
    doc: dict,
    canonical_doc_id: str,
) -> dict[str, Any] | None:
    """Build a callback only when canonical indexed content is available."""
    store: LanceDBStore = _RUNTIME["store"]
    canonical_chunks = sorted(
        store.get_doc_chunks(canonical_doc_id),
        key=lambda chunk: tuple(
            (1, int(part)) if part.isdigit() else (0, part.lower())
            for part in re.split(r"(\d+)", str(chunk.loc))
        ),
    )
    if not canonical_chunks:
        return None

    first_chunk = canonical_chunks[0]
    doc_id = str(doc["doc_id"])
    rel_path = str(doc.get("rel_path") or doc_id)
    source_type = canonical_source_type(doc.get("source_type") or doc.get("ext", ""))
    canonical_type = canonical_source_type(getattr(first_chunk, "source_type", ""))
    if canonical_type in {"img", "audio", "video"}:
        source_type = canonical_type
    metadata = {
        "doc_id": doc_id,
        "rel_path": rel_path,
        "source_type": source_type,
        "source_name": str(doc.get("source_name") or "documents"),
        "mtime": float(doc.get("mtime") or 0.0),
        "size": int(doc.get("size") or 0),
        "title": first_chunk.title or doc_id,
        "folder": derive_folder(rel_path),
        "status": first_chunk.status or "active",
        "canonical_doc_id": canonical_doc_id,
    }
    canonical_extra = getattr(first_chunk, "extra_metadata", None) or {}
    for field in ("content_status", "content_failure_reasons"):
        if field in canonical_extra:
            metadata[field] = canonical_extra[field]
    for field in (*ENRICHMENT_FIELDS, "enr_importance_source", ENRICHMENT_INPUT_HASH_FIELD):
        value = getattr(first_chunk, field, "")
        if value:
            metadata[field] = value
        elif getattr(first_chunk, "extra_metadata", None):
            extra_value = first_chunk.extra_metadata.get(field)
            if extra_value:
                metadata[field] = extra_value

    chunks = [
        {
            "loc": chunk.loc,
            "snippet": chunk.snippet,
            "text": chunk.text,
        }
        for chunk in canonical_chunks
    ]
    return build_document_indexed_event(
        doc_id=doc_id,
        source_name=str(doc.get("source_name") or "documents"),
        source_type=source_type,
        rel_path=rel_path,
        abs_path=str(doc.get("abs_path") or ""),
        text="\n\n".join(chunk.text for chunk in canonical_chunks),
        metadata=metadata,
        chunks=chunks,
    )


def _with_document_origin(config: dict, event: dict[str, Any]) -> dict[str, Any]:
    """Name the depositor of the event's document, when acceptance recorded one."""
    registry_path = Path(config["index_root"]) / "doc_registry.db"
    if not registry_path.exists():
        return event
    origin = document_origin(registry_path, str(event.get("doc_id") or ""))
    return {**event, "origin": origin} if origin else event


def _dispatch_document_indexed_event(
    config: dict,
    event: dict[str, Any],
    logger,
) -> None:
    """Persist and attempt one callback without failing the index operation."""
    try:
        try:
            event = _with_document_origin(config, event)
        except Exception:
            # The event still goes to every hook that is not bound to an origin.
            warning = "document origin unavailable; origin-bound hooks not notified"
            _RUNTIME.setdefault("_warnings", []).append(warning)
            logger.warning(warning)
        outbox = HookOutbox(config["index_root"])
        deliveries = queue_event(config.get("event_hooks"), event, outbox)
        outcomes = send_enqueued(outbox, deliveries, logger=logger)
        pending = outcomes["retry_pending"]
        redrive = outcomes["redrive_required"]
        if pending or redrive:
            warning = f"hook delivery pending={pending} redrive_required={redrive}"
            _RUNTIME.setdefault("_warnings", []).append(warning)
            logger.warning(warning)
    except Exception:
        warning = "hook delivery unavailable"
        _RUNTIME.setdefault("_warnings", []).append(warning)
        logger.warning(warning)


def _announce_not_indexable(config: dict, result: dict, doc_id_store: DocIDStore) -> None:
    """Tell a document's depositor that it will not be indexed.

    Only a deposited document is announced: its depositor holds the document
    id and is waiting on a callback, where a file found by the scan has no one
    waiting. Never raises; the index request is already settled.
    """
    logger = _get_logger()
    try:
        rel_path = str(result.get("rel_path") or "")
        source_name = str(result.get("source_name") or "")
        doc_id = str(result.get("doc_id") or doc_id_store.lookup_id(rel_path) or "")
        if not doc_id or not source_name:
            return
        if "::" not in doc_id:
            doc_id = f"{source_name}::{doc_id}"
        if document_origin(Path(config["index_root"]) / "doc_registry.db", doc_id) is None:
            return
        event = build_document_not_indexable_event(
            doc_id=doc_id,
            source_name=source_name,
            rel_path=rel_path,
            reason=str(result.get("reason") or ""),
        )
    except Exception:
        logger.warning("not-indexable announcement unavailable")
        return
    _dispatch_document_indexed_event(config, event, logger)


def _retry_only_if_transient(task, task_run, state) -> bool:
    """Prefect retry gate: retry only what core.resilience calls transient.

    A deterministic failure — an embed 400 on an invalid input, a corrupt file —
    cannot succeed on an immediate retry. Retrying one anyway doubles the wasted
    OCR + enrichment + embed work before the doc is skipped regardless (#0569),
    while a provider blip (5xx/timeout) is exactly what the retry is for. An open
    circuit is transient across index runs but cannot recover during Prefect's
    immediate retry, so it must wait for the circuit cooldown instead.
    """
    try:
        state.result(raise_on_failure=True)
    except Exception as exc:  # noqa: BLE001 — classify, don't handle
        return is_transient(exc) and not isinstance(exc, CircuitOpenError)
    return False


# No timeout_seconds here: Prefect cannot interrupt tasks running in worker
# threads (its own warning says so), so a timeout was a false safety net that
# logged one warning per task (~1350/run). Freeze detection is owned by the
# indexer heartbeat (_write_heartbeat) + the /health 503.
@task(retries=1, retry_condition_fn=_retry_only_if_transient)
def process_doc_task(doc: dict) -> None:
    """Serialize equal-content decisions until their canonical is indexed."""
    registry = _RUNTIME.get("doc_id_store")
    config = _RUNTIME.get("config", {})
    abs_path = str(doc.get("abs_path", ""))
    if (
        registry is not None
        and config.get("dedupe", {}).get("enabled")
        and doc.get("source_name", "documents") == "documents"
        and abs_path
        and os.path.isfile(abs_path)
    ):
        try:
            import blake3 as _blake3

            raw_bytes = Path(abs_path).read_bytes()
            digest = _blake3.blake3(raw_bytes).digest()
        except OSError:
            _process_doc_task(doc)
            return
        with registry.content_hash_lock(digest):
            _process_doc_task(doc, raw_bytes=raw_bytes, digest=digest)
        return
    _process_doc_task(doc)


_TRANSIENT_PROVIDER_ISSUE_KINDS = frozenset({
    "offline", "timeout", "unavailable", "network", "rate_limited", "overloaded",
})
_PROVIDER_CONTENT_FIELDS = frozenset({
    "content", "document", "documents", "items", "records", "result", "text",
})


def _has_substantive_provider_content(payload: dict) -> bool:
    for field in _PROVIDER_CONTENT_FIELDS:
        value = payload.get(field)
        if value is None:
            continue
        if isinstance(value, str):
            if value.strip():
                return True
        elif isinstance(value, (list, dict)):
            if value:
                return True
        else:
            return True
    return False


def _provider_error_artifact(raw_bytes: bytes, ext: str) -> tuple[str, bool] | None:
    """Classify structured provider failure JSON that is not document content."""
    if ext.lower() != "json":
        return None
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if not (
        isinstance(payload.get("server"), str)
        and isinstance(payload.get("tool"), str)
        and payload.get("error")
    ):
        return None
    if _has_substantive_provider_content(payload):
        return None

    issue = payload.get("issue")
    issue_details = issue if isinstance(issue, dict) else {}

    tool = payload["tool"].lower()
    reason = (
        "vision_sidecar_failed"
        if "vision" in tool or tool.startswith("vl_")
        else "ocr_sidecar_failed"
        if "ocr" in tool
        else "provider_sidecar_failed"
    )
    kind = str(issue_details.get("kind") or "").strip().lower()
    error_text = (
        f"{payload.get('error', '')} {issue_details.get('rawMessage', '')}".lower()
    )
    transient = kind in _TRANSIENT_PROVIDER_ISSUE_KINDS or any(
        marker in error_text
        for marker in ("timed out", "timeout", "offline", "connection refused", "unavailable")
    )
    return reason, transient


def _terminal_skip_reasons(ns_doc_id: str) -> list[str]:
    """Recorded verdicts that this document's bytes produce no index row.

    Absence from LanceDB only means a document was *lost* if it was supposed to
    be there. A doc that extracts no text (or is oversized, encrypted, or
    corrupt) is skipped by design and is legitimately absent forever, so the
    skip ledger — not the table — is what distinguishes "lost" from "never
    indexed on purpose" (#1252). Without that distinction a cohort whose
    members are all intentional skips reopens on every retry cycle: each pass
    finds the current canonical absent, dissolves the cohort, elects the other
    member, and is skipped again in turn.

    Only reasons that are a verdict about the bytes count — a ``duplicate_of:``
    entry is the dedupe gate's own decision, so reading it back as evidence
    about the content would be circular (see ``content_terminal_skip_reasons``).

    This run's decisions count too: a document skipped a few documents ago is
    only in ``skip_now`` until the end-of-run merge persists it, and a cohort
    reset drops its members' ledger entries, so a ledger-only test would still
    ping-pong on the very first pass. Change keys are deliberately not compared
    — a canonical whose bytes moved is re-evaluated by the diff on its own, and
    is handled by the stranded-cohort path, not by reopening here.

    A document that becomes indexable later (its file changed, OCR came back)
    is picked up by the skip ledger's own bounded retry, which re-attempts it
    and drops its entry once it lands content.
    """
    with _RUNTIME.get("degraded_lock") or nullcontext():
        pending = (_RUNTIME.get("skip_now") or {}).get(ns_doc_id)
    if pending is not None:
        reasons = content_terminal_skip_reasons(pending)
        if reasons:
            return reasons
    # index_root is read from config because it is the one source both the full
    # flow and the targeted single-doc path populate.
    index_root = (_RUNTIME.get("config") or {}).get("index_root")
    if not index_root:
        return []
    ledger = _load_skip_ledger(Path(index_root)).get("docs", {})
    return content_terminal_skip_reasons(ledger.get(ns_doc_id) or {})


def _reset_invalid_dedupe_cohort(
    registry: DocIDStore,
    store: LanceDBStore,
    bare_id: str,
    source_name: str,
    logger,
    *,
    skip_repeat_at_same_state: bool = False,
) -> list[str] | None:
    """Dissolve this document's exact-content cohort; return its members.

    ``skip_repeat_at_same_state`` returns ``None`` without touching anything
    when this cohort was already reset at these members and these bytes — the
    reset would change nothing, so repeating it once per retry cycle is a loop,
    not a repair (#1258).
    """
    with registry.reset_exact_hash_cohort_transaction(
        bare_id, skip_repeat_at_same_state=skip_repeat_at_same_state
    ) as affected:
        if affected:
            namespaced_ids = [f"{source_name}::{doc_id}" for doc_id in affected]
            store.delete_by_doc_ids(namespaced_ids)
    if affected:
        ledger_lock = _RUNTIME.get("degraded_lock")
        if ledger_lock is not None:
            with ledger_lock:
                _RUNTIME.setdefault("skip_clean", set()).update(namespaced_ids)
        logger.warning(
            "Reopened invalid exact-content cohort for %s (%d members)",
            bare_id,
            len(affected),
        )
    return affected


def _note_provider_unavailable(doc_id: str) -> None:
    """Record that this doc kept its previous entry because a provider was down,
    so the run can report the outage instead of hiding it in per-doc WARNINGs."""
    # Same lock as the ledgers: the flow processes documents concurrently.
    # Absent outside a flow run (targeted single-doc indexing is single-threaded).
    with _RUNTIME.get("degraded_lock") or nullcontext():
        _RUNTIME.setdefault("provider_unavailable", set()).add(doc_id)


def _keep_indexed_version_on_outage(doc_id: str, store: LanceDBStore, logger) -> bool:
    """True when the pending write must be dropped in favor of the indexed row.

    The rule is about transience, not about which provider failed: never replace
    content with the ABSENCE of content because the provider was down. The doc
    stays in the degraded ledger (transient-only degradations do not charge its
    attempts cap), so the next run rewrites it from a healthy provider.
    """
    transient = [d for d in collect_degradations() if d.transient]
    if not transient or not store.contains_doc_id(doc_id):
        return False
    _note_provider_unavailable(doc_id)
    logger.warning(
        "Provider unavailable (%s) — keeping the indexed version of %s "
        "instead of overwriting it with a degraded one",
        ", ".join(sorted({d.reason for d in transient})),
        doc_id,
    )
    return True


def _run_identity_op_with_stranded_cohort_recovery(
    operation,
    registry: DocIDStore,
    store: LanceDBStore,
    bare_id: str,
    source_name: str,
    logger,
):
    """Run a registry identity operation, recovering a stranded cohort once.

    A ``StrandedCohortError`` means this document's bytes changed while old
    duplicates still point at it as canonical (an in-place edit). Failing open
    here would index the new content under an identity the registry still
    records with the old hash. Instead, dissolve the stale cohort — members
    are reopened for re-election on their next pass — and retry the operation
    against the now-unreferenced identity.
    """
    try:
        return operation()
    except StrandedCohortError:
        logger.warning(
            "Content changed under canonical %s while its cohort still points "
            "to it — dissolving stale cohort and re-claiming",
            bare_id,
        )
        _reset_invalid_dedupe_cohort(registry, store, bare_id, source_name, logger)
        return operation()

def _note_indexed_incomplete(doc_id: str) -> None:
    """Record that a document was indexed without any of its primary content.

    Until this existed the only per-run trace of a never-read attachment was the
    aggregate degradation WARNING; anything reading outcome state saw a success.
    """
    lock = _RUNTIME.get("degraded_lock")
    if lock is not None:
        with lock:
            _RUNTIME.setdefault("indexed_incomplete", set()).add(doc_id)
    else:
        _RUNTIME.setdefault("indexed_incomplete", set()).add(doc_id)


def _process_doc_task(
    doc: dict,
    *,
    raw_bytes: bytes | None = None,
    digest: bytes | None = None,
) -> None:
    """Extract text, chunk with LlamaIndex, embed, upsert into store.

    Reads store / embed_provider / splitter / ocr_provider / config from _RUNTIME.
    Handles Markdown, PDF, images, documents (docx/pptx/html/etc.), spreadsheets, and plain text.
    """
    with _tracer.start_as_current_span(
        "process_doc",
        attributes={
            "doc_id": doc["doc_id"],
            "rel_path": doc.get("rel_path", doc["doc_id"]),
            "source": doc.get("source_name", "documents"),
        },
    ):
        doc_id = doc["doc_id"]
        if doc_id in _RUNTIME.get("sweep_served_doc_ids", set()):
            _get_logger().info(
                "Skipping %s — already indexed by mid-sweep queue service",
                doc_id,
            )
            return

        store: LanceDBStore = _RUNTIME["store"]
        embed_provider: EmbedProvider = _RUNTIME["embed_provider"]
        splitter: SentenceSplitter = _RUNTIME["splitter"]
        semantic_splitter = _RUNTIME.get("semantic_splitter")
        semantic_threshold: int = _RUNTIME.get("semantic_threshold", 0)
        ocr_provider = _RUNTIME.get("ocr_provider")  # may be None
        media_provider = _RUNTIME.get("media_provider")  # may be None
        config: dict = _RUNTIME.get("config", {})

        # _get_logger() returns the Prefect run logger inside a flow/task run
        # (identical to get_run_logger there) and falls back to the stdlib logger
        # when called standalone — e.g. targeted single-document indexing, which
        # has no active Prefect run context.
        logger = _get_logger()
        rel_path = doc.get("rel_path", doc_id)
        mtime = doc["mtime"]
        size = doc["size"]
        ext = doc.get("ext", "")
        source_name = doc.get("source_name", "documents")
        logger.info(f"Processing: {rel_path} (id={doc_id})")

        registry = _RUNTIME.get("doc_id_store")
        abs_path_str = str(doc.get("abs_path", ""))
        if source_name == "documents" and abs_path_str and ext.lower() == "json":
            try:
                if raw_bytes is None:
                    raw_bytes = Path(abs_path_str).read_bytes()
                provider_error = _provider_error_artifact(raw_bytes, ext)
            except OSError:
                provider_error = None
            if provider_error is not None:
                bare_id = doc_id.split("::", 1)[1] if "::" in doc_id else doc_id
                if registry is not None:
                    try:
                        _reset_invalid_dedupe_cohort(
                            registry, store, bare_id, source_name, logger
                        )
                    except Exception as exc:
                        logger.warning(
                            "Provider error artifact cohort cleanup failed for %s: %s",
                            doc_id,
                            exc,
                        )
                reason, _provider_was_transient = provider_error
                note_degradation(
                    f"{reason}{_BLOCKED_UPSTREAM_REASON_SUFFIX}",
                    transient=False,
                )
                logger.warning(
                    "Provider error artifact is blocked on upstream replacement, "
                    "not content: %s",
                    doc_id,
                )
                return

        # --- Exact-content dedupe gate (filesystem docs only) ---
        # Same bytes arriving via different paths (e.g. one document attached to
        # several emails) index once: first-seen path wins the canonical election,
        # later copies skip the whole extract/enrich/embed pipeline, and the
        # canonical doc carries the duplicates' provenance (index metadata +
        # sidecar duplicate_deliveries note). Files stay on disk untouched —
        # deposit dirs are externally owned and re-deposit anything missing.
        dedupe_cfg = config.get("dedupe", {})
        if (
            dedupe_cfg.get("enabled")
            and registry is not None
            and source_name == "documents"
            and abs_path_str
            and os.path.isfile(abs_path_str)
        ):
            winner = None
            elect_canonical = True
            try:
                import blake3 as _blake3

                if raw_bytes is None:
                    raw_bytes = Path(abs_path_str).read_bytes()
                if digest is None:
                    digest = _blake3.blake3(raw_bytes).digest()
                bare_id = doc_id.split("::", 1)[1] if "::" in doc_id else doc_id
                winner = registry.find_canonical_by_exact_hash(
                    len(raw_bytes), digest, "blake3"
                )
                if winner is not None and winner.get("doc_id") != bare_id:
                    canonical_ns = f"{source_name}::{winner['doc_id']}"
                    canonical_has_content = store.contains_doc_id(canonical_ns)
                    canonical_skip_reasons = (
                        [] if canonical_has_content
                        else _terminal_skip_reasons(canonical_ns)
                    )
                    if canonical_has_content:
                        # The cohort holds content again, so any earlier reset
                        # of it no longer describes the present state: forget
                        # it, or a later genuine loss could not reopen (#1258).
                        registry.clear_cohort_reset(len(raw_bytes), digest, "blake3")
                        _run_identity_op_with_stranded_cohort_recovery(
                            lambda: registry.update_dedupe_identity(
                                bare_id,
                                size_bytes=len(raw_bytes),
                                content_hash=digest,
                                hash_algo="blake3",
                                dedupe_status="duplicate",
                                canonical_doc_id=winner["doc_id"],
                                duplicate_reason="exact content match at index time",
                            ),
                            registry, store, bare_id, source_name, logger,
                        )
                    elif canonical_skip_reasons:
                        # The canonical carries a verdict about these exact
                        # bytes: it will never hold an index row. Deduping
                        # against it puts the content in no row at all and
                        # leaves the callback with no payload to send (#2097).
                        # Record the cohort as intentionally empty instead —
                        # no canonical pointer for anyone to resolve — and let
                        # this copy be processed on its own merits.
                        _run_identity_op_with_stranded_cohort_recovery(
                            lambda: registry.mark_exact_hash_cohort_unindexable(
                                bare_id,
                                len(raw_bytes),
                                digest,
                                hash_algo="blake3",
                                reason=(
                                    "terminal skip: "
                                    + ", ".join(canonical_skip_reasons)
                                ),
                            ),
                            registry, store, bare_id, source_name, logger,
                        )
                        logger.info(
                            "Exact-content cohort of %s is intentionally empty "
                            "(%s); indexing %s on its own merits",
                            canonical_ns,
                            ", ".join(canonical_skip_reasons),
                            doc_id,
                        )
                        winner = None
                        elect_canonical = False
                    else:
                        logger.warning(
                            "Dedupe canonical %s is absent from LanceDB; reopening cohort",
                            canonical_ns,
                        )
                        if _reset_invalid_dedupe_cohort(
                            registry, store, bare_id, source_name, logger,
                            skip_repeat_at_same_state=True,
                        ) is None:
                            # This cohort was already reopened at these members
                            # and these bytes and the canonical is still empty.
                            # Re-electing would hand the content back to the
                            # same absent canonical, so leave the registry alone
                            # and index this copy instead of skipping it (#0426).
                            logger.warning(
                                "Cohort of %s was already reopened at this state — "
                                "indexing %s directly instead of repeating the reset",
                                canonical_ns,
                                doc_id,
                            )
                            elect_canonical = False
                        winner = None
                if winner is None and elect_canonical:
                    # A document that will not produce an index row must not be
                    # eligible to be a canonical: the election is the moment a
                    # phantom becomes permanent, and the verdict is already
                    # known here (#2097).
                    own_skip_reasons = (
                        [] if store.contains_doc_id(doc_id)
                        else _terminal_skip_reasons(doc_id)
                    )
                    if own_skip_reasons:
                        _run_identity_op_with_stranded_cohort_recovery(
                            lambda: registry.mark_exact_hash_cohort_unindexable(
                                bare_id,
                                len(raw_bytes),
                                digest,
                                hash_algo="blake3",
                                reason=(
                                    "terminal skip: "
                                    + ", ".join(own_skip_reasons)
                                ),
                            ),
                            registry, store, bare_id, source_name, logger,
                        )
                    else:
                        winner = _run_identity_op_with_stranded_cohort_recovery(
                            lambda: registry.claim_canonical_by_exact_hash(
                                bare_id,
                                len(raw_bytes),
                                digest,
                                hash_algo="blake3",
                                duplicate_reason="exact content match at index time",
                            ),
                            registry, store, bare_id, source_name, logger,
                        )
            except Exception as exc:
                logger.warning("Dedupe gate failed for %s (indexing normally): %s", doc_id, exc)
            if winner is not None and winner.get("doc_id") != bare_id:
                canonical_ns = f"{source_name}::{winner['doc_id']}"
                if dedupe_cfg.get("skip_duplicate_indexing", True):
                    try:
                        store.delete_by_doc_ids([doc_id])
                    except Exception as exc:
                        logger.warning("Failed to drop stale duplicate chunks for %s: %s", doc_id, exc)
                    _index_duplicate_delivery_context(doc, canonical_ns)
                    duplicate_event = None
                    try:
                        duplicate_event = _build_duplicate_document_indexed_event(
                            doc, canonical_ns
                        )
                    except Exception:
                        warning = "duplicate callback payload unavailable"
                        _RUNTIME.setdefault("_warnings", []).append(warning)
                        logger.warning(warning)
                    if duplicate_event is None:
                        # CDS treats a delivered callback as completed enrichment.
                        # Retry indexing durably instead of publishing empty success.
                        try:
                            IndexRequestQueue(config["index_root"]).enqueue(
                                config.get("lancedb", {}).get("table", "chunks"),
                                source_name, doc_id, force=True,
                            )
                        except Exception as exc:
                            raise TransientError("duplicate callback retry persistence failed") from exc
                    else:
                        _dispatch_document_indexed_event(
                            config, duplicate_event, logger
                        )
                    # A canonical that was intentionally skipped holds no chunks
                    # to carry the provenance; asking for the rewrite would only
                    # raise (and warn) on every pass.
                    if dedupe_cfg.get(
                        "update_canonical_metadata", True
                    ) and store.contains_doc_id(canonical_ns):
                        try:
                            refs = registry.duplicate_refs_for_canonical(winner["doc_id"])
                            store.update_canonical_duplicate_metadata(canonical_ns, refs)
                        except Exception as exc:
                            logger.warning("Canonical dup-metadata update failed for %s: %s", canonical_ns, exc)
                    canonical_rel = registry.lookup_path(winner["doc_id"])
                    rel_for_root = doc.get("rel_path", "")
                    if canonical_rel and rel_for_root and abs_path_str.endswith(rel_for_root):
                        docs_root = Path(abs_path_str[: -len(rel_for_root)])
                        _annotate_canonical_sidecar(docs_root, canonical_rel, doc, logger)
                    # Record the skip so the diff stops re-processing this duplicate
                    # every run (it is never in the table, so otherwise looks "new").
                    note_skip(f"duplicate_of:{winner['doc_id']}")
                    return

        # --- Determine source_type ---
        # Prefer explicit source_type from the record (set by SourceRecord); fall back
        # to the extension-based map for backward compat.
        source_type = canonical_source_type(doc.get("source_type") or ext)

        # --- Extract text via Source dispatch ---
        # Look up the owning Source and original SourceRecord, then call source.extract().
        # This is source-agnostic: FilesystemSource reads files; PostgresSource uses
        # cached text from scan(); future sources can do whatever they need.
        sources_by_name: dict = _RUNTIME.get("sources_by_name", {})
        source_records_by_ns_doc_id: dict = _RUNTIME.get("source_records_by_ns_doc_id", {})
        src = sources_by_name.get(source_name)
        source_record = source_records_by_ns_doc_id.get(doc_id)

        with _tracer.start_as_current_span("extract", attributes={"source_type": source_type}):
            with _measure_index_memory("extract", doc_id):
                if src is not None and source_record is not None:
                    result = src.extract(source_record)
                else:
                    # Fallback: direct extract_text for records that pre-date the source refactor
                    # (e.g., tasks spawned from a _RUNTIME that doesn't have sources_by_name yet).
                    pdf_cfg = config.get("pdf", {})
                    abs_path = doc.get("abs_path", doc_id)
                    result = extract_text(
                        file_path=abs_path,
                        ext=ext,
                        ocr_provider=ocr_provider,
                        media_provider=media_provider,
                        pdf_strategy=pdf_cfg.get("strategy", "text_then_ocr"),
                        min_text_chars=pdf_cfg.get("min_text_chars_before_ocr", 200),
                        ocr_page_limit=pdf_cfg.get("ocr_page_limit", 200),
                    )

        # Byte-detected media can differ from the collector's filename suffix.
        detected_type = result.frontmatter.get("media_type")
        if detected_type in {"audio", "video", "img"}:
            source_type = detected_type

        # Extraction provenance. The degradation capture is opened per document
        # immediately before this task runs, and enrichment failures are noted
        # later, so everything captured so far came from extraction — whichever
        # extractor ran. Recording it here keeps "indexed but incomplete" a
        # single path instead of a per-extractor special case.
        content_failures = sorted({d.reason for d in collect_degradations()})
        content_status = result.content_status(content_failures)

        source_metadata = (
            getattr(source_record, "metadata", {}) if source_record is not None else {}
        )
        source_metadata = source_metadata if isinstance(source_metadata, dict) else {}
        sensitive_decision = sanitize_sensitive_content(
            result.full_text,
            source_type=source_type,
            metadata=source_metadata,
        )
        if sensitive_decision.quarantine:
            if store.contains_doc_id(doc_id):
                store.delete_by_doc_ids([doc_id])
            note_skip("sensitive_content_quarantined")
            logger.warning(
                "Quarantined credential-bearing message %s (categories=%s)",
                doc_id,
                ",".join(sensitive_decision.finding_kinds),
            )
            return
        if sensitive_decision.finding_kinds:
            logger.warning(
                "Redacted sensitive content in %s (categories=%s)",
                doc_id,
                ",".join(sensitive_decision.finding_kinds),
            )
        source_metadata = sensitive_decision.metadata
        sanitized_event_text = sensitive_decision.text
        full_text = _with_communication_caption(
            sensitive_decision.text,
            source_metadata,
        )
        # Strip decode-loop / padding repetition before it reaches chunking:
        # OCR "OO OO OO" loops, PDF sentence loops, marketing-mail invisible
        # padding, empty spreadsheet rows. Healthy text is untouched.
        full_text = collapse_runaway_repetition(full_text)

        context_text = ""
        context_meta: dict[str, str] = {}
        communication_context_provider = _RUNTIME.get("communication_context_provider")
        comm_item = communication_item_from_record(doc, source_metadata, full_text)
        if comm_item is not None and communication_context_provider is not None:
            with _tracer.start_as_current_span("attachment.context.resolve") as context_span:
                try:
                    envelope = communication_context_provider.get_context_envelope(comm_item)
                    context_text = format_context_envelope_for_prompt(envelope)
                    context_meta = envelope_metadata(envelope)
                    context_meta, _context_metadata_kinds = sanitize_metadata(context_meta)
                    context_span.set_attribute("before_count", len(envelope.same_channel_before))
                    context_span.set_attribute("after_count", len(envelope.same_channel_after))
                    context_span.set_attribute("has_context", bool(context_text))
                except Exception as exc:
                    context_span.set_attribute("before_count", 0)
                    context_span.set_attribute("after_count", 0)
                    context_span.set_attribute("has_context", False)
                    logger.warning("Communication context failed for '%s': %s", doc_id, exc)
                    _RUNTIME.setdefault("_warnings", []).append(
                        f"communication_context_failed:{doc_id}:{exc}"
                    )

        if not full_text.strip() and not context_text:
            if collect_degradations():
                # Emptiness caused by a transient extraction failure (OCR/vision
                # timeout, backend down) — leave it to the degraded lane, which
                # retries with capped attempts instead of the daily skip window.
                logger.debug(f"No text extracted (degraded, will retry): {doc_id}")
            else:
                # Genuinely contentless (empty transcript row, blank mail body,
                # sidecar JSON with no text). Record a skip so the diff stops
                # re-processing it every run; the ledger re-attempts it after
                # _SKIP_RETRY_SECONDS or as soon as the doc changes.
                note_skip("no_text_extracted")
                logger.debug(f"No text extracted: {doc_id}")
            return

        # --- Extract document-level metadata ---
        fm, _frontmatter_sensitive_kinds = sanitize_metadata(result.frontmatter)
        if source_type == "pg_message":
            # Message natural keys are opaque IDs, not paths: Path.stem would
            # truncate dotted RFC-822 IDs and embed them as document titles.
            title = str(fm.get("subject") or "").strip()
            if not title:
                title = next(
                    (value.strip() for key in ("filename", "original_filename")
                     if isinstance(value := fm.get(key), str)
                     and value.strip() and not value.strip().startswith("<")),
                    "",
                )
            if not title:
                title = "Message " + hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:12]
        else:
            title = fm.get("title") or extract_title(full_text, doc_id)
        tags = normalize_tags(fm.get("tags"))
        folder = derive_folder(rel_path)
        status = fm.get("status", "archived" if folder.lower() in ("archive", "archived") else "active")
        created = str(fm["created"]) if "created" in fm else ""
        description = str(fm.get("description", "")).strip()
        author = str(fm.get("author", "")).strip()
        keywords = normalize_tags(fm.get("keywords"))

        # Collect remaining frontmatter fields into custom_meta JSON
        _KNOWN_FM_KEYS = {"title", "tags", "status", "created", "description", "author", "keywords"}
        extra_fm = {k: str(v) for k, v in fm.items() if k not in _KNOWN_FM_KEYS and v is not None}
        import json as _json
        custom_meta = _json.dumps(extra_fm, default=str) if extra_fm else ""

        # Shared metadata for all chunks of this doc
        doc_meta = {
            "doc_id": doc_id,
            "rel_path": rel_path,
            "source_type": source_type,
            "source_name": source_name,
            "mtime": mtime,
            "change_hash": doc.get("change_hash", ""),
            "size": size,
            "title": title,
            "tags": tags,
            "folder": folder,
            "status": status,
            "created": created,
            "description": description,
            "author": author,
            "keywords": keywords,
            "custom_meta": custom_meta,
            "section": "",
            # Consumer-visible extraction provenance: search can filter or
            # deprioritise documents whose primary content never arrived.
            "content_status": content_status,
            "content_failure_reasons": ", ".join(content_failures),
        }
        # Promote extra frontmatter to real columns (skip collisions with reserved keys)
        for k, v in extra_fm.items():
            if k not in doc_meta:
                doc_meta[k] = v
        for k in _COMMUNICATION_METADATA_KEYS:
            v = source_metadata.get(k)
            if v and k not in doc_meta:
                doc_meta[k] = str(v)
        for k, v in context_meta.items():
            if k not in doc_meta:
                doc_meta[k] = v

        # --- LLM document enrichment (summary, entities, topics, etc.) ---
        llm_generator = _RUNTIME.get("llm_generator")
        taxonomy_store = _RUNTIME.get("taxonomy_store")
        enrichment_cfg = _RUNTIME.get("config", {}).get("enrichment", {})
        with _measure_index_memory("enrichment", doc_id):
            if content_status == CONTENT_MISSING:
                # Enriching a document whose content extractor produced nothing
                # describes the *file*, not the document: production emitted
                # "topics=image, photo, MPO format" for maintenance photos that
                # were never read. Generic filler presented as content topics is
                # worse than no topics, and it changed on every pass. Skipping
                # also drops a per-run LLM call for a doc we cannot enrich.
                doc_meta.update(empty_enrichment())
            elif llm_generator:
                max_input_chars = enrichment_cfg.get("max_input_chars", 4000)
                existing_enrichment = _existing_enrichment_from_store(store, doc_id)
                prior_doc_type = (existing_enrichment.get("enr_doc_type") or "").strip()
                enrichment = enrich_document(
                    text=full_text,
                    title=title,
                    source_type=source_type,
                    generator=llm_generator,
                    max_input_chars=max_input_chars,
                    max_output_tokens=enrichment_cfg.get("max_output_tokens", 512),
                    taxonomy_store=taxonomy_store,
                    context_text=context_text,
                    record_taxonomy_usage=False,
                    postprocess_enrichment=bool(
                        enrichment_cfg.get("postprocess_enrichment", False)
                    ),
                    postprocess_rules=enrichment_cfg.get("postprocess_rules"),
                    existing_doc_type=prior_doc_type,
                    case_folder_patterns=enrichment_cfg.get("case_folder_patterns"),
                )
                enrichment_failed = bool(enrichment.get("_enrichment_failed"))
                unknown = int(enrichment.pop("_doc_type_unknown", "0") or "0")
                disagreement = int(enrichment.pop("_doc_type_disagreement", "0") or "0")
                _note_enrichment_counter("unknown_label", unknown)
                _note_enrichment_counter("disagreement", disagreement)
                folder_repair = enrichment.pop("_suggested_folder_repair", "")
                if folder_repair:
                    _note_enrichment_counter(
                        "folder_snapped" if folder_repair == REASON_SNAPPED
                        else "folder_rejected"
                    )
                _note_enrichment_counter("llm_call")
                if enrichment_failed:
                    reason = enrichment.pop("_enrichment_failed")
                    logger.warning("Enrichment failed for '%s': %s", doc_id, reason)
                    _RUNTIME.setdefault("_warnings", []).append(
                        f"enrichment_failed:{doc_id}:{reason}"
                    )
                    note_degradation(
                        "enrichment_failed",
                        transient=bool(enrichment.get("_enrichment_transient")),
                    )
                    if reason.startswith("structured_output_contract_violation:"):
                        return
                elif not enrichment.get("enr_summary"):
                    logger.warning("Enrichment returned empty summary for '%s' — LLM may have failed silently", doc_id)
                if not enrichment_failed:
                    _queue_taxonomy_usage(
                        enrichment,
                        _RUNTIME.get("taxonomy_usage"),
                        enrichment_cfg.get("case_folder_patterns"),
                    )
                enrichment.pop("_enrichment_failed", None)
                enrichment.pop("_enrichment_transient", None)
                doc_meta.update(_strip_enrichment_internal_keys(enrichment))
            else:
                doc_meta.update(empty_enrichment())

        # --- Provider-outage write guard ---
        # A transient degradation means a provider was unreachable, not that the
        # document changed: the text/enrichment it would have produced is missing
        # for reasons that say nothing about this doc. Writing anyway replaces a
        # good row with a poorer one (#0619). Keep what is indexed and let the
        # degraded ledger re-process it; a doc that has never been indexed is
        # still written, because a partial row beats no row.
        if _keep_indexed_version_on_outage(doc_id, store, logger):
            return

        # --- Importance: frontmatter overrides LLM, track source ---
        fm_importance = fm.get("importance")
        if fm_importance is not None:
            # User provided importance in YAML frontmatter — use it
            try:
                imp_val = max(0.0, min(1.0, float(fm_importance)))
            except (TypeError, ValueError):
                imp_val = 0.5
            doc_meta["enr_importance"] = str(imp_val)
            doc_meta["enr_importance_source"] = "frontmatter"
        elif doc_meta.get("enr_importance"):
            # LLM generated it during enrichment
            doc_meta["enr_importance_source"] = "llm"
        else:
            # No enrichment and no frontmatter — neutral default
            doc_meta["enr_importance"] = "0.5"
            doc_meta["enr_importance_source"] = "default"

        # --- Make the gathered conversation context searchable ---
        # Keep context in the content chunk for hybrid queries that combine
        # media details with nearby-message terms. Also emit one short context
        # chunk below when media/document text exists: production retrieval
        # showed long vision descriptions can dilute an exact nearby-message
        # query even though that message is present at the end of the embedding.
        content_text_available = bool(full_text.strip())
        if context_text:
            context_block = f"[Conversation context]\n{context_text}"
            full_text = (
                f"{full_text}\n\n{context_block}"
                if full_text.strip()
                else context_block
            )

        # --- Chunk and build nodes ---
        # Three paths:
        #   1. Multi-page PDF  → page-aware chunks, context header per page
        #   2. Markdown         → heading-aware sections, context header per section
        #   3. Images / 1-page PDF → flat chunks with context header
        # Every chunk is prepended with a contextual header before embedding
        # so it is self-describing in isolation.
        nodes: list[TextNode] = []
        chunk_budget = _DocumentChunkBudget(
            doc_id,
            config.get("chunking", {}).get(
                "max_chunks_per_document",
                _DEFAULT_MAX_CHUNKS_PER_DOCUMENT,
            ),
            logger,
        )

        if ext == "pdf" and len(result.pages) > 1:
            for page_text in result.pages:
                if not page_text.text.strip():
                    continue
                page_body = page_text.text
                if page_text.page == 0:
                    page_body = _with_communication_caption(page_body, source_metadata)
                page_body = redact_sensitive_text(page_body)
                page_body = collapse_runaway_repetition(page_body)
                raw_chunks = chunk_budget.take(
                    _split_section(
                        page_body, splitter, semantic_splitter, semantic_threshold,
                        max_chunks=chunk_budget.remaining,
                    )
                )
                ctx = _build_chunk_context(doc_meta, page=page_text.page)
                contextualized = [ctx + c for c in raw_chunks]
                with _tracer.start_as_current_span("embed", attributes={"chunk_count": len(contextualized)}):
                    with _measure_index_memory("embed", doc_id):
                        page_vectors = embed_provider.embed_texts(contextualized)

                for i, (ctx_text, raw_text, vector) in enumerate(
                    zip(contextualized, raw_chunks, page_vectors, strict=True)
                ):
                    loc = f"p:{page_text.page}:c:{i}"
                    chunk_uid = f"{doc_id}::{loc}"
                    snippet = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text
                    node = TextNode(
                        text=ctx_text,
                        id_=chunk_uid,
                        embedding=vector,
                        metadata={**doc_meta, "loc": loc, "snippet": snippet},
                    )
                    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
                    nodes.append(node)

        elif source_type in ("md", "doc", "pres", "html", "epub", "csv"):
            # Heading-aware: split at h1-h3 boundaries, then SentenceSplitter within.
            sections = _split_markdown_by_headings(full_text)
            all_raw: list[str] = []
            all_ctx: list[str] = []
            all_sections: list[str] = []

            for heading_ctx, section_text in sections:
                if len(all_raw) > chunk_budget.remaining:
                    break  # already past what this document may keep
                raw_chunks = _split_section(
                    section_text, splitter, semantic_splitter, semantic_threshold,
                    max_chunks=chunk_budget.remaining - len(all_raw),
                )
                ctx = _build_chunk_context(
                    doc_meta, section=heading_ctx if heading_ctx else None
                )
                for raw in raw_chunks:
                    all_raw.append(raw)
                    all_ctx.append(ctx + raw)
                    all_sections.append(heading_ctx)

            all_raw = chunk_budget.take(all_raw)
            all_ctx = all_ctx[:len(all_raw)]
            all_sections = all_sections[:len(all_raw)]

            with _tracer.start_as_current_span("embed", attributes={"chunk_count": len(all_ctx)}):
                with _measure_index_memory("embed", doc_id):
                    vectors = embed_provider.embed_texts(all_ctx)

            for i, (ctx_text, raw_text, sec, vector) in enumerate(
                zip(all_ctx, all_raw, all_sections, vectors, strict=True)
            ):
                loc = f"c:{i}"
                chunk_uid = f"{doc_id}::{loc}"
                snippet = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text
                meta = {**doc_meta, "loc": loc, "snippet": snippet}
                meta["section"] = sec
                node = TextNode(
                    text=ctx_text,
                    id_=chunk_uid,
                    embedding=vector,
                    metadata=meta,
                )
                node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
                nodes.append(node)

        else:
            # Images, media, or single-page PDFs
            loc_prefix = source_type if source_type in ("img", "audio", "video") else ""
            raw_chunks = chunk_budget.take(
                _split_section(
                    full_text, splitter, semantic_splitter, semantic_threshold,
                    max_chunks=chunk_budget.remaining,
                )
            )
            ctx = _build_chunk_context(doc_meta)
            contextualized = [ctx + c for c in raw_chunks]
            with _tracer.start_as_current_span("embed", attributes={"chunk_count": len(contextualized)}):
                with _measure_index_memory("embed", doc_id):
                    vectors = embed_provider.embed_texts(contextualized)

            for i, (ctx_text, raw_text, vector) in enumerate(
                zip(contextualized, raw_chunks, vectors, strict=True)
            ):
                loc = f"{loc_prefix}:c:{i}" if loc_prefix else f"c:{i}"
                chunk_uid = f"{doc_id}::{loc}"
                snippet = (raw_text[:200] + "...") if len(raw_text) > 200 else raw_text
                node = TextNode(
                    text=ctx_text,
                    id_=chunk_uid,
                    embedding=vector,
                    metadata={**doc_meta, "loc": loc, "snippet": snippet},
                )
                node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
                nodes.append(node)

        if context_text and content_text_available:
            attachment_label = {
                "img": "Image",
                "audio": "Audio",
                "video": "Video",
                "pdf": "PDF",
            }.get(source_type, "Document")
            context_body = (
                f"{attachment_label} attachment. "
                "Conversation messages before and after this attachment.\n\n"
                f"[Conversation context]\n{context_text}"
            )
            bounded_context = chunk_budget.take([context_body])
            if bounded_context:
                with _tracer.start_as_current_span(
                    "embed", attributes={"chunk_count": 1}
                ):
                    with _measure_index_memory("embed", doc_id):
                        context_vector = embed_provider.embed_texts(bounded_context)[0]
            else:
                context_vector = None
            context_loc = "context:c:0"
            if context_vector is not None:
                context_node = TextNode(
                    text=context_body,
                    id_=f"{doc_id}::{context_loc}",
                    embedding=context_vector,
                    metadata={
                        **doc_meta,
                        "loc": context_loc,
                        "snippet": context_text[:200],
                    },
                )
                context_node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                    node_id=doc_id
                )
                nodes.append(context_node)

        # --- Persist into store ---
        # The scan/diff proves which documents are absent. Insert those
        # directly: a no-match Lance delete still commits a metadata version,
        # doubling retained manifests for large new-document batches.
        if doc_id in _RUNTIME.get("storage_insert_doc_ids", set()):
            wrote_chunks = store.insert_nodes(nodes, known_absent=True)
            write_mode = "Inserted" if wrote_chunks else "Skipped"
        else:
            store.upsert_nodes(nodes)
            write_mode = "Upserted"
            wrote_chunks = True
        if not wrote_chunks:
            logger.info(
                "Skipped write for %s — chunks already present from concurrent indexing",
                doc_id,
            )
            return
        logger.info(f"{write_mode} {len(nodes)} chunks: {doc_id}")
        _record_index_write(len(nodes))
        _record_freshness_watermark(doc_meta, mtime)

        if content_status == CONTENT_MISSING:
            # Counted only once the write succeeded: this is a document that is
            # now searchable without any of its own content.
            _note_indexed_incomplete(doc_id)

        chunks = []
        for node in nodes:
            node_meta = getattr(node, "metadata", {}) or {}
            chunks.append({
                "loc": str(node_meta.get("loc") or ""),
                "snippet": str(node_meta.get("snippet") or ""),
                "text": getattr(node, "text", "") or "",
            })

        event = build_document_indexed_event(
            doc_id=doc_id,
            source_name=source_name,
            source_type=source_type,
            rel_path=rel_path,
            abs_path=str(doc.get("abs_path", "")),
            text=sanitized_event_text,
            # text_origin rides on the callback only: storing it would add a
            # metadata sub-field and widen the whole Lance table.
            metadata=(
                {**doc_meta, "text_origin": result.text_origin}
                if getattr(result, "text_origin", None) else doc_meta
            ),
            chunks=chunks,
        )
        _dispatch_document_indexed_event(config, event, logger)


def _bounded_executor_map(
    executor: Executor,
    function: Callable[[Any], Any],
    items: Iterable[Any],
    *,
    max_pending: int,
) -> Iterator[Any]:
    """Map with a completion-driven, bounded submission window.

    ``Executor.map`` eagerly submits the entire iterable on supported Python
    versions. Keeping at most ``max_pending`` futures prevents a large document
    backlog from being retained a second time inside the executor queue. Results
    remain input-ordered to preserve the prior contract.
    """
    item_iter = iter(items)
    pending: dict[Any, int] = {}
    ready: dict[int, Any] = {}
    next_sequence = 0
    next_to_yield = 0

    def submit_one() -> bool:
        nonlocal next_sequence
        try:
            item = next(item_iter)
        except StopIteration:
            return False
        context = copy_context()
        pending[executor.submit(context.run, function, item)] = next_sequence
        next_sequence += 1
        return True

    for _ in range(max(1, max_pending)):
        if not submit_one():
            break

    while pending:
        completed, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in completed:
            sequence = pending.pop(future)
            ready[sequence] = future.result()
            submit_one()
        while next_to_yield in ready:
            yield ready.pop(next_to_yield)
            next_to_yield += 1


def _process_docs(
    docs: list[dict],
    concurrency: int = 1,
    *,
    checkpoint: Callable[[], Any] | None = None,
    checkpoint_every: int = 0,
) -> list[str]:
    """Process a batch of docs. Return list of failed doc_ids.

    concurrency=1 is the serial baseline (identical to the pre-refactor loop).
    concurrency>1 uses a ThreadPoolExecutor; exceptions in one worker do not
    affect others. FTS index rebuild is deliberately NOT done here — it is
    invoked exactly once by the flow after all docs have been processed.

    `checkpoint` runs every `checkpoint_every` documents with no worker in
    flight — the yield point a many-hour run needs to serve work that arrived
    after it started (#1625). The pool is not torn down between batches, so a
    checkpoint costs one barrier, not a re-warm.
    """
    logger = _get_logger()
    failed_docs: list[str] = []
    debug_concurrency = os.environ.get("INDEXER_DEBUG_CONCURRENCY", "").strip().lower() not in {
        "",
        "0",
        "false",
        "no",
    }
    active_workers = 0
    peak_active_workers = 0
    active_lock = threading.Lock()

    def _run_one(doc: dict) -> str | None:
        nonlocal active_workers, peak_active_workers
        observer = _RUNTIME.get("memory_observer")
        if observer is not None:
            observer.sample("doc_start", phase="process", doc_id=doc["doc_id"])
        outcome = "ok"
        skip_reasons: list[str] = []
        # Heartbeat: a worker picking up a doc means the indexer is progressing.
        # When all workers are stuck (a freeze) this stops, and /health flips to 503.
        _write_heartbeat(_RUNTIME.get("index_root"))
        if debug_concurrency:
            with active_lock:
                active_workers += 1
                current_active = active_workers
                peak_active_workers = max(peak_active_workers, current_active)
                current_peak = peak_active_workers
            logger.info(
                "concurrency-debug start doc_id=%s thread=%s active=%d peak_active=%d",
                doc["doc_id"],
                threading.current_thread().name,
                current_active,
                current_peak,
            )
        try:
            begin_degradation_capture()
            process_doc_task(doc)
            reasons = collect_degradations()
            skips = collect_skips()
            if skips:
                # Permanent skip (duplicate/oversized/corrupt): record with the
                # file's change key so the diff stops looping.
                skip_reasons = _record_permanent_skip(doc, skips)
            else:
                lock = _RUNTIME.get("degraded_lock")
                if lock is not None:
                    with lock:
                        doc_id = doc["doc_id"]
                        if reasons:
                            _RUNTIME.setdefault("degraded_now", {})[doc_id] = reasons
                            _RUNTIME.setdefault("skip_clean", set()).add(doc_id)
                        else:
                            # Indexed cleanly — drop from both ledgers.
                            _RUNTIME.setdefault("degraded_clean", set()).add(doc_id)
                            _RUNTIME.setdefault("skip_clean", set()).add(doc_id)
            return None
        except Exception as exc:
            outcome = "failed"
            transient = is_transient(exc)
            lock = _RUNTIME.get("degraded_lock")
            if transient:
                logger.warning(
                    "Deferring %s after transient processing failure: %s",
                    doc["doc_id"],
                    exc,
                )
                if lock is not None:
                    with lock:
                        doc_id = doc["doc_id"]
                        _RUNTIME.setdefault("degraded_now", {})[doc_id] = [
                            Degradation(
                                f"processing_failed:{type(exc).__name__}",
                                transient=True,
                            )
                        ]
                        _RUNTIME.setdefault("skip_clean", set()).add(doc_id)
            else:
                logger.error("Skipping %s after retries exhausted: %s", doc["doc_id"], exc)
                # Terminal failure (deterministic 400, corrupt source): re-running
                # it produces the same failure, so quarantine it with the file's
                # change key exactly like a permanent skip. Without this the doc
                # is re-fetched, re-OCR'd, re-enriched and re-embedded on every
                # run, forever (#0569) — the skip ledger's bounded retry turns
                # that into one attempt per day until the content changes. It is
                # a ledgered skip, so it is counted as one (#2184).
                skip_reasons = _record_permanent_skip(
                    doc, [f"terminal_error:{type(exc).__name__}"]
                )
            return doc["doc_id"]
        finally:
            if debug_concurrency:
                with active_lock:
                    active_workers -= 1
                    current_active = active_workers
                    current_peak = peak_active_workers
                logger.info(
                    "concurrency-debug finish doc_id=%s thread=%s active=%d peak_active=%d",
                    doc["doc_id"],
                    threading.current_thread().name,
                    current_active,
                    current_peak,
                )
            if observer is not None:
                observer.sample(
                    "doc_finish",
                    phase="process",
                    doc_id=doc["doc_id"],
                    outcome=outcome,
                )
            _advance_run_progress(skip_reasons=skip_reasons)
            _write_heartbeat(_RUNTIME.get("index_root"))

    batch_size = max(int(checkpoint_every), concurrency) if checkpoint else 0

    if concurrency <= 1 or len(docs) <= 1:
        for position, doc in enumerate(docs, start=1):
            bad = _run_one(doc)
            if bad is not None:
                failed_docs.append(bad)
            if batch_size and position % batch_size == 0:
                checkpoint()
        if debug_concurrency:
            logger.info(
                "concurrency-debug summary docs=%d concurrency=%d peak_active=%d failed=%d",
                len(docs),
                concurrency,
                peak_active_workers,
                len(failed_docs),
            )
        return failed_docs

    # Process the first doc serially to ensure the LanceDB table exists before
    # concurrent workers start. LanceDBVectorStore.add() creates the table on
    # first call and that initialization is not thread-safe — racing workers
    # can hit "Table already exists" errors.
    first_bad = _run_one(docs[0])
    if first_bad is not None:
        failed_docs.append(first_bad)

    from concurrent.futures import ThreadPoolExecutor

    remaining = docs[1:]
    stride = batch_size or max(1, len(remaining))
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for start in range(0, len(remaining), stride):
            for result in _bounded_executor_map(
                ex,
                _run_one,
                remaining[start : start + stride],
                max_pending=concurrency,
            ):
                if result is not None:
                    failed_docs.append(result)
            if batch_size:
                checkpoint()
    if debug_concurrency:
        logger.info(
            "concurrency-debug summary docs=%d concurrency=%d peak_active=%d failed=%d",
            len(docs),
            concurrency,
            peak_active_workers,
            len(failed_docs),
        )
    return failed_docs


def _log_failed_docs(
    failed_docs: list[str],
    transient_doc_ids: set[str],
    logger,
) -> None:
    """Log transient deferrals apart from terminal document failures."""
    transient_failures = [doc_id for doc_id in failed_docs if doc_id in transient_doc_ids]
    terminal_failures = [doc_id for doc_id in failed_docs if doc_id not in transient_doc_ids]
    if transient_failures:
        logger.info(
            "Deferred %d docs after transient processing failures: %s",
            len(transient_failures),
            transient_failures[:20],
        )
    if terminal_failures:
        logger.warning(
            "Failed to process %d docs: %s", len(terminal_failures), terminal_failures[:20]
        )


@task
def delete_docs_task(doc_ids: list[str]) -> None:
    """Remove all chunk nodes for the given doc_ids."""
    if doc_ids:
        store: LanceDBStore = _RUNTIME["store"]
        store.delete_by_doc_ids(doc_ids)


@task
def index_stats_task(
    progress: Mapping[str, Any],
    to_delete_count: int,
    run_seconds: float | None = None,
) -> None:
    """Log what the run wrote, what it skipped and why, and optional duration.

    `progress` is a run progress snapshot: its indexed counts come from the
    store write seam, so a run that examined a queue but wrote nothing reports
    zero here. The predecessor of this line reported the queue length, which
    made "22 documents indexed" and "22 documents skipped" identical (#1173).
    """
    logger = get_run_logger()
    skip_reasons = dict(progress.get("skip_reasons") or {})
    message = (
        f"Index stats: indexed_docs={int(progress.get('indexed_docs') or 0)}, "
        f"indexed_chunks={int(progress.get('indexed_chunks') or 0)}, "
        f"skipped={int(progress.get('skipped') or 0)}"
    )
    if skip_reasons:
        message += f" {dict(sorted(skip_reasons.items()))}"
    message += f", deleted={to_delete_count}"
    if run_seconds is not None:
        message += f", seconds={run_seconds:.1f}"
    logger.info(message)


def _enrichment_run_telemetry(degraded_write_count: int) -> dict[str, int]:
    """This run's structured-enrichment quality, for the summary and metadata.

    Answers in one place what the run cost and what it stored: how often the
    first structured response was usable, how many second LLM calls that
    misjudgement or a real truncation forced, and how many documents were
    written degraded anyway (#1097).
    """
    stats = enrichment_telemetry.snapshot()
    stats["degraded_writes"] = degraded_write_count
    return stats


def _log_enrichment_telemetry(logger, stats: dict[str, int]) -> None:
    attempts = stats["attempts"]
    if not attempts:
        return
    logger.info(
        "Enrichment structured output: attempts=%d first_pass_valid=%d (%.1f%%) "
        "retries=%d recovered=%d degraded_writes=%d",
        attempts,
        stats["first_pass_usable"],
        stats["first_pass_usable"] * 100.0 / attempts,
        stats["retries"],
        stats["retries_recovered"],
        stats["degraded_writes"],
    )


@task
def write_index_metadata_task(
    index_root: str | Path,
    doc_count: int,
    chunk_count: int | None,
    failed_docs: list[str] | None = None,
    warnings: list[str] | None = None,
    *,
    enrichment: dict[str, int] | None = None,

    docs_indexed_incomplete: int = 0,
) -> None:
    """Write index_metadata.json for file_status (last_run_at, counts, failures, warnings)."""
    import json
    from collections import Counter
    from datetime import datetime, timezone
    path = Path(index_root) / "index_metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta: dict = {
        "last_run_at": datetime.now(timezone.utc).isoformat(),
        "doc_count": doc_count,
        "chunk_count": chunk_count,
        # Docs that landed in the index with none of their own content (an
        # extractor failed) — a recall hole a consumer can watch without
        # tracing individual doc ids.
        "docs_indexed_incomplete": docs_indexed_incomplete,
    }
    if failed_docs:
        meta["failed_count"] = len(failed_docs)
        meta["failed_docs"] = failed_docs[:20]
    if warnings:
        warning_counts = Counter(w.split(":", 1)[0] for w in warnings)
        meta["warning_count"] = len(warnings)
        meta["warning_counts"] = dict(sorted(warning_counts.items()))
        meta["enrichment_failed_count"] = warning_counts.get("enrichment_failed", 0)
        meta["warnings"] = warnings[:50]
    if enrichment and enrichment.get("attempts"):
        meta["enrichment"] = enrichment
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


def _recover_corrupt_table(index_root: str | Path, table_name: str, logger) -> LanceDBStore | None:
    """Detect and auto-recover a corrupt LanceDB table.

    Walks versions backward to find the last readable one, exports its data,
    and recreates the table. Returns a new LanceDBStore on success, None on failure.
    """
    import lance

    lance_path = str(Path(index_root) / f"{table_name}.lance")
    if not Path(lance_path).exists():
        return None

    logger.warning("Corruption detected — attempting auto-recovery for %s", lance_path)

    # Find the last clean version
    try:
        ds = lance.dataset(lance_path)
        versions = sorted(ds.versions(), key=lambda x: x["version"], reverse=True)
    except Exception as exc:
        logger.error("Cannot read dataset versions: %s", exc)
        return None

    # Find the last clean version (cheap probe first, full read only once)
    clean_version = None
    for v in versions:
        ver = v["version"]
        try:
            ds_v = lance.dataset(lance_path, version=ver)
            ds_v.to_table(limit=1)  # cheap validation — don't load full dataset
            clean_version = ver
            break
        except Exception:
            continue

    if clean_version is None:
        logger.error("No readable version found — manual recovery needed")
        return None

    # Full read only for the validated version
    clean_table = lance.dataset(lance_path, version=clean_version).to_table()
    logger.info(
        "Found clean version %d with %d rows — rebuilding table",
        clean_version, clean_table.num_rows,
    )

    # Move corrupt dataset aside and write clean one
    corrupt_path = lance_path + ".corrupt"
    if Path(corrupt_path).exists():
        shutil.rmtree(corrupt_path)
    shutil.move(lance_path, corrupt_path)
    lance.write_dataset(clean_table, lance_path)

    # Verify the new dataset
    ds_new = lance.dataset(lance_path)
    _ = ds_new.to_table(limit=1)
    logger.info(
        "Recovery complete: %d rows restored. Corrupt backup at %s",
        ds_new.count_rows(), corrupt_path,
    )

    # Return a fresh store pointing at the rebuilt table
    return LanceDBStore(index_root, table_name)


def _should_use_shadow_rebuild(
    force_full_rebuild: bool,
    stored_doc_count: int,
) -> bool:
    """Shadow rebuild is an EXPLICIT, deliberate operation — never auto-inferred.

    A shadow rebuild reprocesses EVERY scanned doc into a fresh table. There is
    no diff shape that should auto-trigger it:

      - A large incremental change (bulk add, mass edit) must upsert in place;
        only the changed docs are processed and search stays live. Reprocessing
        the untouched docs is pure waste.
      - A config/embedding-model change that genuinely needs a full reindex does
        NOT change file mtimes, so it can never be diff-detected anyway.

    So the only correct trigger is an explicit request (safety.force_full_rebuild),
    and only when there is an existing populated table worth preserving with a
    shadow during the rebuild (empty store just builds in place). This makes it
    impossible for any automatic caller — scheduled refresh, partial scan,
    degraded self-heal — to escalate to a full-corpus reprocess.
    """
    return bool(force_full_rebuild) and stored_doc_count > 0


def _scan_and_register_sources(
    all_sources, doc_id_store, index_root, *, logger: logging.Logger | None = None
) -> tuple[list[dict], dict[str, object], list[str]]:
    """Scan every configured source, build the record list + record map, and
    register each namespaced doc_id in the persistent registry.

    Registering the namespaced doc_id lets all_mappings() return
    {namespaced_id: rel_path} for test/tool use and distinct_source_names()
    enumerate every source that has indexed docs.

    Sources are isolated from each other: a source whose scan() raises is
    reported in the returned failed-source list and contributes nothing, and
    the remaining sources are still scanned. One transient dependency blip
    (a database in crash recovery, an unmounted root) used to propagate out of
    the flow and cost an entire index cycle, including every source that was
    perfectly healthy (#2020).

    A failed source's *partial* records are dropped rather than committed. Its
    scan produced no evidence about the source at all, and every downstream
    rule that reads "stored but not scanned" as removal — the delete diff, the
    registry reap, the degraded ledger — must see the source as unscanned
    rather than as half-emptied.

    The scan runs before any doc is processed, so it is one of the flow's two
    per-doc-heartbeat-free windows (the other is the post-processing/FTS phase).
    On a large corpus it can dominate a run's wall-clock, so it re-stamps the
    indexer heartbeat as it progresses — otherwise a healthy but busy scan ages
    the heartbeat past INDEXER_HEARTBEAT_MAX_AGE and /health false-503s (#0127).

    Returns (records, {namespaced doc_id: SourceRecord}, failed source names).
    """
    log = logger or logging.getLogger(__name__)
    all_records: list[dict] = []
    source_records_by_ns_doc_id: dict[str, object] = {}  # namespaced doc_id → SourceRecord
    failed_sources: list[str] = []
    _write_heartbeat(index_root)  # scan started — progress, not a freeze
    scanned_count = 0
    for src in all_sources:
        src_records: list[dict] = []
        src_records_by_ns_doc_id: dict[str, object] = {}
        try:
            for rec in src.scan():
                ns_doc_id = f"{src.name}::{rec.doc_id}"
                src_records.append({
                    "doc_id": ns_doc_id,
                    "rel_path": rec.natural_key,
                    "abs_path": rec.metadata.get("abs_path", rec.natural_key),
                    "mtime": rec.mtime,
                    "change_hash": getattr(rec, "change_hash", "") or "",
                    "size": rec.size,
                    "ext": rec.metadata.get("ext", ""),
                    "source_type": rec.source_type,
                    "source_name": src.name,
                    **(
                        {"skip_reason": rec.metadata["skip_reason"]}
                        if rec.metadata.get("skip_reason")
                        else {}
                    ),
                })
                src_records_by_ns_doc_id[ns_doc_id] = rec
                scanned_count += 1
                if scanned_count % _SCAN_HEARTBEAT_EVERY == 0:
                    _write_heartbeat(index_root)
        except Exception as exc:
            failed_sources.append(src.name)
            log.error(
                "Source '%s' failed to scan after %d record(s) (%s: %s) — its "
                "documents are left untouched this run; the remaining sources "
                "are still indexed",
                src.name, len(src_records), type(exc).__name__, exc,
                exc_info=True,
            )
            continue
        all_records.extend(src_records)
        source_records_by_ns_doc_id.update(src_records_by_ns_doc_id)
        for record in src_records:
            doc_id_store.register(
                record["doc_id"], record["rel_path"], source_name=src.name
            )
    _write_heartbeat(index_root)  # scan complete — enter diff/process
    return all_records, source_records_by_ns_doc_id, failed_sources


# --- Flow ---


def _activate_exclusive_writer_store(store):
    """Keep one store handle stable for the externally locked table session."""
    session = store.exclusive_writer_session()
    session.__enter__()
    _RUNTIME.setdefault("_exclusive_writer_contexts", []).append(session)
    return store


def _close_exclusive_writer_stores() -> None:
    contexts = list(_RUNTIME.pop("_exclusive_writer_contexts", []))
    for session in reversed(contexts):
        session.__exit__(None, None, None)


def _serialize_index_writer(*, blocking: bool):
    """Wrap a full or targeted flow in one table-level writer session."""
    def decorate(fn):
        @wraps(fn)
        def locked(config_path: str = "config.yaml", *args, **kwargs):
            config = load_config(config_path)
            index_root = Path(config["index_root"])
            table_name = config.get("lancedb", {}).get("table", "chunks")
            with index_write_lock(
                index_root,
                table_name,
                blocking=blocking,
            ):
                _RUNTIME.clear()
                config_token = _LOCKED_INDEX_CONFIG.set(config)
                try:
                    result = fn(config_path, *args, **kwargs)
                    store = _RUNTIME.get("store")
                    doc_id_store = _RUNTIME.get("doc_id_store")
                    if store is not None and doc_id_store is not None:
                        queue_cfg = config.get("index_queue", {})
                        _drain_index_requests(
                            config,
                            IndexRequestQueue(index_root),
                            table_name,
                            store,
                            doc_id_store,
                            limit=queue_cfg.get("full_drain_limit", 1_000),
                        )
                    return result
                finally:
                    try:
                        _close_exclusive_writer_stores()
                    finally:
                        _LOCKED_INDEX_CONFIG.reset(config_token)

        return locked

    return decorate


@flow(name="index_vault_flow")
@_serialize_index_writer(blocking=True)
def index_vault_flow(
    config_path: str = "config.yaml",
    source_name: str | None = None,
) -> None:
    """Scan vault, diff with store, process new/updated docs, delete removed, log stats."""
    _RUNTIME.clear()
    import time
    logger = get_run_logger()
    _initialize_run_progress()
    enrichment_telemetry.reset()
    config = _LOCKED_INDEX_CONFIG.get() or load_config(config_path)
    memory_observer = MemoryObserver.from_config(config, logger)
    _RUNTIME["memory_observer"] = memory_observer
    memory_observer.sample("phase_start", phase="initialize")
    # Load-bearing: the full indexing flow runs as a separate subprocess
    # (spawned via `python -c` in _file_index_update_impl, or run_index.py),
    # so it needs its own tracing setup. No-op when tracing is disabled or
    # when this process already set it up (e.g. in-process flow runs).
    setup_tracing(config, "indexer")
    # Same reason, same subprocess caveat: bound this run's Lance caches so the
    # run cannot push the shared memory cgroup over its limit (#1157).
    lance_session.configure_from_config(config)
    index_root = Path(config["index_root"])
    _RUNTIME["index_root"] = index_root
    _write_heartbeat(index_root)  # mark the run alive before the (possibly slow) scan
    chunk_cfg = config.get("chunking", {})

    # --- Build components from config (stored in _RUNTIME for tasks) ---
    table_name = config.get("lancedb", {}).get("table", "chunks")
    store = _activate_exclusive_writer_store(
        open_store_with_recovery(
            index_root,
            table_name,
            logger_obj=logger,
            auto_recover=True,
        )
    )
    store.set_memory_observer(memory_observer)

    # Persistent document ID registry
    doc_id_store = DocIDStore(Path(index_root) / "doc_registry.db")

    embed_provider = build_embed_provider(config)

    splitter = SentenceSplitter(
        chunk_size=chunk_cfg.get("max_chars", 1800),
        chunk_overlap=chunk_cfg.get("overlap", 200),
    )

    # OCR provider (may be None if disabled or provider="none")
    ocr_provider = build_ocr_provider(config)
    if ocr_provider:
        ocr_cfg = config.get("ocr", {})
        extract_name = ocr_cfg.get("extract", {}).get("provider", ocr_cfg.get("provider", "none"))
        describe_name = ocr_cfg.get("describe", {}).get("provider", ocr_cfg.get("provider", "none"))
        if extract_name == describe_name:
            logger.info("OCR enabled: %s", extract_name)
        else:
            logger.info("OCR enabled: extract=%s, describe=%s", extract_name, describe_name)
    else:
        logger.info("OCR disabled (set ocr.enabled=true in config to enable)")

    media_provider = build_media_provider(config)
    if media_provider:
        media_cfg = config.get("media", {})
        logger.info(
            "Media extraction enabled: audio=%s video=%s",
            media_cfg.get("audio_models") or media_cfg.get("audio_model", "openai/whisper-1"),
            media_cfg.get("video_model", DEFAULT_VIDEO_MODEL),
        )
    else:
        logger.info("Media extraction disabled (set media.enabled=true in config to enable)")

    # --- Build Sources from config (always has a 'sources' key via Task 3 shim) ---
    from sources import build_source

    sources_cfg = config.get("sources", [])
    if not sources_cfg:
        raise ValueError("No sources configured. Set 'sources:' or legacy 'documents_root:' in config.yaml")
    if source_name is not None:
        source_name = str(source_name).strip()
        source_names = [str(s.get("name") or "").strip() for s in sources_cfg if isinstance(s, dict)]
        if source_name not in source_names:
            raise ValueError(f"Unknown source_name {source_name!r}. Valid sources: {source_names}")
        sources_cfg = [
            s for s in sources_cfg
            if isinstance(s, dict) and str(s.get("name") or "").strip() == source_name
        ]
        logger.info("Source-scoped indexing enabled: %s", source_name)

    pdf_cfg_for_sources = config.get("pdf", {})
    all_sources = [
        build_source(s, registry=doc_id_store, pdf_config=pdf_cfg_for_sources)
        for s in sources_cfg
    ]

    # Inject OCR provider into filesystem sources that support it
    for src in all_sources:
        if hasattr(src, "set_ocr_provider"):
            src.set_ocr_provider(ocr_provider)
        if hasattr(src, "set_media_provider"):
            src.set_media_provider(media_provider)

    # Semantic splitter (optional — for large sections that need topic-boundary detection)
    semantic_cfg = chunk_cfg.get("semantic", {})
    semantic_splitter = None
    semantic_threshold = 0
    if semantic_cfg.get("enabled", False):
        try:
            from llama_index.core.node_parser import SemanticSplitterNodeParser

            # Build dedicated embed provider for semantic chunking (defaults to main provider)
            from providers.embed.semantic_adapter import SemanticEmbeddingAdapter

            sem_provider = semantic_cfg.get("provider")
            if sem_provider == "ollama":
                from providers.embed.ollama_embed import OllamaEmbedProvider

                sem_embed_provider = OllamaEmbedProvider(
                    base_url=semantic_cfg.get("base_url", "http://localhost:11434"),
                    model_name=semantic_cfg.get("model", "qwen3-embedding:0.6b"),
                )
                semantic_embed = SemanticEmbeddingAdapter(sem_embed_provider)
            else:
                semantic_embed = SemanticEmbeddingAdapter(embed_provider)

            semantic_splitter = SemanticSplitterNodeParser(
                buffer_size=semantic_cfg.get("buffer_size", 1),
                breakpoint_percentile_threshold=semantic_cfg.get("breakpoint_percentile", 95),
                embed_model=semantic_embed,
            )
            semantic_threshold = semantic_cfg.get(
                "threshold", chunk_cfg.get("max_chars", 1800) * 2
            )
            logger.info(
                "Semantic chunking enabled (model=%s, threshold=%d chars)",
                semantic_embed.model_name, semantic_threshold,
            )
        except Exception as exc:
            logger.warning("Failed to load semantic chunking model, falling back to SentenceSplitter: %s", exc)
            _RUNTIME.setdefault("_warnings", []).append(f"semantic_chunking_failed: {exc}")

    # Taxonomy store (optional — provides controlled vocabulary for enrichment)
    taxonomy_store = None
    try:
        from core.taxonomy import load_taxonomy_store, sync_folder_taxonomy_from_sources
        t_tax_load = time.perf_counter()
        taxonomy_store = load_taxonomy_store(config)
        tax_load_s = time.perf_counter() - t_tax_load
        t_tax_sync = time.perf_counter()
        sync_stats = sync_folder_taxonomy_from_sources(taxonomy_store, all_sources)
        doc_type_stats = sync_doc_type_taxonomy(taxonomy_store)
        tax_sync_s = time.perf_counter() - t_tax_sync
        tax_count = taxonomy_store.count()
        if tax_count > 0:
            logger.info(
                "Taxonomy store loaded (%d entries) load=%.2fs sync=%.2fs",
                tax_count,
                tax_load_s,
                tax_sync_s,
            )
            # Always log sync_stats — a silent added=0 no-op hid a 40s/run cost (#2913).
            logger.info(
                "Taxonomy folder sync added=%d existing=%d discovered=%d sources=%d skipped=%d",
                sync_stats.get("added", 0),
                sync_stats.get("existing", 0),
                sync_stats.get("discovered", 0),
                sync_stats.get("sources", 0),
                sync_stats.get("skipped", 0),
            )
            if doc_type_stats.get("added", 0) or doc_type_stats.get("existing", 0):
                logger.info(
                    "Taxonomy doc_type sync added=%d existing=%d discovered=%d",
                    doc_type_stats.get("added", 0),
                    doc_type_stats.get("existing", 0),
                    doc_type_stats.get("discovered", 0),
                )
        else:
            taxonomy_store = None
            logger.info("Taxonomy store empty, skipping taxonomy-guided enrichment")
    except Exception as exc:
        logger.info("Taxonomy store not available: %s", exc)

    # LLM enrichment (optional — extracts summary, entities, topics from each doc)
    llm_generator = None
    enrichment_cfg = config.get("enrichment", {})
    if enrichment_cfg.get("enabled", False):
        try:
            from providers.llm import build_llm_provider
            llm_generator = build_llm_provider(config)
            if llm_generator:
                logger.info(
                    "LLM enrichment enabled (model=%s)",
                    enrichment_cfg.get("model", "qwen3:14b-udq6"),
                )
        except Exception as exc:
            logger.warning("Failed to load LLM enrichment model: %s", exc)

    _RUNTIME["store"] = store
    _RUNTIME["doc_id_store"] = doc_id_store
    _RUNTIME["embed_provider"] = embed_provider
    _RUNTIME["splitter"] = splitter
    _RUNTIME["semantic_splitter"] = semantic_splitter
    _RUNTIME["semantic_threshold"] = semantic_threshold
    _RUNTIME["ocr_provider"] = ocr_provider
    _RUNTIME["media_provider"] = media_provider
    _RUNTIME["llm_generator"] = llm_generator
    _RUNTIME["taxonomy_store"] = taxonomy_store
    _RUNTIME["taxonomy_usage"] = TaxonomyUsageAccumulator() if taxonomy_store is not None else None
    _RUNTIME["config"] = config
    _RUNTIME["sources_by_name"] = {s.name: s for s in all_sources}
    memory_observer.sample("phase_finish", phase="initialize")

    # --- Migration: first run with existing LanceDB data but empty registry ---
    # If the registry is empty but the store has data, the old doc_ids were paths.
    # Wipe the LanceDB table to force full re-index with new persistent IDs.
    if doc_id_store.count() == 0:
        existing_doc_ids = store.list_doc_ids()
        if existing_doc_ids and source_name:
            logger.warning(
                "Skipping global registry-empty migration during source-scoped index for %s",
                source_name,
            )
        elif existing_doc_ids:
            # SAFETY: an empty registry beside a populated table usually means a
            # LOST registry (botched restore, disk issue), not the legacy
            # path-id migration this branch was built for. Dropping the table
            # would destroy every doc. Refuse for a non-trivial table unless
            # explicitly opted in.
            safety_cfg = config.get("safety", {})
            wipe_cap = safety_cfg.get("registry_wipe_max_docs", 100)
            if len(existing_doc_ids) > wipe_cap and not safety_cfg.get(
                "allow_registry_empty_wipe", False
            ):
                logger.error(
                    "Registry empty but table has %d docs (> %d) — REFUSING auto-wipe. "
                    "This is likely a lost registry, not a legacy migration. "
                    "The registry will rebuild from this scan's registrations; no data dropped. "
                    "Set safety.allow_registry_empty_wipe=true to force a full rebuild.",
                    len(existing_doc_ids), wipe_cap,
                )
                _RUNTIME.setdefault("_warnings", []).append(
                    f"registry_empty_wipe_blocked:{len(existing_doc_ids)}"
                )
            else:
                logger.info(
                    "Migration: registry empty but store has %d docs — wiping table for re-index",
                    len(existing_doc_ids),
                )
                import lancedb as _ldb
                try:
                    db = _ldb.connect(str(index_root))
                    db.drop_table(table_name)
                except Exception as exc:
                    logger.warning("Failed to drop table during migration: %s", exc)
                store = _activate_exclusive_writer_store(
                    LanceDBStore(index_root, table_name)
                )
                store.set_memory_observer(memory_observer)
                _RUNTIME["store"] = store

    # --- Run pipeline ---
    t0 = time.perf_counter()

    # Multi-source scan: iterate over all configured sources, namespace doc_ids.
    # Re-stamps the heartbeat as it goes so a long scan doesn't false-503 /health.
    memory_observer.sample("phase_start", phase="scan_diff")
    all_records, source_records_by_ns_doc_id, failed_scan_sources = (
        _scan_and_register_sources(
            all_sources, doc_id_store, index_root, logger=logger
        )
    )
    if failed_scan_sources:
        if len(failed_scan_sources) == len(all_sources):
            # Nothing was scanned, so nothing can be concluded: a run that
            # reported itself partial here would claim a coverage it never had.
            raise RuntimeError(
                "Every configured source failed to scan "
                f"({', '.join(failed_scan_sources)}) — aborting the run"
            )
        logger.error(
            "Partial index run: %d of %d sources failed to scan (%s) — their "
            "documents, registry rows and degraded entries are left untouched",
            len(failed_scan_sources), len(all_sources),
            ", ".join(failed_scan_sources),
        )
        for failed_source in failed_scan_sources:
            _RUNTIME.setdefault("_warnings", []).append(
                f"source_scan_failed:{failed_source}"
            )
    _RUNTIME["source_records_by_ns_doc_id"] = source_records_by_ns_doc_id
    scanned = all_records
    communication_context_provider = build_context_provider_from_records(
        scanned,
        source_records_by_ns_doc_id,
        config.get("communication_context", {}),
    )
    _RUNTIME["communication_context_provider"] = communication_context_provider
    _RUNTIME["degraded_lock"] = threading.Lock()
    _RUNTIME["provider_unavailable"] = set()
    _RUNTIME["degraded_now"] = {}
    _RUNTIME["degraded_clean"] = set()
    _RUNTIME["skip_now"] = {}
    _RUNTIME["skip_clean"] = set()
    repaired_sidecar_doc_ids = _repair_communication_sidecars(
        scanned,
        source_records_by_ns_doc_id,
        communication_context_provider,
        logger=logger,
    )

    stored_mtimes = store.list_doc_mtimes()
    active_table_has_docs = bool(stored_mtimes)
    stored_change_hashes = store.list_doc_change_hashes()
    if source_name:
        source_prefix = f"{source_name}::"
        stored_mtimes = {
            doc_id: mtime
            for doc_id, mtime in stored_mtimes.items()
            if str(doc_id).startswith(source_prefix)
        }
        stored_change_hashes = {
            doc_id: h
            for doc_id, h in stored_change_hashes.items()
            if str(doc_id).startswith(source_prefix)
        }
    to_add_or_update, to_delete = diff_index_task(
        scanned, stored_mtimes, stored_change_hashes
    )
    degraded_ledger = _load_degraded_ledger(index_root)
    unresolved_ledger = _load_degraded_unresolved(index_root)
    to_add_or_update, degraded_ledger, degraded_report = _reconcile_degraded_docs(
        scanned,
        to_add_or_update,
        degraded_ledger,
        scanned_sources={s.name for s in all_sources} - set(failed_scan_sources),
        full_scan=source_name is None,
        failed_sources=failed_scan_sources,
        is_retired=doc_id_store.is_retired,
    )
    if degraded_report["total"]:
        if degraded_report["requeued"]:
            logger.info(
                "Re-queued %d degraded docs for self-heal",
                len(degraded_report["requeued"]),
            )
        if degraded_report["unresolved"]:
            logger.warning(
                "%d degraded entries unresolvable against a successful scan "
                "(escalate after %d runs): %s",
                len(degraded_report["unresolved"]),
                _DEGRADED_MAX_UNRESOLVED_RUNS,
                degraded_report["unresolved"],
            )
        if degraded_report["terminal"]:
            # Persist the escalation BEFORE dropping the entries from the
            # active ledger: a crash between the two writes duplicates an
            # entry (the next run re-converges it) instead of losing it.
            candidate = {**unresolved_ledger, "docs": {
                **unresolved_ledger["docs"], **degraded_report["terminal"],
            }}
            if _save_degraded_unresolved(index_root, candidate):
                unresolved_ledger = candidate
                logger.error(
                    "%d degraded entries stuck unresolved for %d runs — escalated "
                    "to %s and removed from the retry ledger: %s",
                    len(degraded_report["terminal"]),
                    _DEGRADED_MAX_UNRESOLVED_RUNS,
                    _degraded_unresolved_path(index_root).name,
                    sorted(degraded_report["terminal"]),
                )
            else:
                # The terminal ledger did not land. Keep the entries in the
                # active ledger rather than dropping them from both files —
                # the next run re-ages and re-escalates them.
                degraded_ledger["docs"].update(degraded_report["terminal"])
                logger.error(
                    "%d degraded entries could not be escalated to %s — kept in "
                    "the retry ledger for the next run",
                    len(degraded_report["terminal"]),
                    _degraded_unresolved_path(index_root).name,
                )
        if degraded_report["capped"]:
            _RUNTIME.setdefault("_warnings", []).append(
                f"degraded_capped:{len(degraded_report['capped'])}"
            )
        # The end-of-run merge re-loads the ledger from disk, so the ageing
        # and escalation above have to land now to survive this run.
        if degraded_report["unresolved"] or degraded_report["retired"]:
            _save_degraded_ledger(index_root, degraded_ledger)
    # The terminal cap is a standing state: nothing an indexer run does can
    # change it, so it is an ERROR when it appears, changes or clears (and a
    # daily digest) — not on all ~116 runs of a day. The counts stay on every
    # run's `Degraded ledger:` summary and in index_metadata warnings (#2101).
    _report_terminal_cap(logger, index_root, degraded_report, degraded_ledger)
    # Disposition legacy terminal residue using the same registry evidence as
    # active entries. A live scan wins over stale retirement history.
    scanned_ids = {str(r.get("doc_id", "")) for r in scanned + to_add_or_update}
    retired_terminal = {
        doc_id for doc_id in unresolved_ledger["docs"]
        if doc_id not in scanned_ids and doc_id_store.is_retired(doc_id)
        and str(doc_id).split("::", 1)[0] not in failed_scan_sources
        and (source_name is None or str(doc_id).split("::", 1)[0] == source_name)
    }
    if retired_terminal:
        candidate = {**unresolved_ledger, "docs": {
            doc_id: entry for doc_id, entry in unresolved_ledger["docs"].items()
            if doc_id not in retired_terminal
        }}
        if _save_degraded_unresolved(index_root, candidate):
            unresolved_ledger = candidate
            logger.info("Cleared %d registry-retired terminal degraded entries: %s",
                        len(retired_terminal), sorted(retired_terminal))
    terminal_count = len(unresolved_ledger["docs"])
    oldest_days = max(
        (max(0.0, time.time() - float(entry["escalated_at"])) / 86400
         for entry in unresolved_ledger["docs"].values()), default=0.0,
    )
    logger.info(
        "Degraded ledger: %d entries — %d re-queued, %d already queued, "
        "%d capped, %d awaiting backoff, %d source not scanned, "
        "%d registry-retired, %d unresolved (%d terminal, oldest %.1fd)",
        degraded_report["total"], len(degraded_report["requeued"]),
        len(degraded_report["already_queued"]), len(degraded_report["capped"]),
        len(degraded_report["backoff"]), len(degraded_report["source_not_scanned"]),
        len(degraded_report["retired"]), len(degraded_report["unresolved"]),
        terminal_count, oldest_days,
    )
    if terminal_count:
        _RUNTIME.setdefault("_warnings", []).append(f"degraded_unresolved:{terminal_count}")
    # Drop docs already decided 'do not index' (duplicate/oversized/corrupt)
    # whose file is unchanged — stops the reprocess-every-run loop — and claim
    # the bounded retries this run hands out.
    to_add_or_update, skip_stats = _apply_skip_ledger(index_root, to_add_or_update)
    if skip_stats["entries"]:
        # due/restamped make the protection observable: a healthy run excludes
        # nearly the whole ledger and only a thin slice comes due (#0480).
        logger.info(
            "Skip ledger: %d entries, %d excluded, %d due this run, %d retries restamped",
            skip_stats["entries"],
            skip_stats["excluded"],
            skip_stats["due"],
            skip_stats["restamped"],
        )
    scan_skips = [
        record for record in to_add_or_update if record.get("skip_reason")
    ]
    _persist_scan_skips(index_root, scan_skips, logger)
    if scan_skips:
        scan_skip_ids = {record["doc_id"] for record in scan_skips}
        to_add_or_update = [
            record
            for record in to_add_or_update
            if record["doc_id"] not in scan_skip_ids
        ]
    full_processing_doc_ids = {
        str(record.get("doc_id", "")) for record in to_add_or_update
    }
    pending_context_refresh = _load_context_refresh_pending(index_root)
    context_refresh_doc_ids = _context_refresh_candidates(
        repaired=repaired_sidecar_doc_ids,
        pending=pending_context_refresh,
        stored_doc_ids=set(stored_mtimes),
        full_processing_doc_ids=full_processing_doc_ids,
    )
    stored_doc_count = len(stored_mtimes)
    changed_doc_count = len(to_add_or_update) + len(to_delete)
    memory_observer.sample("phase_finish", phase="scan_diff")

    active_store = store
    safety_cfg = config.get("safety", {})
    # Shadow rebuild is explicit-only — never auto-inferred from diff size. A
    # source-scoped run also never shadow-rebuilds (its shadow holds one source;
    # promoting it would drop the others).
    using_shadow_rebuild = source_name is None and _should_use_shadow_rebuild(
        force_full_rebuild=bool(safety_cfg.get("force_full_rebuild", False)),
        stored_doc_count=stored_doc_count,
    )
    if using_shadow_rebuild and failed_scan_sources:
        # Promoting a shadow replaces the whole corpus, so building one from a
        # scan that missed a source would delete that source wholesale — the
        # same mass deletion the per-source guards below exist to prevent. Fall
        # back to an in-place update and let the operator re-run the rebuild
        # once every source is reachable (#2020).
        logger.error(
            "Skipping shadow rebuild: %s did not scan this run, so the shadow "
            "would not hold the full corpus — updating in place instead",
            ", ".join(failed_scan_sources),
        )
        _RUNTIME.setdefault("_warnings", []).append("shadow_rebuild_skipped_partial_scan")
        using_shadow_rebuild = False

    # SAFETY: block mass deletion from an anomalous (partial/empty) scan, PER
    # SOURCE. to_delete is everything stored-but-not-scanned. If one source
    # momentarily returns far fewer rows than indexed (postgres down/timeout,
    # partial result, DB mid-migration), its docs balloon into to_delete and
    # would be deleted, then fully re-enriched next run. A global ratio misses
    # this — a source that is half-missing can still be under the whole-corpus
    # threshold — so guard each source against ITS OWN stored count.
    max_delete_ratio = safety_cfg.get("max_delete_ratio", 0.5)
    min_docs_for_ratio = safety_cfg.get("delete_ratio_min_docs", 20)
    stored_by_source: Counter = Counter(
        str(d).split("::", 1)[0] for d in stored_mtimes
    )
    deletes_by_source: dict[str, list[str]] = {}
    for d in to_delete:
        deletes_by_source.setdefault(str(d).split("::", 1)[0], []).append(d)
    kept_deletes: list[str] = []
    for src_name, dels in deletes_by_source.items():
        src_stored = stored_by_source.get(src_name, 0)
        if src_name in failed_scan_sources:
            # Its scan raised, so "stored but not scanned" says nothing about
            # this source at all. The ratio guard below cannot cover this: a
            # source with fewer than min_docs_for_ratio stored docs would have
            # every one of them deleted and re-enriched next run (#2020).
            logger.error(
                "SKIPPING %d deletions for source '%s' — its scan failed this "
                "run, so its documents are kept untouched",
                len(dels), src_name,
            )
        elif src_stored >= min_docs_for_ratio and len(dels) > src_stored * max_delete_ratio:
            logger.error(
                "ABORTING %d deletions for source '%s' (> %.0f%% of %d stored) — "
                "scan likely partial (source unreachable?). Those docs kept. "
                "Set safety.max_delete_ratio higher for a genuine bulk delete.",
                len(dels), src_name, max_delete_ratio * 100, src_stored,
            )
            _RUNTIME.setdefault("_warnings", []).append(
                f"mass_delete_blocked:{src_name}:{len(dels)}/{src_stored}"
            )
        else:
            kept_deletes.extend(dels)
    to_delete = kept_deletes

    docs_to_process = to_add_or_update
    docs_to_delete = to_delete
    storage_insert_doc_ids = {
        str(doc["doc_id"])
        for doc in docs_to_process
        if str(doc["doc_id"]) not in stored_mtimes
    }
    shadow_table_name = f"{table_name}__shadow"
    if using_shadow_rebuild:
        logger.info(
            "Large rebuild detected; using shadow table (stored=%d changed=%d scanned=%d)",
            stored_doc_count,
            changed_doc_count,
            len(scanned),
        )
        store = _activate_exclusive_writer_store(
            LanceDBStore(index_root, shadow_table_name)
        )
        store.set_memory_observer(memory_observer)
        store.reset_table()
        _RUNTIME["store"] = store
        docs_to_process = [
            record for record in scanned if not record.get("skip_reason")
        ]
        docs_to_delete = []
        storage_insert_doc_ids = {str(doc["doc_id"]) for doc in docs_to_process}
        context_refresh_doc_ids = set()

    _RUNTIME["storage_insert_doc_ids"] = storage_insert_doc_ids
    _update_run_progress(
        phase="process",
        queued=len(docs_to_process),
        processed=0,
        skipped=0,
    )
    _write_heartbeat(index_root)

    # Reclaim superseded Lance versions before document processing creates its
    # own resident state, but only for an existing active table — fresh/shadow
    # tables do not exist yet. The daily full-table compaction is deliberately
    # NOT part of this: it forks a second full-memory worker, which is safe only
    # in the idle window between runs (#1254, compact_index_if_idle).
    if docs_to_process and active_table_has_docs and not using_shadow_rebuild:
        memory_observer.sample("phase_start", phase="pre_index_maintenance")
        _write_heartbeat(index_root)
        try:
            store.prepare_indexing_maintenance()
        finally:
            _write_heartbeat(index_root)
            memory_observer.sample("phase_finish", phase="pre_index_maintenance")

    communication_cfg = config.get("communication_context", {})
    _RUNTIME["context_refresh_deferred"] = set()
    context_refresh_changed, context_refresh_failed = (
        _refresh_repaired_sidecar_docs(
            scanned,
            source_records_by_ns_doc_id,
            context_refresh_doc_ids,
            store,
            embed_provider,
            max_time_window_minutes=communication_cfg.get(
                "max_time_window_minutes", 15
            ),
            budget_seconds=float(
                communication_cfg.get(
                    "refresh_budget_seconds", _CONTEXT_REFRESH_BUDGET_SECONDS
                )
            ),
            logger=logger,
        )
        if context_refresh_doc_ids
        else (0, 0)
    )
    # A source-scoped run only sees its own docs; keep the other sources' pending.
    still_pending = set(_RUNTIME["context_refresh_deferred"])
    if source_name:
        still_pending |= {
            doc_id
            for doc_id in pending_context_refresh
            if not doc_id.startswith(f"{source_name}::")
        }
    if still_pending != pending_context_refresh:
        _save_context_refresh_pending(index_root, still_pending)
    if context_refresh_changed or context_refresh_failed:
        logger.info(
            "Attachment context-only refresh changed=%d failed=%d",
            context_refresh_changed,
            context_refresh_failed,
        )

    concurrency = int(enrichment_cfg.get("concurrency", 1) or 1)
    if concurrency > 1:
        logger.info("Processing %d docs with concurrency=%d", len(docs_to_process), concurrency)
    memory_observer.sample("phase_start", phase="process", doc_count=len(docs_to_process))
    queue_cfg = config.get("index_queue", {})
    failed_docs = _process_docs(
        docs_to_process,
        concurrency=concurrency,
        # A shadow rebuild writes into a table that only exists if the whole
        # rebuild succeeds, so a request served into it would be lost — and its
        # queue row already completed — whenever promotion is withheld. Those
        # runs keep the old behaviour and serve the queue once, on promotion.
        checkpoint=(
            None
            if using_shadow_rebuild
            else lambda: _service_index_queue(config, table_name)
        ),
        checkpoint_every=int(queue_cfg.get("sweep_service_every_docs", 16)),
    )
    memory_observer.sample(
        "phase_finish",
        phase="process",
        doc_count=len(docs_to_process),
        failed_count=len(failed_docs),
    )

    _log_failed_docs(failed_docs, set(_RUNTIME.get("degraded_now", {})), logger)

    _flush_taxonomy_usage(taxonomy_store, _RUNTIME.get("taxonomy_usage"), logger)

    # Processing done — the per-doc heartbeat stops here, but finalization
    # (deletes, FTS rebuild, shadow promote, count reads) is another long,
    # heartbeat-free window. Stamp across its boundaries so a big finalize
    # doesn't false-503 /health as a freeze (#0127).
    memory_observer.sample("phase_start", phase="finalize")
    _update_run_progress(phase="finalize")
    _write_heartbeat(index_root)

    if docs_to_delete:
        delete_docs_task(docs_to_delete)

    # Clean up deleted doc IDs from the persistent registry
    if to_delete:
        for did in to_delete:
            try:
                doc_id_store.delete(did)
            except Exception:
                pass

    # The loop above only reaps docs that were in the store. Rows for docs
    # that vanished before ever being indexed (skip-ledgered, degraded-capped,
    # duplicates, deleted DB objects) would otherwise haunt the registry — and
    # deep health — forever (#0382). Their ledger entries are cleared through
    # the same clean-sets the merges below already consume.
    reaped_ids, blocked_reaps = _reap_vanished_registry_rows(
        doc_id_store,
        {str(r["doc_id"]) for r in scanned},
        set(stored_mtimes),
        filesystem_source_roots(config),
        source_scope=source_name,
        failed_sources=failed_scan_sources,
        max_delete_ratio=max_delete_ratio,
        min_docs_for_ratio=min_docs_for_ratio,
        logger=logger,
    )
    for src_name, (orphan_count, row_count) in sorted(blocked_reaps.items()):
        logger.error(
            "ABORTING registry reap of %d/%d rows for source '%s' — "
            "scan likely partial (source unreachable?)",
            orphan_count, row_count, src_name,
        )
        _RUNTIME.setdefault("_warnings", []).append(
            f"mass_registry_reap_blocked:{src_name}:{orphan_count}/{row_count}"
        )
    if reaped_ids:
        logger.info(
            "Reaped %d registry rows whose source objects vanished", len(reaped_ids)
        )
        _RUNTIME.setdefault("degraded_clean", set()).update(reaped_ids)
        _RUNTIME.setdefault("skip_clean", set()).update(reaped_ids)

    # ANN index on the vector column, ahead of the FTS step so that step's
    # optimize_indices() merge covers it too. Without it every vector search is
    # a brute-force scan of the whole fp32 column (~1.9 GB transient per query
    # at 88k rows), and concurrent searches took the container to its memory
    # cgroup ceiling 20 times on 2026-09-06. Creation is a one-time build
    # (~30-45 s on that table); every later run is a no-op here plus the
    # incremental merge below. Failure degrades to the flat scan and is
    # reported, never fails the run — the FTS step's contract.
    try:
        if store.ensure_vector_index(**vector_index_settings_from_config(config)):
            logger.info("Vector index built for table %r", store.table_name)
    except Exception as exc:
        logger.error("Vector index update failed: %s", exc)
        _RUNTIME.setdefault("_warnings", []).append(f"vector_index_failed: {exc}")

    # Keep the native FTS index current after data changes. The Lance-native
    # index updates incrementally — ensure_fts_index() creates it if missing
    # and otherwise merges new rows via optimize() once the unindexed tail is
    # due; no full rebuild and no rebuild window where keyword search degrades.
    # Self-heal: if the index is unusable, fall back to a full rebuild.
    should_update_fts = bool(
        docs_to_process or docs_to_delete or context_refresh_changed
    )
    needs_full_rebuild = False
    if not should_update_fts and not store.fts_available():
        logger.info("FTS index unavailable after no-op diff — rebuilding FTS index")
        should_update_fts = True
        needs_full_rebuild = True
    if not should_update_fts:
        # Rows the single-document path wrote since the last merge sit in an
        # unindexed tail that every vector query flat-scans. A no-op diff
        # would skip the merge and let that tail grow sweep after sweep, so
        # run the incremental step (optimize_indices covers every index) once
        # the tail is due — the same rule the store's merge applies.
        vector_tail = int(store.vector_index_stats().get("unindexed_rows") or 0)
        if index_merge_due(vector_tail):
            logger.info(
                "Vector index has %d unindexed rows after a no-op diff — merging index deltas",
                vector_tail,
            )
            should_update_fts = True

    fts_rebuild_ok = True
    if should_update_fts:
        try:
            if needs_full_rebuild:
                logger.info("Rebuilding FTS index...")
                store.rebuild_fts_index()
            else:
                try:
                    store.ensure_fts_index()
                except Exception as exc:
                    # A corrupt inverted index fails the incremental merge
                    # deterministically, so retrying next run can never succeed
                    # — rebuild from scratch in the same run instead.
                    logger.error(
                        "Incremental FTS update failed: %s — falling back to full rebuild",
                        exc,
                    )
                    _RUNTIME.setdefault("_warnings", []).append(
                        f"fts_incremental_update_failed: {exc}"
                    )
                    store.rebuild_fts_index()
        except Exception as exc:
            fts_rebuild_ok = False
            logger.error("FTS index update failed: %s", exc)
            _RUNTIME.setdefault("_warnings", []).append(f"fts_rebuild_failed: {exc}")

    if using_shadow_rebuild:
        if failed_docs:
            logger.error(
                "Shadow rebuild had %d failed docs; keeping active table in place",
                len(failed_docs),
            )
            _RUNTIME.setdefault("_warnings", []).append("shadow_rebuild_incomplete")
            store = active_store
        elif not fts_rebuild_ok:
            logger.error("Shadow rebuild FTS step failed; keeping active table in place")
            _RUNTIME.setdefault("_warnings", []).append("shadow_rebuild_not_promoted")
            store = active_store
        else:
            active_store.promote_table(shadow_table_name)
            store = active_store
        _RUNTIME["store"] = store

    _write_heartbeat(index_root)  # FTS/promote done — still progressing, not frozen

    run_seconds = time.perf_counter() - t0
    index_stats_task(_run_progress_snapshot(), len(to_delete), run_seconds)

    # Read final counts — auto-recover if table is corrupt
    try:
        doc_count = len(store.list_doc_ids())
        chunk_count = store.count_chunks()
    except Exception as exc:
        logger.error("Post-index read failed (possible corruption): %s", exc)
        _RUNTIME.setdefault("_warnings", []).append(f"corruption_detected: {exc}")
        recovered_store = _recover_corrupt_table(index_root, table_name, logger)
        if recovered_store:
            store = _activate_exclusive_writer_store(recovered_store)
            store.set_memory_observer(memory_observer)
            _RUNTIME["store"] = store
            try:
                store.rebuild_fts_index()
            except Exception as fts_exc:
                logger.warning("FTS rebuild after recovery failed: %s", fts_exc)
            doc_count = len(store.list_doc_ids())
            chunk_count = store.count_chunks()
            _RUNTIME.setdefault("_warnings", []).append("auto_recovery_succeeded")
        else:
            logger.error("Auto-recovery failed — manual intervention needed")
            raise

    degraded_now = _RUNTIME.get("degraded_now", {})
    clean_now = _RUNTIME.get("degraded_clean", set())
    if degraded_now or clean_now:
        degraded_change_keys = {
            str(doc["doc_id"]): _change_key(doc)
            for doc in docs_to_process
            if str(doc["doc_id"]) in degraded_now
        }
        updated_ledger = _merge_degraded_ledger(
            _load_degraded_ledger(index_root),
            degraded_now,
            clean_now,
            change_keys=degraded_change_keys,
        )
        _save_degraded_ledger(index_root, updated_ledger)
        blocked_upstream = {
            doc_id
            for doc_id in degraded_now
            if any(
                str(reason).endswith(_BLOCKED_UPSTREAM_REASON_SUFFIX)
                for reason in updated_ledger["docs"].get(doc_id, {}).get("reasons", [])
            )
        }
        self_healable = set(degraded_now) - blocked_upstream
        if self_healable:
            logger.warning(
                "%d docs indexed with degradations (will self-heal next run): %s",
                len(self_healable), sorted(self_healable)[:10],
            )
        if blocked_upstream:
            parked = {
                doc_id
                for doc_id in blocked_upstream
                if int(updated_ledger["docs"][doc_id].get("blocked_attempts", 0))
                >= _DEGRADED_MAX_BLOCKED_ATTEMPTS
            }
            logger.error(
                "%d docs blocked on unchanged upstream provider-error artifacts; "
                "%d parked at terminal cap, source replacement required: %s",
                len(blocked_upstream),
                len(parked),
                sorted(blocked_upstream)[:10],
            )
            _RUNTIME.setdefault("_warnings", []).append(
                f"blocked_upstream_docs:{len(blocked_upstream)}"
            )

    # An outage inside a run must be visible in the run summary, not only by
    # grepping per-doc WARNINGs — these docs were NOT re-indexed this run.
    provider_unavailable = _RUNTIME.get("provider_unavailable", set())
    if provider_unavailable:
        logger.warning(
            "provider_unavailable_docs=%d — kept their previous index entry "
            "(provider unreachable, will self-heal next run): %s",
            len(provider_unavailable), sorted(provider_unavailable)[:10],
        )
        _RUNTIME.setdefault("_warnings", []).append(
            f"provider_unavailable_docs:{len(provider_unavailable)}"
        )

    skip_now = _RUNTIME.get("skip_now", {})
    skip_clean = _RUNTIME.get("skip_clean", set())
    if skip_now or skip_clean:
        updated_skip = _merge_skip_ledger(
            _load_skip_ledger(index_root), skip_now, skip_clean
        )
        _save_skip_ledger(index_root, updated_skip)
        if skip_now:
            # One summary line instead of a warning per doc (the per-doc
            # "No text extracted" flood was ~1350 lines/run — see #0107).
            # Reasons like "duplicate_of:<id>" aggregate on their prefix.
            reason_counts = Counter(
                reason.split(":", 1)[0]
                for info in skip_now.values()
                for reason in info.get("reasons", [])
            )
            logger.info(
                "%d docs added to skip ledger (excluded while unchanged, "
                "retry in %d-%dh): %s",
                len(skip_now),
                _SKIP_RETRY_SECONDS // 3600,
                2 * _SKIP_RETRY_SECONDS // 3600,
                dict(reason_counts),
            )

    enrichment_stats = _enrichment_run_telemetry(len(degraded_now))
    _log_enrichment_telemetry(logger, enrichment_stats)

    indexed_incomplete = _RUNTIME.get("indexed_incomplete") or set()
    if indexed_incomplete:
        logger.warning(
            "%d docs indexed without their primary content "
            "(searchable but content-free, not enriched): %s",
            len(indexed_incomplete), sorted(indexed_incomplete)[:10],
        )

    write_index_metadata_task(
        index_root, doc_count, chunk_count,
        failed_docs or None,
        _RUNTIME.get("_warnings") or None,
        enrichment=enrichment_stats,

        docs_indexed_incomplete=len(indexed_incomplete),
    )
    memory_observer.sample("phase_finish", phase="finalize")
    progress = _run_progress_snapshot()
    # Permanent actionable skips are a standing condition too — the same set
    # (#1066's corrupt docs) warned byte-identically on 116 of 116 runs — so
    # they follow the terminal cap's rule: announce transitions, not runs.
    actionable_skips = actionable_skip_docs(_load_skip_ledger(index_root))
    skip_announcement = standing_conditions.announce(
        index_root, _STANDING_ACTIONABLE_SKIPS, actionable_skips
    )
    if skip_announcement.cleared:
        logger.info("Permanent actionable skips cleared: none remain")
    _log_run_completion(
        logger,
        run_id=str(progress.get("run_id", "unmanaged")),
        queued=int(progress.get("queued") or 0),
        processed=int(progress.get("processed") or 0),
        skipped=int(progress.get("skipped") or 0),
        indexed_docs=int(progress.get("indexed_docs") or 0),
        indexed_chunks=int(progress.get("indexed_chunks") or 0),
        elapsed_seconds=run_seconds,
        actionable_skips=actionable_skips if skip_announcement.announce else None,
        failed_sources=failed_scan_sources,
    )
    _update_run_progress(phase="completed")
    _write_heartbeat(index_root)
    logger.info(f"index_vault_flow finished in {run_seconds:.1f}s")


# ---------------------------------------------------------------------------
# Targeted single-document indexing (TICKET-6)
#
# index_vault_flow() scans a whole source. For freshly-deposited attachments
# we need to OCR/describe + embed + upsert ONE file within seconds, without a
# full-source scan. These helpers reuse the exact scan/doc_id, diff, and
# process_doc_task path, so behavior matches the full flow per document.
# ---------------------------------------------------------------------------

def _find_source_config(config: dict, source_name: str) -> dict:
    for s in config.get("sources", []):
        if isinstance(s, dict) and str(s.get("name") or "").strip() == source_name:
            return s
    valid = [str(s.get("name") or "").strip() for s in config.get("sources", []) if isinstance(s, dict)]
    raise ValueError(f"Unknown source_name {source_name!r}. Valid sources: {valid}")


def _target_to_rel_path(target: str, root: Path, doc_id_store: DocIDStore) -> str | None:
    """Resolve an index target (abs path, rel_path, or namespaced doc_id) to a
    source-relative path."""
    t = str(target).strip()
    if not t:
        return None
    if "::" in t:  # namespaced doc_id, e.g. "documents::00abc"
        return doc_id_store.lookup_path(t.split("::", 1)[1])
    p = Path(t)
    if p.is_absolute():
        try:
            return str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
        except ValueError:
            return None
    return t.replace("\\", "/")


def _find_alias_variant(abs_path: Path) -> Path | None:
    """Find an @id@-alias-injected sibling of a clean path.

    A full scan renames `report.pdf` -> `report@001Hk@.pdf`; callers that only
    know the clean name still need to locate the file. Returns the single match,
    or None if absent/ambiguous.
    """
    from glob import escape as glob_escape

    parent = abs_path.parent
    if not parent.is_dir():
        return None
    clean_name = _strip_id_from_filename(abs_path.name)
    stem = Path(clean_name).stem
    suffix = Path(clean_name).suffix
    if not stem:
        return None
    matches = sorted(parent.glob(f"{glob_escape(stem)}@*@{glob_escape(suffix)}"))
    return matches[0] if len(matches) == 1 else None


def _normalize_index_request_target(
    config: dict,
    source_name: str,
    target: str,
) -> str:
    """Canonicalize every filesystem alias before it becomes a queue key."""
    src_cfg = _find_source_config(config, source_name)
    if src_cfg.get("type", "filesystem") != "filesystem":
        raise ValueError(f"source {source_name!r} is not a filesystem source")

    raw_target = str(target).strip()
    if not raw_target:
        raise ValueError("target must not be empty")
    if "::" in raw_target:
        return raw_target

    root = Path(src_cfg["root"]).resolve()
    candidate = Path(raw_target)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        rel_path = candidate.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"target {raw_target!r} is outside source {source_name!r}"
        ) from exc

    if not candidate.is_file():
        alias = _find_alias_variant(candidate)
        if alias is not None:
            rel_path = alias.resolve().relative_to(root)
    return rel_path.as_posix()


def _scan_selects(src_cfg: dict, rel_path: str) -> bool:
    """Whether the source's full scan selects ``rel_path`` (exclude wins)."""
    from sources.filesystem import scan_patterns

    include, exclude = scan_patterns(src_cfg.get("scan", {}))
    return not _matches_any(rel_path, exclude) and _matches_any(rel_path, include)


def _not_indexable_answer(rel_path: str, reason: str, source_name: str) -> dict:
    return {
        "status": "not_indexable",
        "reason": reason,
        "rel_path": rel_path,
        "source_name": source_name,
    }


def _skip_verdict_answer(
    record: dict, skip_reasons: Sequence[str], source_name: str
) -> dict | None:
    """The terminal answer for a document whose skip is a verdict on its bytes.

    ``content_terminal_skip_reasons`` owns which skips mean "while unchanged
    this document will not produce an index row" (no text extracted,
    unreadable, quarantined, ...). Such a document gets no document.indexed
    callback, so the requester must hear ``not_indexable`` rather than
    ``indexed`` or a retryable ``skipped`` (#4603). A dedupe skip is not a
    verdict (the canonical carries the content and the callback): None.
    """
    terminal = content_terminal_skip_reasons({"reasons": list(skip_reasons)})
    if not terminal:
        return None
    return {
        **_not_indexable_answer(record["rel_path"], terminal[0], source_name),
        "doc_id": record["doc_id"],
    }


def resolve_single_record(
    config: dict, source_name: str, target: str, doc_id_store: DocIDStore
) -> dict | None:
    """Resolve one filesystem target to an indexable record dict.

    Reuses scan_filesystem_records for doc_id assignment so the deposit-owned
    (no_rename) ID-alias convention name@<5char>@.ext is honored identically to
    the full flow. Returns None if the file is missing. An existing file the
    source's scan does not select (include/exclude, matched exactly as the full
    scan matches them) resolves to ``{"rel_path", "not_indexable"}`` with no
    doc_id: a terminal answer, so a caller never waits on or retries a file
    that will never be indexed.
    """
    from glob import escape as glob_escape
    from sources.filesystem import scan_patterns

    src_cfg = _find_source_config(config, source_name)
    if src_cfg.get("type", "filesystem") != "filesystem":
        raise ValueError(f"source {source_name!r} is not a filesystem source")

    root = Path(src_cfg["root"])
    rel_path = _target_to_rel_path(target, root, doc_id_store)
    if not rel_path:
        return None
    abs_path = root / rel_path
    if not abs_path.is_file():
        # The caller may know only the clean pre-rename path while a prior full
        # scan renamed the file to inject its @id@ alias (sources without
        # no_rename). Fall back to the doc-organizer alias convention.
        aliased = _find_alias_variant(abs_path)
        if aliased is None:
            return None
        abs_path = aliased
        rel_path = abs_path.relative_to(root).as_posix()

    scan_cfg = src_cfg.get("scan", {})
    _, exclude = scan_patterns(scan_cfg)
    # Respect the source's supported file types — don't index a deposit the
    # full scan would never pick up.
    if not _scan_selects(src_cfg, rel_path):
        return {"rel_path": rel_path, "not_indexable": "outside_scan"}

    records = scan_filesystem_records(
        root,
        [glob_escape(rel_path)],
        exclude,
        doc_id_store=doc_id_store,
        logger=_get_logger(),
        no_rename_prefixes=scan_cfg.get("no_rename", []),
    )
    if not records:
        return None
    r = records[0]
    ns_doc_id = f"{source_name}::{r['doc_id']}"
    doc_id_store.register(ns_doc_id, r["rel_path"], source_name=source_name)
    return {
        "doc_id": ns_doc_id,
        "rel_path": r["rel_path"],
        "abs_path": r["abs_path"],
        "mtime": r["mtime"],
        "size": r["size"],
        "ext": r["ext"],
        "source_type": canonical_source_type(r["ext"]),
        "source_name": source_name,
        "change_hash": r.get("change_hash", ""),
        **({"skip_reason": r["skip_reason"]} if r.get("skip_reason") else {}),
    }


def _targeted_communication_context_provider(
    store,
    source_record,
    communication_config: dict,
):
    """Build bounded same-channel context from already-indexed messages."""
    fallback = SidecarContextProvider(
        max_time_window_minutes=communication_config.get(
            "max_time_window_minutes", 15
        )
    )
    if communication_config.get("enabled") is False:
        return fallback, False

    metadata = getattr(source_record, "metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    origin_source = str(
        metadata.get("origin_source") or metadata.get("source") or ""
    ).strip()
    channel_id = str(
        metadata.get("source_channel_id") or metadata.get("channel_id") or ""
    ).strip()
    if not origin_source or not channel_id or not metadata.get("sidecar_path"):
        return fallback, False

    try:
        rows = store.list_communication_context_rows(
            origin_source=origin_source,
            channel_id=channel_id,
        )
    except Exception as exc:
        _get_logger().warning(
            "Targeted communication context lookup failed for %s/%s: %s",
            origin_source,
            channel_id,
            exc,
        )
        return fallback, False
    if not rows:
        return fallback, False

    from types import SimpleNamespace

    records: list[dict[str, str]] = []
    source_records: dict[str, object] = {}
    for row in rows:
        row_metadata = row.get("metadata")
        row_metadata = (
            dict(row_metadata) if isinstance(row_metadata, dict) else {}
        )
        doc_id = str(row.get("doc_id") or "")
        if not doc_id or doc_id in source_records:
            continue
        row_metadata["_text"] = str(
            row_metadata.get("message_body")
            or row_metadata.get("snippet")
            or ""
        )
        records.append(
            {
                "doc_id": doc_id,
                "source_name": str(row_metadata.get("source_name") or ""),
                "source_type": "pg_message",
            }
        )
        source_records[doc_id] = SimpleNamespace(metadata=row_metadata)

    provider = build_context_provider_from_records(
        records,
        source_records,
        communication_config,
    )
    return (provider, True) if provider is not None else (fallback, False)


def _build_single_doc_runtime(
    config: dict, store, doc_id_store: DocIDStore, source_name: str, record: dict
) -> None:
    """Populate _RUNTIME for one document, mirroring index_vault_flow's setup
    (same providers, same Source.extract path, same sidecar context)."""
    from sources import build_source
    from sources.base import SourceRecord
    from sources.filesystem import _communication_sidecar_metadata

    chunk_cfg = config.get("chunking", {})
    memory_observer = MemoryObserver.from_config(config, _get_logger())
    store.set_memory_observer(memory_observer)
    embed_provider = build_embed_provider(config)
    ocr_provider = build_ocr_provider(config)
    media_provider = build_media_provider(config)
    splitter = SentenceSplitter(
        chunk_size=chunk_cfg.get("max_chars", 1800),
        chunk_overlap=chunk_cfg.get("overlap", 200),
    )

    src_cfg = _find_source_config(config, source_name)
    src = build_source(src_cfg, registry=doc_id_store, pdf_config=config.get("pdf", {}))
    if hasattr(src, "set_ocr_provider"):
        src.set_ocr_provider(ocr_provider)
    if hasattr(src, "set_media_provider"):
        src.set_media_provider(media_provider)

    abs_path = Path(record["abs_path"])
    metadata = {
        "ext": record["ext"],
        "abs_path": record["abs_path"],
        "rel_path": record["rel_path"],
    }
    try:
        metadata.update(_communication_sidecar_metadata(abs_path))
    except Exception:  # sidecar is best-effort context only
        pass
    source_record = SourceRecord(
        doc_id=record["doc_id"].split("::", 1)[1],
        source_type=record["source_type"],
        natural_key=record["rel_path"],
        mtime=record["mtime"],
        size=record["size"],
        metadata=metadata,
    )
    communication_config = config.get("communication_context", {})
    communication_context_provider, repair_context = (
        _targeted_communication_context_provider(
            store,
            source_record,
            communication_config,
        )
    )

    llm_generator = None
    if config.get("enrichment", {}).get("enabled"):
        try:
            from providers.llm import build_llm_provider

            llm_generator = build_llm_provider(config)
        except Exception:
            llm_generator = None

    exclusive_contexts = _RUNTIME.get("_exclusive_writer_contexts", [])
    # Keep the sweep's write-seam counters across the rebuild. Mid-sweep queue
    # service (#2692) indexes through this path; dropping run_progress made
    # _record_index_write a no-op for every served document while Inserted/
    # Upserted lines still landed in the log.
    run_progress = _RUNTIME.get("run_progress")
    run_progress_lock = _RUNTIME.get("run_progress_lock")
    indexed_incomplete = _RUNTIME.get("indexed_incomplete")
    degraded_lock = _RUNTIME.get("degraded_lock")
    _RUNTIME.clear()
    restored: dict[str, Any] = {
        "_exclusive_writer_contexts": exclusive_contexts,
        "store": store,
        # Same key the full flow sets, so the freshness watermark is stamped
        # from whichever path indexed the document (#1625).
        "index_root": Path(config["index_root"]),
        "memory_observer": memory_observer,
        "doc_id_store": doc_id_store,
        "embed_provider": embed_provider,
        "splitter": splitter,
        "semantic_splitter": None,
        "semantic_threshold": 0,
        "ocr_provider": ocr_provider,
        "media_provider": media_provider,
        "llm_generator": llm_generator,
        "taxonomy_store": None,
        "config": config,
        "sources_by_name": {src.name: src},
        "source_records_by_ns_doc_id": {record["doc_id"]: source_record},
        "communication_context_provider": communication_context_provider,
    }
    if isinstance(run_progress, dict) and run_progress_lock is not None:
        restored["run_progress"] = run_progress
        restored["run_progress_lock"] = run_progress_lock
    if isinstance(indexed_incomplete, set):
        restored["indexed_incomplete"] = indexed_incomplete
        restored["degraded_lock"] = degraded_lock
    _RUNTIME.update(restored)
    if repair_context:
        _repair_communication_sidecars(
            [record],
            {record["doc_id"]: source_record},
            communication_context_provider,
            logger=_get_logger(),
        )


def _update_index_metadata_after_single_doc(index_root: str | Path, store) -> None:
    """Refresh index_metadata.json after a targeted single-doc index.

    Serving processes cache their LanceDB handle and reopen it only when this
    file's (mtime, size) signature changes (mcp_server._get_deps). Without
    this write, a single-doc index stays invisible to file_search & co. until
    the next full sweep — breaking the "searchable within seconds" contract
    (TICKET-6). A file-based signal is required because the indexing call may
    run in a different process (REST api_server) than the serving MCP server.

    Merge-update, never overwrite: failure/warning fields from the last full
    sweep feed /health (fts_rebuild_failed) and file_status, so they must be
    preserved. Only the live doc/chunk counts and a single-doc timestamp are
    refreshed.
    """
    import json
    from datetime import datetime, timezone

    path = Path(index_root) / "index_metadata.json"
    meta: dict = {}
    try:
        existing = json.loads(path.read_text())
        if isinstance(existing, dict):
            meta = existing
    except (OSError, ValueError):
        meta = {}
    try:
        doc_count = len(store.list_doc_ids())
        chunk_count = int(store.count_chunks())
    except Exception as exc:  # noqa: BLE001 — counts are informational; the mtime bump is the contract
        _get_logger().warning("single-doc metadata count refresh failed: %s", exc)
    else:
        meta["doc_count"] = doc_count
        meta["chunk_count"] = chunk_count
    meta["last_doc_indexed_at"] = datetime.now(timezone.utc).isoformat()
    # PID-salted tmp name remains defense in depth for administrative callers
    # that update metadata outside the table writer session.
    tmp_path = Path(f"{path}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(meta, indent=2))
    tmp_path.replace(path)  # atomic: readers never see a partial file


def _record_single_doc_outcome(index_root: Path, doc: dict) -> None:
    """Persist one targeted-index run's degradation/skip outcome to the ledgers.

    The full flow accumulates outcomes across all workers and merges once at
    the end of the run; the targeted path (REST per-attachment, MCP
    file_index_document) processes exactly one doc, so it merges immediately.
    Without this, every note_degradation()/note_skip() from extraction was
    dropped on this path — an image indexed as a metadata-only stub during a
    vision outage looked clean: no ledger entry, no retry, no backfill (#0264).
    Classification mirrors _run_one: skips win over degradations; a clean
    index drops the doc from both ledgers.
    """
    reasons = collect_degradations()
    skips = collect_skips()
    doc_id = doc["doc_id"]
    if skips:
        skip_ledger = _merge_skip_ledger(
            _load_skip_ledger(index_root),
            {doc_id: _skip_ledger_entry(doc, skips)},
            set(),
        )
        _save_skip_ledger(index_root, skip_ledger)
        degraded = _load_degraded_ledger(index_root)
        if doc_id in degraded.get("docs", {}):
            _save_degraded_ledger(
                index_root, _merge_degraded_ledger(degraded, {}, {doc_id})
            )
    elif reasons:
        degraded = _merge_degraded_ledger(
            _load_degraded_ledger(index_root),
            {doc_id: reasons},
            set(),
            change_keys={doc_id: _change_key(doc)},
        )
        _save_degraded_ledger(index_root, degraded)
        skip_ledger = _load_skip_ledger(index_root)
        if doc_id in skip_ledger.get("docs", {}):
            _save_skip_ledger(
                index_root, _merge_skip_ledger(skip_ledger, {}, {doc_id})
            )
    else:
        # Indexed cleanly — drop any stale entry, rewriting only ledger files
        # that actually held one (the common clean path stays write-free).
        degraded = _load_degraded_ledger(index_root)
        if doc_id in degraded.get("docs", {}):
            _save_degraded_ledger(
                index_root, _merge_degraded_ledger(degraded, {}, {doc_id})
            )
        skip_ledger = _load_skip_ledger(index_root)
        if doc_id in skip_ledger.get("docs", {}):
            _save_skip_ledger(
                index_root, _merge_skip_ledger(skip_ledger, {}, {doc_id})
            )


def _index_document_unlocked(
    config: dict,
    request: IndexRequest,
    store,
    doc_id_store: DocIDStore,
) -> dict:
    """Process one queued request while the caller owns the table session."""
    index_root = Path(config["index_root"])
    index_root.mkdir(parents=True, exist_ok=True)
    record = resolve_single_record(
        config,
        request.source_name,
        request.target,
        doc_id_store,
    )
    if record is None:
        return {
            "status": "error",
            "reason": "not_found",
            "target": request.target,
            "source_name": request.source_name,
        }

    if record.get("not_indexable"):
        return _not_indexable_answer(
            record["rel_path"], record["not_indexable"], request.source_name
        )

    if record.get("skip_reason"):
        admitted, _ = _apply_skip_ledger(index_root, [record])
        if admitted:
            _persist_scan_skips(index_root, admitted, _get_logger())
        return {
            "status": "skipped",
            "reason": record["skip_reason"],
            "doc_id": record["doc_id"],
            "rel_path": record["rel_path"],
        }

    if not request.force:
        admitted, _ = _apply_skip_ledger(index_root, [record])
        if not admitted:
            entry = _load_skip_ledger(index_root).get("docs", {}).get(
                str(record["doc_id"]), {}
            )
            reasons = entry.get("reasons", []) if isinstance(entry, dict) else []
            verdict = _skip_verdict_answer(record, reasons, request.source_name)
            if verdict is not None:
                return verdict
            return {
                "status": "skipped",
                "reason": reasons[0] if reasons else "skip_ledger",
                "doc_id": record["doc_id"],
                "rel_path": record["rel_path"],
            }
        to_process, _ = diff_index_task.fn(
            [record], store.list_doc_mtimes(), store.list_doc_change_hashes()
        )
        if not to_process:
            return {
                "status": "skipped",
                "reason": "unchanged",
                "doc_id": record["doc_id"],
                "rel_path": record["rel_path"],
            }

    _build_single_doc_runtime(
        config,
        store,
        doc_id_store,
        request.source_name,
        record,
    )
    begin_degradation_capture()
    process_doc_task.fn(record)
    _record_single_doc_outcome(index_root, record)
    # Signal serving processes to reopen their cached store handle so the doc
    # is searchable immediately. FTS visibility still awaits the next sweep.
    _update_index_metadata_after_single_doc(index_root, store)
    verdict = _skip_verdict_answer(record, collect_skips(), request.source_name)
    if verdict is not None:
        return verdict
    return {
        "status": "indexed",
        "doc_id": record["doc_id"],
        "rel_path": record["rel_path"],
    }


def _drain_index_requests(
    config: dict,
    queue: IndexRequestQueue,
    table_name: str,
    store,
    doc_id_store: DocIDStore,
    *,
    limit: int,
    prioritize: tuple[str, str] | None = None,
    on_progress: Callable[[], Any] | None = None,
) -> dict[tuple[str, str], dict]:
    """Process one bounded queue snapshot without retrying failures in-place."""
    results: dict[tuple[str, str], dict] = {}
    for request in queue.pending(
        table_name,
        limit=max(1, int(limit)),
        prioritize=prioritize,
    ):
        key = (request.source_name, request.target)
        try:
            result = _index_document_unlocked(
                config,
                request,
                store,
                doc_id_store,
            )
        except Exception as exc:  # retained for a later session
            queue.fail(request, str(exc))
            _get_logger().exception(
                "Queued targeted index failed for %s:%s",
                request.source_name,
                request.target,
            )
            results[key] = {
                "status": "queued",
                "reason": "retry_pending",
                "source_name": request.source_name,
                "target": request.target,
                "revision": request.revision,
            }
            if on_progress is not None:
                on_progress()
            continue

        if result.get("status") == "error" and result.get("reason") != "not_found":
            queue.fail(request, str(result))
            results[key] = {
                "status": "queued",
                "reason": "retry_pending",
                "source_name": request.source_name,
                "target": request.target,
                "revision": request.revision,
            }
            if on_progress is not None:
                on_progress()
            continue
        queue.complete(request)
        results[key] = result
        if result.get("status") == "not_indexable":
            _announce_not_indexable(
                config, {"source_name": request.source_name, **result}, doc_id_store
            )
        if on_progress is not None:
            on_progress()
    return results


def _service_index_queue(config: dict, table_name: str) -> int:
    """Serve pending targeted requests from inside a long full sweep.

    The sweep holds the table writer lock for its whole run, so every other
    servicing path is locked out for as long as it lasts: the scheduled
    ``drain_index_queue`` is non-blocking and can only report ``writer_busy``,
    and the post-run drain in ``_serialize_index_writer`` runs after the last
    document. On 2026-08-26 that left 19 newer requests at ``attempts=0`` — the
    oldest queued 5h28m — while 2,201 historical documents completed inside the
    same window (#1625). The lock holder is the only thing that *can* serve
    them, so it does, between document batches.

    Deliberately the same ``_drain_index_requests`` the targeted and scheduled
    paths use: dedupe, the skip ledger, degraded backoff and transient
    retry/defer stay identical, and a request served here is bounded by
    ``index_queue.sweep_service_limit`` so the sweep keeps advancing too.

    Called with no sweep worker in flight. ``_index_document_unlocked`` rebuilds
    _RUNTIME for its one document, so the sweep's own runtime is saved and
    restored around it, and a failure here is logged rather than allowed to
    sink a run that may be hours old.
    """
    store = _RUNTIME.get("store")
    doc_id_store = _RUNTIME.get("doc_id_store")
    index_root = _RUNTIME.get("index_root")
    if store is None or doc_id_store is None or index_root is None:
        return 0
    _RUNTIME.setdefault("indexed_incomplete", set())
    saved_runtime = dict(_RUNTIME)
    served_doc_ids: set[str] = set()
    try:
        queue = IndexRequestQueue(index_root)
        if not queue.pending(table_name, limit=1):
            return 0
        results = _drain_index_requests(
            config,
            queue,
            table_name,
            store,
            doc_id_store,
            limit=int(config.get("index_queue", {}).get("sweep_service_limit", 16)),
            # Targeted work can take minutes per document. Without a stamp
            # between requests, a healthy batch can exceed the 30-minute
            # freeze threshold and make /health report a false stall (#1876).
            on_progress=lambda: _write_heartbeat(index_root),
        )
        served_doc_ids = {
            str(result["doc_id"])
            for result in results.values()
            # Both outcomes settle the doc for this run; a not_indexable one
            # processed again by the sweep would re-pay its extraction.
            if result.get("status") in ("indexed", "not_indexable")
            and result.get("doc_id")
        }
    except Exception:
        _get_logger().exception("Serving queued index requests mid-sweep failed")
        return 0
    finally:
        _RUNTIME.clear()
        _RUNTIME.update(saved_runtime)
        if served_doc_ids:
            _RUNTIME.setdefault("sweep_served_doc_ids", set()).update(served_doc_ids)
            storage_insert_doc_ids = _RUNTIME.get("storage_insert_doc_ids")
            if storage_insert_doc_ids is not None:
                storage_insert_doc_ids.difference_update(served_doc_ids)
    if results:
        _get_logger().info(
            "Served %d queued index request(s) during the sweep", len(results)
        )
        # Fold served attempts into the same queued/processed accounting the
        # scan lane uses. Write counts already landed via the preserved
        # run_progress object inside _build_single_doc_runtime (#2692).
        progress = _RUNTIME.get("run_progress")
        if isinstance(progress, dict) and progress.get("queued") is not None:
            _update_run_progress(queued=int(progress["queued"]) + len(results))
            for result in results.values():
                skip_reasons: tuple[str, ...] = ()
                if result.get("status") in ("skipped", "not_indexable") and result.get(
                    "reason"
                ):
                    skip_reasons = (str(result["reason"]),)
                _advance_run_progress(skip_reasons=skip_reasons)
    return len(results)


def compact_index_if_idle(config_path: str = "config.yaml") -> dict:
    """Run the day's Lance data compaction, but only between index runs.

    Compaction forks a second full-memory Python worker into the container's
    memory cgroup. Inline in a live index run it doubled peak memory and drove
    that cgroup to its ceiling on 2026-08-14 and 2026-08-19; the kernel killed
    the fattest task in the cgroup — the long-lived server, not the worker — the
    container restarted, and the run in flight was lost with it, 51 of 55 queued
    documents on 08-19 (#1254).

    The idle window is exactly "no writer holds the table", which the write lock
    every index run already takes answers authoritatively across processes. Held
    non-blocking, so a busy table defers the compaction to the next tick instead
    of queueing a fork behind the run. Cheap when there is nothing to do: the
    cadence marker is read before any table handle is opened.
    """
    from datetime import date

    config = load_config(config_path)
    index_root = Path(config["index_root"])
    table_name = config.get("lancedb", {}).get("table", "chunks")
    logger = _get_logger()
    today = date.today()
    if not compaction_is_due(index_root, table_name, today):
        return {"status": "not_due"}

    try:
        with index_write_lock(index_root, table_name, blocking=False):
            store = open_store_with_recovery(
                index_root,
                table_name,
                logger_obj=logger,
                auto_recover=True,
            )
            with store.exclusive_writer_session():
                compacted = store.compact_data_files_if_due(today)
        return {"status": "compacted" if compacted else "not_due"}
    except IndexWriteLockBusy:
        logger.info(
            "Daily Lance compaction deferred: an index writer holds table %r; "
            "retrying in the next idle window",
            table_name,
        )
        return {"status": "writer_busy"}


def maintain_index_if_idle(config_path: str = "config.yaml") -> dict:
    """Run cheap Lance maintenance only while no index writer owns the table."""
    from datetime import date

    config = load_config(config_path)
    index_root = Path(config["index_root"])
    table_name = config.get("lancedb", {}).get("table", "chunks")
    logger = _get_logger()
    try:
        with index_write_lock(index_root, table_name, blocking=False):
            store = open_store_with_recovery(
                index_root,
                table_name,
                logger_obj=logger,
                auto_recover=True,
            )
            with store.exclusive_writer_session():
                store._finish_index_maintenance(store._vs.table, date.today())
        # The finalizer best-effort skips later work after tag failure, so this
        # reports only that maintenance was attempted, not guaranteed complete.
        return {"status": "attempted"}
    except IndexWriteLockBusy:
        logger.info(
            "Lance maintenance deferred: an index writer holds table %r; "
            "retrying in the next idle window",
            table_name,
        )
        return {"status": "writer_busy"}


def drain_index_queue(config_path: str = "config.yaml", *, limit: int | None = None) -> dict:
    """Drain pending targeted index requests WITHOUT enqueueing a new one.

    The in-process scheduler calls this on a short interval so the durable queue
    keeps moving even when no fresh request or sweep happens to take the write
    lock (the original bug: a force-index sat 10+ minutes). Non-blocking on the
    lock — if a writer already holds it, that holder is itself draining, so we
    report busy and try again next tick. Cheap when idle: a one-row pending peek
    avoids taking the lock at all when the queue is empty.
    """
    config = load_config(config_path)
    index_root = Path(config["index_root"])
    table_name = config.get("lancedb", {}).get("table", "chunks")
    queue = IndexRequestQueue(index_root)
    if not queue.pending(table_name, limit=1):
        return {"status": "empty", "drained": 0}
    queue_cfg = config.get("index_queue", {})
    drain_limit = int(limit) if limit is not None else int(
        queue_cfg.get("scheduled_drain_limit", 64)
    )
    try:
        session = index_write_lock(index_root, table_name, blocking=False)
        with session:
            store = open_store_with_recovery(
                index_root,
                table_name,
                logger_obj=_get_logger(),
                auto_recover=True,
            )
            doc_id_store = DocIDStore(index_root / "doc_registry.db")
            with store.exclusive_writer_session():
                results = _drain_index_requests(
                    config,
                    queue,
                    table_name,
                    store,
                    doc_id_store,
                    limit=drain_limit,
                )
        return {"status": "drained", "drained": len(results)}
    except IndexWriteLockBusy:
        return {"status": "writer_busy", "drained": 0}


def drain_hook_outbox(config_path: str = "config.yaml", *, limit: int | None = None) -> dict[str, int]:
    """Drain durable hook deliveries without changing index-request state."""
    config = load_config(config_path)
    event_hooks = config.get("event_hooks") or {}
    drain_limit = int(limit) if limit is not None else int(
        event_hooks.get("scheduled_drain_limit", 64)
    )
    return drain_due(HookOutbox(config["index_root"]), limit=drain_limit)


def index_document_flow(
    config_path: str = "config.yaml",
    target: str = "",
    source_name: str = "documents",
    force: bool = False,
) -> dict:
    """Durably accept and, when possible, index one target under a table session."""
    config = load_config(config_path)
    index_root = Path(config["index_root"])
    table_name = config.get("lancedb", {}).get("table", "chunks")
    target = _normalize_index_request_target(config, source_name, target)
    if "::" not in target:
        # Scan selection is a pure read of config and disk, so an existing
        # file outside the scan gets its terminal answer now, not a "queued"
        # that only resolves after a running sweep releases the writer lock.
        src_cfg = _find_source_config(config, source_name)
        if (Path(src_cfg["root"]) / target).is_file() and not _scan_selects(src_cfg, target):
            return _not_indexable_answer(target, "outside_scan", source_name)
    queue = IndexRequestQueue(index_root)
    request = queue.enqueue(
        table_name,
        source_name,
        target,
        force=force,
    )
    queued_result = {
        "status": "queued",
        "reason": "index_write_in_progress",
        "source_name": request.source_name,
        "target": request.target,
        "revision": request.revision,
    }

    try:
        session = index_write_lock(index_root, table_name, blocking=False)
        with session:
            store = open_store_with_recovery(
                index_root,
                table_name,
                logger_obj=_get_logger(),
                auto_recover=True,
            )
            doc_id_store = DocIDStore(index_root / "doc_registry.db")
            queue_cfg = config.get("index_queue", {})
            with store.exclusive_writer_session():
                results = _drain_index_requests(
                    config,
                    queue,
                    table_name,
                    store,
                    doc_id_store,
                    limit=queue_cfg.get("targeted_drain_limit", 16),
                    prioritize=(request.source_name, request.target),
                )
    except IndexWriteLockBusy:
        return queued_result

    return results.get((request.source_name, request.target), queued_result)
