"""REST API for document upload and download.

Separate from MCP server — mounted alongside it in server.py.
Requires the same API_KEY auth when set.
"""

import json
import logging
import sqlite3
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from core import access_keys

logger = logging.getLogger(__name__)

# Max upload size: 100 MB
_MAX_UPLOAD_BYTES = 100 * 1024 * 1024

_ALLOWED_EXTENSIONS = {
    ".md", ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".heic", ".heif", ".tif", ".tiff",
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".aiff", ".amr", ".awb",
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp", ".3g2", ".bin",
    ".docx", ".doc", ".pptx", ".rtf", ".epub",
    ".html", ".htm", ".csv", ".txt", ".xlsx", ".xls",
}

_DEFAULT_LIST_LIMIT = 200


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _api_error(code: str, message: str, status_code: int = 400) -> JSONResponse:
    """Build a structured JSON error response."""
    return JSONResponse({"error": True, "code": code, "message": message}, status_code=status_code)


def _safe_subpath(base: Path, user_input: str) -> Path | None:
    """Resolve a user-provided relative path safely under base.

    Returns the resolved Path if safe, or None if it escapes base.
    """
    candidate = (base / user_input).resolve()
    try:
        candidate.relative_to(base.resolve())
        return candidate
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _read_origin_and_sidecar(form) -> tuple[dict | None, dict | None] | JSONResponse:
    """Optional acceptance fields: who deposits the file, and its attachment metadata.

        origin_system, origin_ref: the depositing system and its own record id
            (both or neither).
        sidecar: JSON object, the communication attachment metadata.
    """
    system, ref = form.get("origin_system"), form.get("origin_ref")
    if (system is None) != (ref is None):
        return _api_error("invalid_origin", "origin_system and origin_ref go together")
    if system is not None and not (isinstance(system, str) and isinstance(ref, str)):
        return _api_error("invalid_origin", "origin_system and origin_ref must be text")
    origin = {"system": system, "ref": ref} if system is not None else None
    raw = form.get("sidecar")
    if raw is None:
        return origin, None
    if not isinstance(raw, str):
        return _api_error("invalid_sidecar", "sidecar must be a JSON text field")
    try:
        sidecar = json.loads(raw)
    except ValueError:
        return _api_error("invalid_sidecar", "sidecar is not JSON")
    return origin, sidecar


async def _read_upload(request: Request, *, deposit: bool = False) -> tuple[Path, str, bytes] | JSONResponse:
    """Upload a file to documents_root.

    Multipart form data:
        file: The file to upload (required).
        directory: Subdirectory within documents_root (optional, default: root).
    """
    docs_root: Path = request.app.state.documents_root

    # Early size rejection via Content-Length header
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > _MAX_UPLOAD_BYTES:
        return _api_error("file_too_large", f"File exceeds {_MAX_UPLOAD_BYTES // (1024*1024)} MB limit", 413)

    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type:
        return _api_error("invalid_request", "Expected multipart/form-data")

    form = await request.form()
    file = form.get("file")
    if file is None:
        return _api_error("missing_file", "No file field in upload")

    filename = file.filename
    if not filename:
        return _api_error("missing_filename", "File has no filename")

    # Validate extension. A depositing system hands over what it was sent: the
    # file is kept whatever its type, and the indexer skips what it cannot read.
    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS and not (deposit and form.get("origin_system")):
        return _api_error("invalid_file_type", f"File type '{ext}' not allowed. Allowed: {sorted(_ALLOWED_EXTENSIONS)}")

    # Sanitize filename — prevent path traversal
    safe_name = Path(filename).name
    if not safe_name or safe_name.startswith("."):
        return _api_error("invalid_filename", "Invalid filename")

    # Resolve target directory safely
    directory = form.get("directory", "")
    if isinstance(directory, str) and directory.strip():
        target_dir = _safe_subpath(docs_root, directory.strip().strip("/"))
        if target_dir is None:
            return _api_error("invalid_directory", "Directory escapes documents root")
    else:
        target_dir = docs_root

    # Read file with size enforcement
    content = await file.read()
    if len(content) > _MAX_UPLOAD_BYTES:
        return _api_error("file_too_large", f"File exceeds {_MAX_UPLOAD_BYTES // (1024*1024)} MB limit", 413)
    if len(content) == 0:
        return _api_error("empty_file", "Uploaded file is empty")

    request.state.upload_form = form
    return target_dir, safe_name, content


async def upload(request: Request) -> JSONResponse:
    """Legacy path-based upload; use /documents/accept for identity-first acceptance."""
    parts = await _read_upload(request)
    if isinstance(parts, JSONResponse):
        return parts
    target_dir, safe_name, content = parts
    docs_root = request.app.state.documents_root
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name

    target_path.write_bytes(content)

    rel_path = str(target_path.relative_to(docs_root)).replace("\\", "/")
    logger.info("Uploaded: %s (%d bytes)", rel_path, len(content))

    # "doc_id" is a deprecated alias of "rel_path": this value has always been a
    # documents_root-relative path, never an index doc id (DocIDStore mints those
    # and flow_index_vault namespaces them per source, e.g. "documents::00001").
    # Kept so existing clients keep working; scheduled for removal in #1232.
    return JSONResponse(
        {"uploaded": True, "rel_path": rel_path, "doc_id": rel_path, "size": len(content)},
        status_code=201,
    )


async def accept_document(request: Request) -> JSONResponse:
    """Accept/register bytes and queue indexing without running the pipeline."""
    index_root = request.app.state.index_root
    if index_root is None:
        return _api_error("acceptance_unavailable", "Persistent identity registry is not configured", 503)
    parts = await _read_upload(request, deposit=True)
    if isinstance(parts, JSONResponse):
        return parts
    extras = _read_origin_and_sidecar(request.state.upload_form)
    if isinstance(extras, JSONResponse):
        return extras
    origin, sidecar = extras
    from starlette.concurrency import run_in_threadpool
    from document_acceptance import AcceptanceConflict, DocumentAcceptance, InvalidAcceptance
    from doc_id_store import DocIDStore

    def accept():
        index_root.mkdir(parents=True, exist_ok=True)
        registry = DocIDStore(index_root / "doc_registry.db")
        try:
            return DocumentAcceptance(
                request.app.state.documents_root, registry,
                source_name=request.app.state.source_name,
                table_name=request.app.state.table_name,
                identity_roots=request.app.state.identity_roots,
            ).accept(
                *parts, idempotency_key=request.headers.get("idempotency-key"),
                origin=origin, sidecar=sidecar,
            )
        finally:
            registry.close()
    try:
        receipt = await run_in_threadpool(accept)
    except InvalidAcceptance as exc:
        return _api_error("invalid_acceptance", str(exc))
    except AcceptanceConflict as exc:
        return _api_error("acceptance_conflict", str(exc), 409)
    except (OSError, RuntimeError, sqlite3.Error):
        logger.exception("Document acceptance interrupted; retry with the same Idempotency-Key")
        return _api_error("acceptance_interrupted", "Retry with the same Idempotency-Key", 503)
    return JSONResponse(receipt, status_code=201)


async def accepted_receipt(request: Request) -> JSONResponse:
    """The receipt of a completed acceptance, by its ``Idempotency-Key`` header.

    For a depositor that lost the answer: 200 with the receipt and
    ``current_rel_path`` (where the document is now, null once it is gone),
    404 when nothing was accepted under the key.
    """
    index_root = request.app.state.index_root
    if index_root is None:
        return _api_error("acceptance_unavailable", "Persistent identity registry is not configured", 503)
    key = request.headers.get("idempotency-key")
    if not key:
        return _api_error("missing_idempotency_key", "Idempotency-Key header is required")
    from starlette.concurrency import run_in_threadpool
    from document_acceptance import accepted_receipt as read_receipt

    def read():
        registry_db = index_root / "doc_registry.db"
        if not registry_db.exists():
            return None
        return read_receipt(request.app.state.documents_root, registry_db, key)
    try:
        receipt = await run_in_threadpool(read)
    except (OSError, ValueError, sqlite3.Error):
        logger.exception("Acceptance receipt lookup failed")
        return _api_error("acceptance_interrupted", "Retry the lookup", 503)
    if receipt is None:
        return _api_error("not_accepted", "Nothing was accepted under this Idempotency-Key", 404)
    return JSONResponse(receipt)


async def download(request: Request) -> FileResponse | JSONResponse:
    """Download a file by its documents_root-relative path.

    GET /api/documents/{rel_path:path}

    The path parameter is a filesystem path under documents_root — the index's
    ``rel_path`` field — not an index ``doc_id``.
    """
    docs_root: Path = request.app.state.documents_root

    rel_path = request.path_params.get("rel_path", "")
    if not rel_path:
        return _api_error("missing_rel_path", "rel_path path parameter required")

    file_path = _safe_subpath(docs_root, rel_path)
    if file_path is None:
        return _api_error("invalid_path", "Path escapes documents root")

    # A file outside the caller's access keys answers exactly like a missing one.
    caller = access_keys.current_caller()
    if not file_path.is_file() or (caller is not None and not caller.allows_path(rel_path)):
        return _api_error("not_found", f"File not found: {rel_path}", 404)

    return FileResponse(file_path, filename=file_path.name)


async def list_documents(request: Request) -> JSONResponse:
    """List files in a directory within documents_root.

    GET /api/documents/?directory=optional/subdir&limit=200&offset=0
    """
    docs_root: Path = request.app.state.documents_root
    directory = request.query_params.get("directory", "")
    limit = min(int(request.query_params.get("limit", _DEFAULT_LIST_LIMIT)), _DEFAULT_LIST_LIMIT)
    offset = int(request.query_params.get("offset", 0))

    if directory:
        target_dir = _safe_subpath(docs_root, directory.strip().strip("/"))
        if target_dir is None:
            return _api_error("invalid_directory", "Directory escapes documents root")
    else:
        target_dir = docs_root

    # An access-keyed caller sees a directory only if it may read it or it
    # leads to a folder its keys open, and in it only what its keys cover.
    caller = access_keys.current_caller()
    listable = (lambda rel: True) if caller is None else caller.can_list
    readable = (lambda rel: True) if caller is None else caller.allows_path

    if not target_dir.is_dir() or not listable(directory.strip().strip("/")):
        return _api_error("not_found", f"Directory not found: {directory}", 404)

    files = []
    for entry in sorted(target_dir.iterdir(), key=lambda p: p.name):
        rel = str(entry.relative_to(docs_root)).replace("\\", "/")
        if entry.is_dir():
            if listable(rel):
                files.append({"name": entry.name, "type": "directory", "path": rel})
        elif entry.suffix.lower() in _ALLOWED_EXTENSIONS and readable(rel):
            files.append({
                "name": entry.name,
                "type": "file",
                "path": rel,
                "size": entry.stat().st_size,
            })

    total = len(files)
    files = files[offset:offset + limit]

    return JSONResponse({
        "directory": directory or ".",
        "files": files,
        "total": total,
        "offset": offset,
        "limit": limit,
    })


def _bool_param(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _int_param(value: object, default: int) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _search_kwargs(payload: dict) -> dict:
    return {
        "query": payload.get("query", ""),
        "top_k": _int_param(payload.get("top_k"), 10),
        "doc_id_prefix": payload.get("doc_id_prefix"),
        "source_type": payload.get("source_type"),
        "source_name": payload.get("source_name"),
        "tags": payload.get("tags"),
        "status": payload.get("status"),
        "folder": payload.get("folder"),
        "prefer_recent": _bool_param(payload.get("prefer_recent"), False),
        "metadata_filters": payload.get("metadata_filters"),
        "enr_doc_type": payload.get("enr_doc_type"),
        "enr_topics": payload.get("enr_topics"),
        "filter": payload.get("filter"),
    }


async def search(request: Request) -> JSONResponse:
    """Search the existing index via the MCP file_search implementation.

    POST JSON body mirrors file_search parameters. This endpoint exists for
    HTTP-only clients such as external LangChain retriever adapters.
    """
    if "application/json" not in request.headers.get("content-type", ""):
        return _api_error("invalid_request", "Expected application/json")

    try:
        payload = await request.json()
    except Exception:
        return _api_error("invalid_json", "Request body must be valid JSON")
    if not isinstance(payload, dict):
        return _api_error("invalid_request", "JSON body must be an object")

    from starlette.concurrency import run_in_threadpool

    from mcp_server import _file_search_impl

    # Blocking work (embed → LanceDB → rerank) must not run on the serving
    # event loop: it starves every other route, including the unauthenticated
    # /health probe the container healthcheck polls with a 5s timeout (#1086).
    result = await run_in_threadpool(_file_search_impl, **_search_kwargs(payload))
    status_code = 400 if isinstance(result, dict) and result.get("error") else 200
    return JSONResponse(result, status_code=status_code)


async def index_document(request: Request) -> JSONResponse:
    """Targeted single-document index (TICKET-6).

    POST JSON: {"rel_path"|"abs_path"|"doc_id": ..., "source_name"?: "documents",
    "force"?: false}. Called by comm-data-store-hooks per newly-deposited
    attachment so it becomes OCR'd/described/searchable within seconds without a
    full-source scan. Inherits the server's Bearer API_KEY auth like the rest of
    /api/*. Idempotent: an unchanged file is skipped without re-OCR. Known gap:
    keyword (FTS) visibility awaits the next full sweep; vector search sees the
    doc immediately.
    """
    if "application/json" not in request.headers.get("content-type", ""):
        return _api_error("invalid_request", "Expected application/json")
    try:
        payload = await request.json()
    except Exception:
        return _api_error("invalid_json", "Request body must be valid JSON")
    if not isinstance(payload, dict):
        return _api_error("invalid_request", "JSON body must be an object")

    target = payload.get("rel_path") or payload.get("abs_path") or payload.get("doc_id")
    if not target:
        return _api_error("missing_target", "One of rel_path, abs_path, or doc_id is required")
    source_name = payload.get("source_name") or "documents"
    force = bool(payload.get("force", False))

    from starlette.concurrency import run_in_threadpool

    import flow_index_vault

    try:
        result = await run_in_threadpool(
            flow_index_vault.index_document_flow,
            target=str(target),
            source_name=str(source_name),
            force=force,
        )
    except ValueError as exc:  # unknown source, etc.
        return _api_error("invalid_request", str(exc))
    except Exception as exc:  # noqa: BLE001 — surface as 500 with reason
        logger.exception("index_document failed for %s", target)
        return JSONResponse(
            {"status": "error", "reason": "index_failed", "detail": str(exc)},
            status_code=500,
        )

    if result.get("status") == "queued":
        status_code = 202
    else:
        status_code = 404 if result.get("status") == "error" else 200
    return JSONResponse(result, status_code=status_code)


def _route(path: str, handler, method: str, access_class: str) -> Route:
    """A route whose handler runs only if the caller's access keys allow its class."""

    async def gated(request: Request):
        try:
            access_keys.check_access(access_class, f"{method} /api{path}")
        except access_keys.AccessDenied as exc:
            return _api_error("forbidden", str(exc), 403)
        return await handler(request)

    gated.access_class = access_class
    return Route(path, gated, methods=[method])


def build_api_app(documents_root: Path, *, index_root: Path | None = None,
                  source_name: str = "documents", table_name: str = "chunks",
                  identity_roots: list[Path] | None = None) -> Starlette:
    """Build the REST API Starlette app.

    Args:
        documents_root: Path to the documents directory (injected, not re-loaded per request).
        index_root: Shared registry/queue directory; None preserves legacy upload-only setup.
        source_name: Filesystem source namespace for accepted document IDs.
        table_name: Existing targeted-index queue's table.
        identity_roots: Filesystem roots whose filename IDs need recovery if registry is empty.
    """
    # Starlette dispatches on the first matching route, and a ``:path``
    # convertor compiles to ``(?P<rel_path>.*)`` — which also matches the empty
    # remainder. So every exact route under /documents/ must be registered
    # before the catch-all download route, or it is shadowed by it.
    # Each route declares what it is to an access-keyed caller; _route() puts
    # the gate in front of the handler. Writes are full-access only.
    routes = [
        _route("/upload", upload, "POST", access_keys.FULL_ACCESS_ONLY),
        _route("/documents/accept", accept_document, "POST", access_keys.FULL_ACCESS_ONLY),
        _route("/documents/accept", accepted_receipt, "GET", access_keys.FULL_ACCESS_ONLY),
        _route("/search", search, "POST", access_keys.SCOPED),
        _route("/index/document", index_document, "POST", access_keys.FULL_ACCESS_ONLY),
        _route("/documents", list_documents, "GET", access_keys.SCOPED),
        _route("/documents/", list_documents, "GET", access_keys.SCOPED),
        _route("/documents/{rel_path:path}", download, "GET", access_keys.SCOPED),
    ]
    app = Starlette(routes=routes)
    app.state.documents_root = Path(documents_root)
    app.state.index_root = Path(index_root) if index_root is not None else None
    app.state.source_name = source_name
    app.state.table_name = table_name
    app.state.identity_roots = identity_roots or [Path(documents_root)]
    if index_root is not None:
        # Initialize once before serving concurrent uploads. Each operation
        # opens/closes its own connection; no inner-app lifespan is required.
        from doc_id_store import DocIDStore
        app.state.index_root.mkdir(parents=True, exist_ok=True)
        registry = DocIDStore(app.state.index_root / "doc_registry.db")
        registry.close()
    return app
