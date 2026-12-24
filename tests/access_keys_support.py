"""A small documents tree, index and key map shared by the access-key tests.

Three callers and the documents each must see:

    company-only            [company]              Open/, Staff-Old/, the message
    staff-and-collections   [staff, collections]   Staff/, Collections/ (not its
                                                   Restricted/ subfolder), the
                                                   sor_collection row
    the shared API_KEY      full access            everything

Every document's text holds the word "zebra", so one search finds all of them.
"""

import hashlib
import time
from pathlib import Path

import yaml
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode

from lancedb_store import LanceDBStore
from providers.embed.base import EmbedProvider

API_KEY = "shared-full-access-key"
COMPANY_TOKEN = "token-of-the-company-only-caller"
TWO_KEY_TOKEN = "token-of-the-staff-and-collections-caller"

KEY_MAP = {
    "staff": {"folders": ["Staff"]},
    "collections": {"folders": ["Collections"], "source_types": ["sor_collection"]},
    "restricted": {"folders": ["Collections/Restricted"]},
}

# doc_id -> (rel_path, source_type, text)
DOCUMENTS = {
    "documents::open1": ("Open/handbook.md", "md", "zebra handbook for everyone"),
    "documents::staf1": ("Staff/payroll.md", "md", "zebra payroll for staff"),
    "documents::old01": ("Staff-Old/archive.md", "md", "zebra archive of old notes"),
    "documents::coll1": ("Collections/ledger.md", "md", "zebra ledger for collections"),
    "documents::rest1": ("Collections/Restricted/id.md", "md", "zebra passport scan"),
    "comm_messages::m1": ("comm_messages::m1", "pg_message", "zebra message from a tenant"),
    "sor::c1": ("sor::c1", "sor_collection", "zebra collection case record"),
}
FILES = {doc_id: row[0] for doc_id, row in DOCUMENTS.items() if doc_id.startswith("documents::")}

COMPANY_SEES = {"documents::open1", "documents::old01", "comm_messages::m1"}
TWO_KEY_SEES = {"documents::staf1", "documents::coll1", "sor::c1"}
EVERYTHING = set(DOCUMENTS)


class FixedEmbedProvider(EmbedProvider):
    """One vector for every text: search needs no provider."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 768 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.1] * 768


def make_node(doc_id: str, rel_path: str, source_type: str, text: str) -> TextNode:
    node = TextNode(
        text=text,
        id_=f"{doc_id}::c:0",
        embedding=[0.1] * 768,
        metadata={
            "doc_id": doc_id,
            "rel_path": rel_path,
            "source_type": source_type,
            "source_name": doc_id.split("::", 1)[0],
            "folder": rel_path.split("/")[0] if "/" in rel_path else "",
            "loc": "c:0",
            "snippet": text,
            "title": rel_path,
            "tags": "",
            "status": "active",
            "mtime": time.time(),
            "size": len(text),
        },
    )
    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
    return node


def build_store(index_root: Path, rows: dict[str, tuple[str, str, str]] = DOCUMENTS) -> LanceDBStore:
    store = LanceDBStore(index_root, "chunks")
    store.upsert_nodes([make_node(doc_id, *row) for doc_id, row in rows.items()])
    store.create_fts_index()
    return store


def write_documents(documents_root: Path) -> None:
    for doc_id, rel_path in FILES.items():
        path = documents_root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DOCUMENTS[doc_id][2])


def write_callers_file(path: Path) -> None:
    """The callers file holds token hashes, never tokens."""
    path.write_text(yaml.safe_dump({"callers": [
        {"name": "company-only", "keys": ["company"],
         "token_sha256": hashlib.sha256(COMPANY_TOKEN.encode()).hexdigest()},
        {"name": "staff-and-collections", "keys": ["staff", "collections"],
         "token_sha256": hashlib.sha256(TWO_KEY_TOKEN.encode()).hexdigest()},
    ]}))


def access_keys_section(callers_file: Path) -> dict:
    return {"callers_file": str(callers_file), "keys": KEY_MAP}
