"""Access keys end to end: keyed callers against the server run_server assembles.

Real auth middleware, REST app, MCP endpoint (JSON-RPC over HTTP), LanceDB
store and documents tree; only the socket is replaced by an in-process ASGI
transport. The tree, key map and callers are in tests/access_keys_support.py.
"""

import json
from pathlib import Path

import httpx
import pytest
import uvicorn
import yaml

import mcp_server
from tests import access_keys_support as world

pytestmark = pytest.mark.skipif(not mcp_server.HAS_MCP, reason="mcp package not installed")

HIDDEN_FROM_COMPANY = "documents::staf1"  # Staff/payroll.md
MISSING = "documents::nope1"


class Client:
    """One caller's token against the served app."""

    def __init__(self, http: httpx.AsyncClient, token: str):
        self._http = http
        self.headers = {"Authorization": f"Bearer {token}"}
        self.session: str | None = None

    async def get(self, path: str, headers: dict | None = None, **kwargs) -> httpx.Response:
        return await self._http.get(path, headers={**self.headers, **(headers or {})}, **kwargs)

    async def post(self, path: str, **kwargs) -> httpx.Response:
        return await self._http.post(path, headers=self.headers, **kwargs)

    async def _rpc(self, message: dict) -> httpx.Response:
        headers = {**self.headers, "Accept": "application/json, text/event-stream"}
        if self.session:
            headers["mcp-session-id"] = self.session
        return await self._http.post("/mcp", json=message, headers=headers)

    async def open_session(self) -> httpx.Response:
        response = await self._rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "access-keys-test", "version": "0"},
        }})
        if response.status_code == 200:
            self.session = response.headers["mcp-session-id"]
            await self._rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return response

    async def tool(self, name: str, arguments: dict | None = None):
        """Call an MCP tool; returns (payload, is_error)."""
        if self.session is None:
            assert (await self.open_session()).status_code == 200
        response = await self._rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                    "params": {"name": name, "arguments": arguments or {}}})
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        structured = result.get("structuredContent")
        if structured is not None:  # a non-dict return travels as {"result": ...}
            payload = structured["result"] if set(structured) == {"result"} else structured
        else:
            payload = "\n".join(block["text"] for block in result["content"] if block["type"] == "text")
            try:
                payload = json.loads(payload)
            except ValueError:
                pass  # an error message, not JSON
        return payload, bool(result.get("isError"))


@pytest.fixture
def serve(tmp_path, monkeypatch):
    """serve(body, access_keys=True): run ``await body(callers)`` against the app
    run_server builds; ``callers`` maps "full", "company", "two_key" and
    "stranger" to a Client."""
    documents, index = tmp_path / "documents", tmp_path / "index"
    documents.mkdir()
    world.write_documents(documents)
    store = world.build_store(index)
    callers_file = tmp_path / "access-callers.yaml"
    world.write_callers_file(callers_file)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INDEX_ROOT", str(index))
    monkeypatch.setenv("DOCUMENTS_ROOT", str(documents))
    monkeypatch.setenv("API_KEY", world.API_KEY)

    def run(body, access_keys: bool = True) -> None:
        config = {"documents_root": str(documents), "index_root": str(index),
                  "scan": {"include": ["**/*.md"]}, "search": {}}
        if access_keys:
            config["access_keys"] = world.access_keys_section(callers_file)
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
        monkeypatch.setattr(mcp_server, "_cache", (store, world.FixedEmbedProvider(), config))
        monkeypatch.setattr(mcp_server.mcp, "_session_manager", None)

        async def exercise(server):
            transport = httpx.ASGITransport(app=server.config.app)
            async with mcp_server.mcp.session_manager.run():
                async with httpx.AsyncClient(transport=transport, base_url="http://localhost:7788") as http:
                    await body({
                        "full": Client(http, world.API_KEY),
                        "company": Client(http, world.COMPANY_TOKEN),
                        "two_key": Client(http, world.TWO_KEY_TOKEN),
                        "stranger": Client(http, "a-token-nobody-issued"),
                    })

        monkeypatch.setattr(uvicorn.Server, "serve", exercise)
        mcp_server.run_server(transport="streamable-http")

    return run


EXPECTED = {"full": world.EVERYTHING, "company": world.COMPANY_SEES, "two_key": world.TWO_KEY_SEES}


def _ids(rows: list[dict]) -> set[str]:
    return {row["doc_id"] for row in rows}


def _paths(doc_ids: set[str]) -> set[str]:
    return {world.FILES[doc_id] for doc_id in doc_ids if doc_id in world.FILES}


def test_each_caller_finds_only_its_documents_by_search(serve):
    async def body(callers):
        for name, expected in EXPECTED.items():
            payload, _ = await callers[name].tool("file_search", {"query": "zebra", "top_k": 50})
            assert _ids(payload["results"]) == expected, name
            exact, _ = await callers[name].tool(
                "file_search", {"query": "zebra", "top_k": 50, "exact_identifier": True}
            )
            assert _ids(exact["results"]) == expected, name
            rest = await callers[name].post("/api/search", json={"query": "zebra", "top_k": 50})
            assert _ids(rest.json()["results"]) == expected, name

    serve(body)


def test_a_filter_cannot_reach_outside_the_callers_keys(serve):
    async def body(callers):
        for arguments in (
            {"folder": "Staff"},
            {"doc_id_prefix": "Staff/"},
            {"filter": {"prefix": {"rel_path": "Staff/"}}},
            {"filter": {"or": [{"eq": {"folder": "Staff"}}, {"eq": {"folder": "Collections"}}]}},
        ):
            payload, _ = await callers["company"].tool(
                "file_search", {"query": "zebra", "top_k": 50, **arguments}
            )
            assert payload["results"] == [], arguments
            full, _ = await callers["full"].tool("file_search", {"query": "zebra", "top_k": 50, **arguments})
            assert full["results"], arguments

    serve(body)


def test_each_caller_lists_only_its_documents(serve):
    async def body(callers):
        for name, expected in EXPECTED.items():
            listing, _ = await callers[name].tool("file_list_documents", {"limit": 100})
            assert _ids(listing["documents"]) == expected, name
            assert listing["total"] == len(expected), name
            recent, _ = await callers[name].tool("file_recent", {"limit": 100})
            assert _ids(recent) == expected, name
            facets, _ = await callers[name].tool("file_facets")
            assert facets["total_docs"] == facets["total_chunks"] == len(expected), name
            folders, _ = await callers[name].tool("file_folders")
            assert folders["total_files"] == len(_paths(expected)), name
            assert {folder["path"] for folder in folders["folders"]} == {
                path.rsplit("/", 1)[0] for path in _paths(expected)
            }, name

        staff_only, _ = await callers["company"].tool("file_list_documents", {"folder": "Staff"})
        assert staff_only == {"documents": [], "total": 0, "offset": 0, "limit": 50}

    serve(body)


def test_a_hidden_document_answers_like_a_missing_one(serve):
    async def body(callers):
        company, full = callers["company"], callers["full"]

        for tool, arguments in (("file_get_chunk", {"loc": "c:0"}), ("file_get_doc_chunks", {})):
            hidden, _ = await company.tool(tool, {"doc_id": HIDDEN_FROM_COMPANY, **arguments})
            missing, _ = await company.tool(tool, {"doc_id": MISSING, **arguments})
            assert hidden["error"] and missing["error"], tool
            assert json.dumps(hidden).replace(HIDDEN_FROM_COMPANY, MISSING) == json.dumps(missing), tool
            visible, _ = await full.tool(tool, {"doc_id": HIDDEN_FROM_COMPANY, **arguments})
            assert "zebra payroll" in json.dumps(visible), tool

        hidden = await company.get("/api/documents/Staff/payroll.md")
        missing = await company.get("/api/documents/Staff/no-such-file.md")
        assert (hidden.status_code, missing.status_code) == (404, 404)
        assert hidden.text.replace("payroll.md", "no-such-file.md") == missing.text
        assert (await company.get("/api/documents/Open/../Staff/payroll.md")).status_code == 404
        assert (await company.get("/api/documents/Staff-Old/archive.md")).text == "zebra archive of old notes"
        assert (await full.get("/api/documents/Staff/payroll.md")).text == "zebra payroll for staff"

        assert (await company.get("/api/documents", params={"directory": "Staff"})).status_code == 404
        assert (await company.get("/api/documents", params={"directory": "No-Such-Dir"})).status_code == 404

    serve(body)


def test_each_caller_browses_only_its_folders_over_rest(serve):
    async def body(callers):
        def names(response):
            assert response.status_code == 200, response.text
            assert response.json()["total"] == len(response.json()["files"])
            return {entry["path"] for entry in response.json()["files"]}

        root = {name: names(await callers[name].get("/api/documents")) for name in EXPECTED}
        assert root["full"] == {"Open", "Staff", "Staff-Old", "Collections"}
        assert root["company"] == {"Open", "Staff-Old"}
        assert root["two_key"] == {"Staff", "Collections"}

        collections = {"directory": "Collections"}
        assert names(await callers["two_key"].get("/api/documents", params=collections)) == {"Collections/ledger.md"}
        assert names(await callers["full"].get("/api/documents", params=collections)) == {
            "Collections/ledger.md", "Collections/Restricted",
        }
        assert (await callers["two_key"].get("/api/documents/Collections/ledger.md")).status_code == 200
        assert (await callers["two_key"].get("/api/documents/Collections/Restricted/id.md")).status_code == 404
        assert (await callers["two_key"].get("/api/documents/Open/handbook.md")).status_code == 404

    serve(body)


def test_keyed_callers_cannot_write_or_use_operator_and_other_store_tools(serve):
    async def body(callers):
        company, full = callers["company"], callers["full"]

        for tool, arguments in (
            ("file_status", {}),
            ("file_audit_log", {}),
            ("sor_query", {"sql": "SELECT 1"}),
            ("sor_schema", {}),
            ("file_index_update", {}),
            ("file_index_document", {"target": "Open/handbook.md"}),
            ("file_taxonomy_add", {"kind": "tag", "name": "x", "description": "d"}),
            ("file_taxonomy_delete", {"id": "tag:x"}),
            ("file_taxonomy_import", {}),
        ):
            message, is_error = await company.tool(tool, arguments)
            assert is_error and "not available to this access key" in message, tool

        upload = {"file": ("note.md", b"# hello", "text/markdown")}
        for response in (
            await company.post("/api/upload", files=upload),
            await company.post("/api/documents/accept", files=upload),
            await company.get("/api/documents/accept", headers={"Idempotency-Key": "k"}),
            await company.post("/api/index/document", json={"rel_path": "Open/handbook.md"}),
        ):
            assert response.status_code == 403, response.request.url
            assert response.json()["code"] == "forbidden"
        assert not (Path.cwd() / "documents" / "note.md").exists()

        status, is_error = await full.tool("file_status")
        assert not is_error and status["doc_count"] == len(world.EVERYTHING)
        assert (await full.post("/api/upload", files=upload)).status_code == 201

    serve(body)


def test_company_wide_tools_need_the_company_key(serve):
    async def body(callers):
        arguments = {"name": "zebra", "include": ["comm_context"]}

        refused, is_error = await callers["two_key"].tool("context_builder", arguments)
        assert is_error and "not available to this access key" in refused

        answered, is_error = await callers["company"].tool("context_builder", arguments)
        assert not is_error and "error" not in answered

    serve(body)


def test_an_unknown_token_is_unauthorized(serve):
    async def body(callers):
        stranger = callers["stranger"]

        assert (await stranger.get("/api/documents")).status_code == 401
        assert (await stranger.post("/api/search", json={"query": "zebra"})).status_code == 401
        assert (await stranger.open_session()).status_code == 401
        assert (await stranger._http.get("/api/documents")).status_code == 401  # no token at all

    serve(body)


def test_a_tool_call_is_limited_by_its_own_request_not_by_who_opened_the_session(serve):
    """An MCP session outlives requests; the keys that count are the ones on
    the request that carries the call."""

    async def body(callers):
        company, full = callers["company"], callers["full"]
        search = ("file_search", {"query": "zebra", "top_k": 50})

        await company.open_session()
        full.session = company.session
        assert _ids((await full.tool(*search))[0]["results"]) == world.EVERYTHING

        full.session = None
        await full.open_session()
        company.session = full.session
        assert _ids((await company.tool(*search))[0]["results"]) == world.COMPANY_SEES

    serve(body)


def test_without_the_section_nothing_changes(serve):
    async def body(callers):
        full = callers["full"]
        assert _ids((await full.tool("file_search", {"query": "zebra", "top_k": 50}))[0]["results"]) == world.EVERYTHING
        assert (await full.get("/api/documents/Staff/payroll.md")).status_code == 200
        # A caller's token means nothing unless the section declares callers.
        assert (await callers["company"].get("/api/documents")).status_code == 401
        assert (await callers["company"].open_session()).status_code == 401

    serve(body, access_keys=False)


def test_access_keys_without_an_api_key_refuse_to_start(serve, monkeypatch):
    monkeypatch.delenv("API_KEY")

    async def body(callers):
        raise AssertionError("the server must not start")

    with pytest.raises(ValueError, match="API_KEY is not set"):
        serve(body)
