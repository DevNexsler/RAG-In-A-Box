"""Completeness contract: every surface says what it is to an access-keyed caller.

The equivalent of "every table has a key". A new MCP tool or REST route fails
here until it is classified in ``mcp_server.TOOL_ACCESS`` or given an access
class in ``api_server.build_api_app``. See docs/access-keys.md.
"""

import anyio
import pytest
import uvicorn
import yaml
from starlette.routing import Mount, Route

import mcp_server
from api_server import build_api_app
from core import access_keys

pytestmark = pytest.mark.skipif(not mcp_server.HAS_MCP, reason="mcp package not installed")


def _registered_tools() -> dict:
    """Every tool the server publishes, by name, as list_tools reports them."""
    names = {tool.name for tool in anyio.run(mcp_server.mcp.list_tools)}
    return {tool.name: tool for tool in mcp_server.mcp._tool_manager.list_tools() if tool.name in names}


def test_every_mcp_tool_is_classified():
    published = set(_registered_tools())

    assert published - set(mcp_server.TOOL_ACCESS) == set(), (
        "new MCP tool(s) with no access class: add each to mcp_server.TOOL_ACCESS "
        "(scope-enforced only if it reads documents through the store or checks "
        "Caller.allows_path; otherwise say what it is)"
    )
    assert set(mcp_server.TOOL_ACCESS) - published == set(), "TOOL_ACCESS names a tool that no longer exists"
    assert set(mcp_server.TOOL_ACCESS.values()) <= access_keys.ACCESS_CLASSES


def test_every_mcp_tool_runs_behind_the_gate(monkeypatch, tmp_path):
    """Classification only matters if the tool is actually gated: with nothing
    classified, a keyed caller must be refused by every registered tool."""
    monkeypatch.setattr(mcp_server, "TOOL_ACCESS", {})
    caller = access_keys.Caller("t", frozenset({"company"}), access_keys.Policy(tmp_path, {}, {}, []))

    tools = _registered_tools()

    async def call_ungated() -> list[str]:
        reached = []
        for name, tool in tools.items():
            try:
                await tool.fn()
            except access_keys.AccessDenied:
                continue
            except Exception:  # noqa: BLE001 — anything else means the body ran
                pass
            reached.append(name)
        return reached

    with access_keys.acting_as(caller):
        assert anyio.run(call_ungated) == []


def test_the_server_publishes_only_tools():
    """Resources and prompts would be document surfaces outside TOOL_ACCESS."""

    async def others():
        return (
            await mcp_server.mcp.list_resources(),
            await mcp_server.mcp.list_resource_templates(),
            await mcp_server.mcp.list_prompts(),
        )

    assert anyio.run(others) == ([], [], [])


def test_every_rest_route_is_classified(tmp_path):
    app = build_api_app(tmp_path)

    assert app.routes
    for route in app.routes:
        assert isinstance(route, Route), f"{route!r}: classify what is mounted here"
        assert getattr(route.endpoint, "access_class", None) in access_keys.ACCESS_CLASSES, (
            f"REST route {sorted(route.methods)} {route.path} has no access class: "
            "register it through api_server._route"
        )


def test_every_route_of_the_composed_server_is_classified(tmp_path, monkeypatch):
    """The app run_server assembles: probes, the REST API and the MCP endpoint,
    and nothing that has not been classified."""
    documents = tmp_path / "documents"
    documents.mkdir()
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(
        {"documents_root": str(documents), "index_root": str(tmp_path / "index")}
    ))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INDEX_ROOT", str(tmp_path / "index"))
    monkeypatch.setenv("DOCUMENTS_ROOT", str(documents))
    monkeypatch.setenv("API_KEY", "contract-only")
    monkeypatch.setattr(mcp_server.mcp, "_session_manager", None)
    seen: dict[str, object] = {}

    async def capture(server):
        seen["routes"] = server.config.app.app.routes  # inside the auth middleware

    monkeypatch.setattr(uvicorn.Server, "serve", capture)
    mcp_server.run_server(transport="streamable-http")

    mounts = {}
    for route in seen["routes"]:
        if isinstance(route, Mount):
            mounts[route.path] = route.app
        else:
            assert getattr(route.endpoint, "access_class", None) in access_keys.ACCESS_CLASSES, (
                f"top-level route {route.path} has no access class"
            )
    # /api is the REST app checked above; "" is the MCP endpoint, whose document
    # surfaces are the tools. Anything else mounted is unclassified.
    assert set(mounts) == {"/api", ""}
    assert [route.path for route in mounts[""].routes] == ["/mcp"]
