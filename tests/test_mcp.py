"""The MCP endpoint that the AI Connect chat calls from the page."""
import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

from app.ingest import Chunk, embed_input, extract_sections
from app.main import create_app
from app.providers import FakeProvider
from app.rag import Index

from .test_rag import PAGE, URL


def make_index(provider):
    chunks = [Chunk(i, p["page_title"], p["section"], p["url"], p["text"])
              for i, p in enumerate(extract_sections(PAGE, URL))]
    return Index([c.__dict__ for c in chunks], provider.embed([embed_input(c) for c in chunks]))


class NoQuotaProvider(FakeProvider):
    """Embedding API out of quota: every embed call fails."""

    def embed(self, texts, quick=False):
        raise RuntimeError("429 quota exceeded")


@pytest.fixture
def client():
    p = FakeProvider()
    with TestClient(create_app(provider=p, index=make_index(p))) as c:
        c.provider = p
        yield c


def rpc(client, method, params=None, id_=1, **headers):
    msg = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        msg["params"] = params
    return client.post("/api/mcp", json=msg, headers=headers)


def search(client, query):
    r = rpc(client, "tools/call", {"name": "search_forge_docs", "arguments": {"query": query}})
    assert r.status_code == 200
    result = r.json()["result"]
    return result, (json.loads(result["content"][0]["text"]) if not result["isError"] else None)


def test_initialize_answers_with_the_clients_protocol_version(client):
    r = rpc(client, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                   "clientInfo": {"name": "t", "version": "1"}})
    body = r.json()["result"]
    assert body["protocolVersion"] == "2025-11-25"
    assert body["capabilities"] == {"tools": {"listChanged": False}}
    assert body["serverInfo"]["name"] == "forge-migration-docs"


def test_initialize_without_a_version_gets_the_servers(client):
    assert rpc(client, "initialize", {}).json()["result"]["protocolVersion"] == "2025-06-18"


def test_notification_gets_202_and_no_body(client):
    r = client.post("/api/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert r.status_code == 202 and r.content == b""


def test_tools_list_offers_one_read_only_tool(client):
    tools = rpc(client, "tools/list").json()["result"]["tools"]
    assert [t["name"] for t in tools] == ["search_forge_docs"]
    assert tools[0]["annotations"]["readOnlyHint"] is True
    assert tools[0]["inputSchema"]["required"] == ["query"]


def test_search_returns_sections_with_urls_and_never_calls_the_chat_model(client):
    result, data = search(client, "How do I set migratedFromConnect?")
    assert result["isError"] is False
    assert data["mode"] == "hybrid"
    assert data["results"] and all(r["url"].startswith(URL) for r in data["results"])
    assert any("migratedFromConnect" in r["text"] for r in data["results"])
    assert client.provider.chat_calls == 0


def test_search_falls_back_to_keywords_when_embeddings_fail():
    p = NoQuotaProvider()
    index = make_index(FakeProvider())
    with TestClient(create_app(provider=p, index=index)) as c:
        _, data = search(c, "migratedFromConnect flag")
    assert data["mode"] == "keyword"
    assert data["results"][0]["section"] == "Configuration"
    assert data["weak"] is False


def test_keyword_search_with_no_match_is_weak():
    p = NoQuotaProvider()
    with TestClient(create_app(provider=p, index=make_index(FakeProvider()))) as c:
        _, data = search(c, "zzzz qqqq")
    assert data["results"] == [] and data["weak"] is True and "note" in data


def test_short_query_is_a_tool_error_not_a_protocol_error(client):
    r = rpc(client, "tools/call", {"name": "search_forge_docs", "arguments": {"query": " "}})
    assert r.json()["result"]["isError"] is True


def test_unknown_tool_and_unknown_method(client):
    assert rpc(client, "tools/call", {"name": "delete_everything", "arguments": {}}).json()["error"]["code"] == -32602
    assert rpc(client, "resources/list").json()["error"]["code"] == -32601


def test_bad_json_and_bad_messages(client):
    r = client.post("/api/mcp", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["code"] == -32700
    assert client.post("/api/mcp", json={"id": 1, "method": "ping"}).json()["error"]["code"] == -32600
    assert client.post("/api/mcp", json=[]).json()["error"]["code"] == -32600


def test_batch_answers_requests_and_skips_notifications(client):
    r = client.post("/api/mcp", json=[{"jsonrpc": "2.0", "method": "notifications/initialized"},
                                      {"jsonrpc": "2.0", "id": 7, "method": "ping"}])
    assert r.json() == [{"jsonrpc": "2.0", "id": 7, "result": {}}]


def test_large_body_is_refused(client):
    big = {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"pad": "x" * 20_000}}
    assert client.post("/api/mcp", json=big).status_code == 413


def test_get_and_delete_are_not_allowed(client):
    for r in (client.get("/api/mcp"), client.delete("/api/mcp")):
        assert r.status_code == 405 and r.headers["allow"] == "POST"


def test_rate_limit_per_ip(client, monkeypatch):
    from app import main
    p = FakeProvider()
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, mcp_rate_per_minute=2))
    with TestClient(main.create_app(provider=p, index=make_index(p))) as c:
        codes = [rpc(c, "ping", **{"x-real-ip": "9.9.9.9"}).status_code for _ in range(3)]
        other = rpc(c, "ping", **{"x-real-ip": "8.8.8.8"}).status_code
    assert codes == [200, 200, 429] and other == 200


def test_page_has_the_chat_and_no_key_placeholder_without_a_key(monkeypatch):
    from app import main
    p = FakeProvider()
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, tensorpass_site_key=""))
    with TestClient(main.create_app(provider=p, index=make_index(p))) as c:
        html = c.get("/").text
        proof = c.get("/.well-known/tensorpass-site.txt").status_code
    assert "<aiconnect-chat" in html and 'mcp="/api/mcp"' in html
    assert "__TENSORPASS_SITE_KEY__" not in html and "site-key=" not in html
    assert proof == 404


def test_page_gets_the_site_key_from_the_environment(monkeypatch):
    from app import main
    p = FakeProvider()
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, tensorpass_site_key="tpk_test_1234567890"))
    with TestClient(main.create_app(provider=p, index=make_index(p))) as c:
        assert 'site-key="tpk_test_1234567890"' in c.get("/").text
        line = c.get("/.well-known/tensorpass-site.txt")
    assert line.status_code == 200 and line.text == "tensorpass-key=tpk_test_1234567890\n"
    assert line.headers["content-type"].startswith("text/plain")


def test_a_malformed_key_is_left_out(monkeypatch):
    from app import main
    p = FakeProvider()
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, tensorpass_site_key='"><script>x</script>'))
    with TestClient(main.create_app(provider=p, index=make_index(p))) as c:
        html = c.get("/").text
        proof = c.get("/.well-known/tensorpass-site.txt").status_code
    assert "<script>x</script>" not in html and "site-key=" not in html and proof == 404


def test_the_old_host_redirects_to_the_sites_own_domain(monkeypatch):
    from app import main
    p = FakeProvider()
    monkeypatch.setattr(main, "settings", dataclasses.replace(
        main.settings, canonical_host="forge.example.com", redirect_hosts=frozenset({"old.vercel.app"})))
    with TestClient(main.create_app(provider=p, index=make_index(p))) as c:
        page = c.get("/?q=1", headers={"host": "old.vercel.app"}, follow_redirects=False)
        tool = c.post("/api/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                      headers={"host": "old.vercel.app"}, follow_redirects=False)
        own = c.get("/", headers={"host": "forge.example.com"})
        preview = c.get("/", headers={"host": "old-git-branch.vercel.app"})
    assert page.status_code == 308 and page.headers["location"] == "https://forge.example.com/?q=1"
    assert tool.status_code == 308 and tool.headers["location"] == "https://forge.example.com/api/mcp"
    assert own.status_code == 200 and preview.status_code == 200


def test_no_redirect_unless_both_settings_are_set(monkeypatch):
    from app import main
    p = FakeProvider()
    monkeypatch.setattr(main, "settings", dataclasses.replace(
        main.settings, canonical_host="", redirect_hosts=frozenset({"old.vercel.app"})))
    with TestClient(main.create_app(provider=p, index=make_index(p))) as c:
        assert c.get("/", headers={"host": "old.vercel.app"}, follow_redirects=False).status_code == 200
