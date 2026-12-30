"""MCP server for the docs search, so a visitor's own AI can read the docs through AI Connect.

The chat on the page (TensorPass AI Connect) runs on the visitor's own ChatGPT, Claude or Gemini account. It
reads this site's data by calling the tool below over MCP from the page. So answers cost this site no chat-model
quota: the site only searches its index.

Stateless Streamable HTTP: each POST carries one JSON-RPC message (or a batch) and gets a JSON answer. There is
no session and no event stream, because the only tool is read-only and answers in well under a second.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

SERVER_INFO = {"name": "forge-migration-docs", "title": "Forge Migration Assistant docs", "version": "1.0.0"}
LATEST_PROTOCOL = "2025-06-18"
MAX_BODY_BYTES = 16_384        # one tool call is far below this
MAX_QUERY_CHARS = 300
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

INSTRUCTIONS = ("This server searches Atlassian's public Connect-to-Forge migration documentation. "
                "Call search_forge_docs before answering a migration question and answer only from what it returns.")

SEARCH_TOOL = {
    "name": "search_forge_docs",
    "title": "Search Atlassian's Connect-to-Forge docs",
    "description": (
        "Search Atlassian's public documentation on moving apps from Connect to Forge. Returns JSON with up to 6 "
        "numbered sections, each with its page title, section heading, URL and text. Call it before answering any "
        "migration question and answer only from the sections it returns, linking the URLs you used. Use "
        "Atlassian's own terms in the query when the visitor uses them (jiraIssueFields, Forge Remote, "
        "migratedFromConnect, clientKey). When weak is true, the docs probably do not cover the question: say so "
        "instead of guessing."),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 2, "maxLength": MAX_QUERY_CHARS,
                      "description": "What to look up, in English, as a short question or keywords."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}


def _error(id_, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def _result(id_, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def _tool_text(value, is_error: bool = False) -> dict:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def handle_message(msg, search: Callable[[str], dict | None]) -> dict | None:
    """Answers one JSON-RPC message. Returns None for a notification, which gets no answer."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid request")
    if "id" not in msg:
        return None                      # notifications/initialized, notifications/cancelled, ...
    id_, method = msg["id"], msg["method"]
    params = msg.get("params") or {}
    if not isinstance(params, dict):
        return _error(id_, -32602, "Invalid params")

    if method == "initialize":
        # Tools work the same way in every protocol version so far, so the server answers with the version the
        # client asked for, and with the version it was written against when the client sends none.
        asked = params.get("protocolVersion")
        version = asked if isinstance(asked, str) and DATE.match(asked) else LATEST_PROTOCOL
        return _result(id_, {"protocolVersion": version,
                             "capabilities": {"tools": {"listChanged": False}},
                             "serverInfo": SERVER_INFO,
                             "instructions": INSTRUCTIONS})
    if method == "ping":
        return _result(id_, {})
    if method == "tools/list":
        return _result(id_, {"tools": [SEARCH_TOOL]})
    if method == "tools/call":
        if params.get("name") != SEARCH_TOOL["name"]:
            return _error(id_, -32602, f"Unknown tool: {params.get('name')}")
        args = params.get("arguments") or {}
        query = args.get("query") if isinstance(args, dict) else None
        if not isinstance(query, str) or len(query.strip()) < 2:
            return _result(id_, _tool_text("query must be text of at least 2 characters.", True))
        found = search(query.strip()[:MAX_QUERY_CHARS])
        if found is None:
            return _result(id_, _tool_text("The docs index is still loading. Try again in a few seconds.", True))
        return _result(id_, _tool_text(found))
    return _error(id_, -32601, f"Method not found: {method}")


def make_router(search: Callable[[str], dict | None], limiter, client_ip: Callable[[Request], str]) -> APIRouter:
    router = APIRouter()

    @router.post("/api/mcp")
    async def mcp(request: Request):
        if msg := limiter.check(client_ip(request)):
            return JSONResponse({"error": msg}, status_code=429, headers={"Retry-After": "60"})
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return JSONResponse(_error(None, -32600, "Request too large"), status_code=413)
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return JSONResponse(_error(None, -32600, "Request too large"), status_code=413)
        try:
            data = json.loads(body)
        except ValueError:
            return JSONResponse(_error(None, -32700, "Parse error"), status_code=400)

        def answer():                    # the search may call the embedding API, so it runs off the event loop
            if isinstance(data, list):
                if not data:
                    return _error(None, -32600, "Invalid request")
                replies = [r for r in (handle_message(m, search) for m in data) if r is not None]
                return replies or None
            return handle_message(data, search)

        reply = await run_in_threadpool(answer)
        return Response(status_code=202) if reply is None else JSONResponse(reply)

    @router.api_route("/api/mcp", methods=["GET", "DELETE"])
    def not_allowed():
        # A stateless server opens no stream for GET and keeps no session for DELETE to end.
        return JSONResponse({"error": "Method not allowed"}, status_code=405, headers={"Allow": "POST"})

    return router
