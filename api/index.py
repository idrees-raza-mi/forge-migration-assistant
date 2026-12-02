# Vercel serverless entry point: every request is routed here (see vercel.json).
import json

from app.main import app as fastapi_app


async def app(scope, receive, send):
    # Temporary diagnostics: ?__debug=1 shows what path Vercel passes to the function.
    if scope.get("type") == "http" and (b"__debug=1" in scope.get("query_string", b"")
                                        or scope.get("path", "").startswith("/api/index")):
        body = json.dumps({
            "path": scope.get("path"), "raw_path": (scope.get("raw_path") or b"").decode(),
            "root_path": scope.get("root_path"), "query": scope.get("query_string", b"").decode(),
            "headers": {k.decode(): v.decode() for k, v in scope.get("headers", []) if not k.decode().startswith(("authorization", "cookie"))},
        }).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})
        return
    await fastapi_app(scope, receive, send)
