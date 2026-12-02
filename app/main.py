from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ROOT, settings
from .providers import Provider, from_settings
from .rag import Assistant, Index

log = logging.getLogger("fma")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=settings.max_question_chars)


class RateLimiter:
    """Per-IP sliding window plus a global daily cap, to protect the free API quota."""

    def __init__(self, per_minute: int, daily_cap: int):
        self.per_minute, self.daily_cap = per_minute, daily_cap
        self.hits: dict[str, deque] = defaultdict(deque)
        self.day, self.day_count = date.today(), 0
        self.lock = threading.Lock()

    def check(self, ip: str) -> str | None:
        now = time.monotonic()
        with self.lock:
            if date.today() != self.day:
                self.day, self.day_count = date.today(), 0
            if self.day_count >= self.daily_cap:
                return "Daily question limit reached for this free demo. Please try again tomorrow."
            q = self.hits[ip]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return "Too many questions in a minute. Please wait a moment."
            q.append(now)
            self.day_count += 1
        return None


def create_app(provider: Provider | None = None, index: Index | None = None) -> FastAPI:
    state: dict = {"assistant": None, "status": "starting"}
    load_lock = threading.Lock()

    def load():
        """Idempotent and thread-safe. Called at startup on servers, and lazily on the first
        request on serverless hosts (Vercel), where startup hooks may not run."""
        nonlocal provider, index
        with load_lock:
            if state["assistant"] is not None:
                return
            try:
                provider = provider or from_settings(settings)
                if index is None:
                    if not Index.exists(settings.data_dir):
                        # Fetch the docs and rebuild chunks; vectors come from the committed cache,
                        # so only sections Atlassian changed since the last build cost an API call.
                        state["status"] = "building index"
                        log.info("No index found, building it from sources.txt")
                        from . import ingest
                        ingest.run(provider)
                    index = Index.load(settings.data_dir)
                state["assistant"] = Assistant(provider, index, settings.top_k, settings.min_score)
                state["status"] = "ready"
                log.info("Ready: %d chunks", len(index.chunks))
            except Exception as e:  # keep the server up and report the problem on /api/health
                state["status"] = f"error: {e}"
                log.exception("Startup failed")

    def assistant() -> Assistant | None:
        if state["assistant"] is None:
            load()
        return state["assistant"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if provider is not None and index is not None:
            load()
        else:
            threading.Thread(target=load, daemon=True).start()
        yield

    app = FastAPI(title="Forge Migration Assistant", version="1.0.0", lifespan=lifespan)
    limiter = RateLimiter(settings.rate_per_minute, settings.daily_cap)

    @app.get("/api/health")
    def health():
        a = assistant()
        return {"status": state["status"],
                "chunks": len(a.index.chunks) if a else 0,
                "index": a.index.manifest if a else {}}

    @app.post("/api/ask")
    def ask(body: AskIn, request: Request):
        a = assistant()
        if a is None:
            raise HTTPException(503, f"Assistant not ready ({state['status']})")
        ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
        if msg := limiter.check(ip):
            raise HTTPException(429, msg)
        t0 = time.perf_counter()
        try:
            result = a.ask(body.question.strip())
        except Exception:
            log.exception("ask failed")
            raise HTTPException(502, "The AI provider failed to answer. Please try again in a minute.")
        result["ms"] = int((time.perf_counter() - t0) * 1000)
        log.info("ask found=%s best=%.3f ms=%d", result["found"], result["best_score"], result["ms"])
        return result

    static = ROOT / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    def home():
        return FileResponse(static / "index.html")

    return app


app = create_app()
