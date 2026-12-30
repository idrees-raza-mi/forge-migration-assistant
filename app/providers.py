"""LLM providers. Production uses the OpenAI SDK against any OpenAI-compatible endpoint
(Gemini by default, OpenAI by changing LLM_BASE_URL and the model names)."""
from __future__ import annotations

import hashlib
import re
import time
from typing import Protocol

import numpy as np


class Provider(Protocol):
    def embed(self, texts: list[str], quick: bool = False) -> np.ndarray: ...
    def chat(self, system: str, user: str) -> str: ...


def normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class OpenAICompatProvider:
    def __init__(self, api_key: str, base_url: str, chat_model: str, embed_model: str, embed_dims: int | None = 768):
        from openai import OpenAI
        if not api_key:
            raise RuntimeError("LLM_API_KEY (or GEMINI_API_KEY) is not set")
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=60)
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.embed_dims = embed_dims
        self.last_model = ""

    @staticmethod
    def _wait_hint(e) -> float | None:
        m = re.search(r"retry in ([\d.]+)s", str(e))
        return float(m.group(1)) + 1 if m else None

    def _retry(self, fn, tries: int = 5):
        from openai import APIStatusError, APIConnectionError
        delay = 2.0
        for attempt in range(tries):
            try:
                return fn()
            except APIStatusError as e:
                if e.status_code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                    raise
                # Free tier: Google says exactly how long to wait ("Please retry in 34.1s").
                wait = self._wait_hint(e) if e.status_code == 429 else None
                if wait and wait > 90:
                    raise          # daily quota, not a per-minute blip: fail fast
                time.sleep(wait or delay)
                delay *= 2
                continue
            except APIConnectionError:
                if attempt == tries - 1:
                    raise
            time.sleep(delay)
            delay *= 2

    def embed(self, texts: list[str], batch_size: int = 90, quick: bool = False) -> np.ndarray:
        """Free tier counts every input text as one request (100/min), so batches stay under 100.
        quick=True makes one short attempt with no retries, for callers that have a fallback (the MCP search)."""
        out: list[list[float]] = []
        client = self.client.with_options(timeout=8.0) if quick else self.client
        tries = 1 if quick else 5
        extra = {"dimensions": self.embed_dims} if self.embed_dims else {}
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            if i > 0 and len(texts) > batch_size:
                time.sleep(61)     # stay inside the per-minute window
            r = self._retry(lambda: client.embeddings.create(model=self.embed_model, input=batch, **extra), tries)
            data = r.data
            # Gemini's OpenAI-compatible endpoint returns index=None; results then come back in input order.
            if all(d.index is not None for d in data):
                data = sorted(data, key=lambda d: d.index)
            if len(data) != len(batch):
                raise RuntimeError(f"Embedding count mismatch: sent {len(batch)}, got {len(data)}")
            out.extend(d.embedding for d in data)
        return normalize(np.array(out))

    def chat(self, system: str, user: str) -> str:
        from openai import APIStatusError
        models = [m.strip() for m in self.chat_model.split(",") if m.strip()]
        last: Exception | None = None
        for model in models:
            try:
                r = self._retry(lambda: self.client.chat.completions.create(
                    model=model,
                    temperature=0.1,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                ), tries=3)
                self.last_model = model
                return (r.choices[0].message.content or "").strip()
            except APIStatusError as e:
                if e.status_code not in (404, 429, 500, 503):
                    raise
                last = e          # try the next model
        raise last or RuntimeError("no chat model configured")


def from_settings(s) -> OpenAICompatProvider:
    return OpenAICompatProvider(s.api_key, s.base_url, s.chat_model, s.embed_model, s.embed_dims)


class FakeProvider:
    """Deterministic offline provider for tests: bag-of-words hashed embeddings."""

    dim = 256

    def __init__(self, reply: str = "Answer from the docs [1]."):
        self.reply = reply
        self.chat_calls = 0

    def embed(self, texts: list[str], quick: bool = False) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in t.lower().split():
                w = "".join(ch for ch in w if ch.isalnum())
                if w:
                    m[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return normalize(m)

    def chat(self, system: str, user: str) -> str:
        self.chat_calls += 1
        return self.reply
