"""Retrieval + grounded answer generation."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .providers import Provider

SYSTEM_PROMPT = """You answer questions from Atlassian app developers about moving apps from Connect to Forge.

Rules:
- Use ONLY the numbered sources provided. Do not use outside knowledge.
- Cite every claim with its source number in square brackets, e.g. [2]. Cite only sources you used.
- If the sources do not contain the answer, reply exactly: NOT_IN_DOCS
- Be concise and practical: short paragraphs or steps. Keep manifest keys, module names and code in backticks.
- Never invent module names, API names, dates or limits."""

NOT_IN_DOCS = "NOT_IN_DOCS"
NOT_FOUND_MESSAGE = ("I couldn't find this in Atlassian's Connect-to-Forge documentation. "
                     "Try rephrasing, or check the sources below in case they help.")


@dataclass
class Hit:
    chunk: dict
    score: float


TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the and or of to in on for with is are be can my i do does how what which when will your it this that from as by at".split())


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    """Small keyword index. Catches exact product terms (clientKey, Forge Remote) that embeddings blur."""

    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokens(d) for d in docs]
        self.len = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(self.docs) else 1.0
        df: dict[str, int] = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        n = len(self.docs)
        self.idf = {t: float(np.log(1 + (n - f + 0.5) / (f + 0.5))) for t, f in df.items()}
        self.tf = [{t: d.count(t) for t in set(d)} for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = [t for t in tokens(query) if t in self.idf]
        s = np.zeros(len(self.docs), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for t in q:
                f = tf.get(t)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


class Index:
    def __init__(self, chunks: list[dict], vectors: np.ndarray, manifest: dict | None = None):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors are out of sync")
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        self.manifest = manifest or {}
        self.bm25 = BM25([f"{c['page_title']} {c['section']} {c['text']}" for c in chunks])

    @classmethod
    def load(cls, data_dir: Path) -> "Index":
        chunks = json.loads((data_dir / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(data_dir / "embeddings.npy")
        mf = data_dir / "manifest.json"
        manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        return cls(chunks, vectors, manifest)

    @staticmethod
    def exists(data_dir: Path) -> bool:
        return (data_dir / "chunks.json").exists() and (data_dir / "embeddings.npy").exists()

    def search(self, qvec: np.ndarray, k: int, query: str | None = None, rrf_k: int = 60) -> list[Hit]:
        """Vector search, or hybrid (vector + BM25 fused with reciprocal rank fusion) when query text is given.
        Hit.score is always the cosine similarity, so the out-of-scope threshold keeps one meaning."""
        scores = self.vectors @ qvec.reshape(-1)
        if query:
            v_rank = np.empty(len(scores), dtype=np.int64)
            v_rank[np.argsort(-scores)] = np.arange(len(scores))
            kw = self.bm25.scores(query)
            k_rank = np.empty(len(kw), dtype=np.int64)
            k_rank[np.argsort(-kw)] = np.arange(len(kw))
            fused = 1.0 / (rrf_k + v_rank) + np.where(kw > 0, 1.0 / (rrf_k + k_rank), 0.0)
            order = np.argsort(-fused)
        else:
            order = np.argsort(-scores)
        hits: list[Hit] = []
        seen_text: set[str] = set()
        for i in order:
            c = self.chunks[int(i)]
            key = c["text"][:200]
            if key in seen_text:          # identical text from overlapping pages
                continue
            seen_text.add(key)
            hits.append(Hit(c, float(scores[i])))
            if len(hits) == k:
                break
        return hits

    def keyword_search(self, query: str, k: int) -> list[Hit]:
        """BM25 only, with no API call: the fallback when the embedding API is out of quota or down.
        Hit.score is the BM25 score here, not a cosine."""
        kw = self.bm25.scores(query)
        hits: list[Hit] = []
        seen_text: set[str] = set()
        for i in np.argsort(-kw):
            if kw[i] <= 0:
                break
            c = self.chunks[int(i)]
            key = c["text"][:200]
            if key in seen_text:
                continue
            seen_text.add(key)
            hits.append(Hit(c, float(kw[i])))
            if len(hits) == k:
                break
        return hits


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{n}] {h.chunk['page_title']} > {h.chunk['section']}\n{h.chunk['text']}"
              for n, h in enumerate(hits, 1)]
    return "Sources:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    nums = {int(m) for grp in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer) for m in re.findall(r"\d+", grp)}
    return sorted(n for n in nums if 1 <= n <= n_sources)


class Assistant:
    def __init__(self, provider: Provider, index: Index, top_k: int = 6, min_score: float = 0.6, hybrid: bool = True):
        self.provider = provider
        self.index = index
        self.top_k = top_k
        self.min_score = min_score
        self.hybrid = hybrid

    def retrieve(self, question: str, qvec: np.ndarray | None = None) -> list[Hit]:
        if qvec is None:
            qvec = self.provider.embed([question])[0]
        return self.index.search(qvec, self.top_k, question if self.hybrid else None)

    def best_cosine(self, qvec: np.ndarray) -> float:
        return float((self.index.vectors @ qvec.reshape(-1)).max())

    def find(self, query: str) -> dict:
        """Retrieval only, for the MCP tool: the visitor's own model (through AI Connect) writes the answer,
        so this never calls the chat model. Hybrid search when one quick embedding call works; keyword search
        when it fails, so the docs stay searchable after the free embedding quota runs out."""
        try:
            qvec = self.provider.embed([query], quick=True)[0]
        except Exception:
            hits = self.index.keyword_search(query, self.top_k)
            return {"mode": "keyword", "hits": hits, "weak": not hits}
        hits = self.retrieve(query, qvec)
        best = self.best_cosine(qvec) if hits else 0.0
        return {"mode": "hybrid", "hits": hits, "weak": best < self.min_score}

    def ask(self, question: str) -> dict:
        qvec = self.provider.embed([question])[0]
        hits = self.retrieve(question, qvec)
        sources = [{"n": n, "title": h.chunk["page_title"], "section": h.chunk["section"],
                    "url": h.chunk["url"], "score": round(h.score, 3), "cited": False}
                   for n, h in enumerate(hits, 1)]
        best = self.best_cosine(qvec) if hits else 0.0
        if best < self.min_score:
            # Out of scope: skip the LLM call entirely (saves quota, avoids made-up answers).
            return {"answer": NOT_FOUND_MESSAGE, "found": False, "sources": sources[:3], "best_score": round(best, 3)}

        answer = self.provider.chat(SYSTEM_PROMPT, build_user_prompt(question, hits))
        if not answer or answer.strip().startswith(NOT_IN_DOCS):
            return {"answer": NOT_FOUND_MESSAGE, "found": False, "sources": sources[:3], "best_score": round(best, 3)}

        used = cited_numbers(answer, len(hits))
        for s in sources:
            s["cited"] = s["n"] in used
        return {"answer": answer, "found": True, "sources": sources, "best_score": round(best, 3)}
