"""Build the knowledge base: fetch Atlassian's public Connect->Forge docs, split them by
section, embed the chunks and save the index to data/.

Run: python -m app.ingest
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
from bs4 import BeautifulSoup, Tag

from .config import settings
from .providers import Provider, from_settings

USER_AGENT = "forge-migration-assistant/1.0 (+https://github.com/idrees-raza-mi/forge-migration-assistant)"
HEADINGS = ("h1", "h2", "h3")


@dataclass
class Chunk:
    id: int
    page_title: str
    section: str
    url: str          # deep link: page URL + #section-anchor
    text: str


def read_sources() -> list[str]:
    lines = settings.sources_file.read_text(encoding="utf-8-sig").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def _clean(s: str) -> str:
    s = re.sub(r"[ \t ]+", " ", s)
    s = re.sub(r" ([.,;:!?)])", r"\1", s)   # inline <code> leaves "true ." -> "true."
    s = re.sub(r"\( ", "(", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


def extract_sections(html: str, url: str) -> list[dict]:
    """Return [{page_title, section, url, text}] for the article body of one docs page."""
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript", "svg", "button", "nav"]):
        t.decompose()
    h1 = soup.find("h1", id=True)
    if h1 is None:
        return []
    # The article container is the closest ancestor of the h1 that also holds the h2 sections.
    body: Tag = h1.parent
    while body.parent is not None and not body.find("h2") and body.name != "body":
        body = body.parent
    page_title = h1.get_text(" ", strip=True)

    sections: list[dict] = []
    current = {"section": page_title, "anchor": h1.get("id", ""), "parts": []}

    def flush():
        text = _clean("\n".join(current["parts"]))
        if text:
            sections.append({
                "page_title": page_title,
                "section": current["section"],
                "url": url + ("#" + current["anchor"] if current["anchor"] else ""),
                "text": text,
            })

    started = False
    for el in body.find_all([*HEADINGS, "p", "li", "pre", "td", "th", "blockquote"]):
        if el is h1:
            started = True
            continue
        if not started:
            continue
        if el.name in HEADINGS:
            flush()
            current = {"section": el.get_text(" ", strip=True), "anchor": el.get("id", ""), "parts": []}
        elif el.name in ("p", "li", "pre", "td", "th", "blockquote"):
            # Skip elements nested inside another collected block to avoid duplicates.
            if el.find_parent(["li", "pre", "td", "th", "blockquote"]):
                continue
            txt = el.get_text(" ", strip=True) if el.name != "pre" else el.get_text()
            if txt:
                current["parts"].append(("- " if el.name == "li" else "") + txt)
    flush()
    return sections


def chunk_text(text: str, max_chars: int = 1600, overlap: int = 200) -> list[str]:
    """Split on paragraph boundaries; long paragraphs are hard-split. Adjacent chunks overlap."""
    if len(text) <= max_chars:
        return [text]
    paras = [p for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > max_chars:
            head, p = p[:max_chars], p[max_chars - overlap:]
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(head)
        if len(cur) + len(p) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p
        else:
            cur = (cur + "\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def build_chunks(pages: list[tuple[str, str]]) -> list[Chunk]:
    out: list[Chunk] = []
    for url, html in pages:
        for s in extract_sections(html, url):
            for piece in chunk_text(s["text"]):
                out.append(Chunk(len(out), s["page_title"], s["section"], s["url"], piece))
    return out


def embed_input(c: Chunk) -> str:
    return f"{c.page_title} > {c.section}\n{c.text}"


def save_index(chunks: list[Chunk], vectors: np.ndarray, model: str, n_pages: int) -> None:
    d = settings.data_dir
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "embeddings.npy", vectors.astype(np.float32))
    (d / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks], ensure_ascii=False), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps({
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embed_model": model, "pages": n_pages, "chunks": len(chunks), "dim": int(vectors.shape[1]),
    }, indent=2), encoding="utf-8")


def fetch_pages(urls: list[str], max_age_hours: float = 24) -> list[tuple[str, str]]:
    """Fetch docs pages, reusing a local cache for up to max_age_hours (polite to Atlassian, faster re-runs)."""
    from concurrent.futures import ThreadPoolExecutor

    cache = settings.data_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True) as http:
        def get(u: str) -> tuple[str, str]:
            f = cache / (hashlib.sha1(u.encode()).hexdigest() + ".html")
            if f.exists() and time.time() - f.stat().st_mtime < max_age_hours * 3600:
                return u, f.read_text(encoding="utf-8")
            r = http.get(u)
            r.raise_for_status()
            f.write_text(r.text, encoding="utf-8")
            print(f"fetched {u} ({len(r.text) // 1024} KB)")
            return u, r.text

        # A few parallel requests (polite, and fast enough for a serverless cold start).
        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(get, urls))   # map keeps sources.txt order


def chunk_key(model: str, text: str) -> str:
    return hashlib.sha1(f"{model}\n{text}".encode("utf-8")).hexdigest()


def load_cache(cache_dir: Path) -> dict[str, np.ndarray]:
    keys_f, vecs_f = cache_dir / "keys.json", cache_dir / "vectors.npy"
    if not (keys_f.exists() and vecs_f.exists()):
        return {}
    keys = json.loads(keys_f.read_text(encoding="utf-8"))
    vecs = np.load(vecs_f)
    return dict(zip(keys, vecs)) if len(keys) == len(vecs) else {}


def save_cache(cache_dir: Path, keys: list[str], vectors: np.ndarray) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "keys.json").write_text(json.dumps(keys), encoding="utf-8")
        np.save(cache_dir / "vectors.npy", vectors.astype(np.float16))   # half precision: plenty for cosine search
    except OSError as e:
        print(f"embedding cache not saved (read-only filesystem?): {e}")


def embed_with_cache(provider, chunks: list[Chunk], model_tag: str, cache_dir: Path) -> tuple[np.ndarray, int]:
    """Reuse cached vectors for unchanged sections; embed only new or edited ones.
    `provider` may be a zero-argument factory, so no API key is needed when everything is cached."""
    cache = load_cache(cache_dir)
    texts = [embed_input(c) for c in chunks]
    keys = [chunk_key(model_tag, t) for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in cache]
    if missing:
        if callable(provider) and not hasattr(provider, "embed"):
            provider = provider()
        print(f"embedding {len(missing)} new/changed chunks ({len(chunks) - len(missing)} reused from cache)")
        new_vecs = provider.embed([texts[i] for i in missing])
        for i, v in zip(missing, new_vecs):
            cache[keys[i]] = v
    vectors = np.stack([np.asarray(cache[k], dtype=np.float32) for k in keys])
    if missing or len(cache) != len(keys):
        save_cache(cache_dir, keys, vectors)   # also prunes sections that no longer exist
    return vectors, len(missing)


def run(provider: Provider | None = None) -> dict:
    urls = read_sources()
    pages = fetch_pages(urls)
    chunks = build_chunks(pages)
    if not chunks:
        raise RuntimeError("No content extracted; the docs page layout may have changed")
    if provider is None:
        model_tag = f"{settings.embed_model}@{settings.embed_dims}"
        source = lambda: from_settings(settings)      # created only if something needs embedding
    else:
        model_tag = f"{getattr(provider, 'embed_model', 'fake')}@{getattr(provider, 'embed_dims', '')}"
        source = provider
    vectors, embedded = embed_with_cache(source, chunks, model_tag, settings.cache_dir)
    save_index(chunks, vectors, model_tag, len(pages))
    summary = {"pages": len(pages), "chunks": len(chunks), "newly_embedded": embedded}
    print("index built:", summary)
    return summary


if __name__ == "__main__":
    run()
