import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ingest import build_chunks, chunk_text, extract_sections, embed_input, Chunk
from app.main import create_app
from app.providers import FakeProvider
from app.rag import Assistant, Index, cited_numbers, NOT_FOUND_MESSAGE

PAGE = """<html><body><nav><h1>Site nav</h1></nav>
<div class="doc"><h1 id="migrate-issue-fields">Migrate Jira issue fields</h1>
<p>Rewrite each jiraIssueFields module as a jira:customField entry.</p>
<h2 id="configuration">Configuration</h2>
<p>Set <code>migratedFromConnect</code> to <code>true</code> .</p>
<ul><li>Use the same key value.</li><li>Deploy after setting the flag.</li></ul>
<h2 id="limitations">Limitations</h2><p>Some field types cannot be migrated.</p>
<script>bad()</script></div></body></html>"""
URL = "https://example.test/migrate/"


def test_extract_sections_uses_article_and_deep_links():
    s = extract_sections(PAGE, URL)
    assert [x["section"] for x in s] == ["Migrate Jira issue fields", "Configuration", "Limitations"]
    assert s[1]["url"] == URL + "#configuration"
    assert "migratedFromConnect to true." in s[1]["text"]          # stray space before "." removed
    assert "- Use the same key value." in s[1]["text"]
    assert all("bad()" not in x["text"] and "Site nav" not in x["text"] for x in s)


def test_chunk_text_respects_limit_and_overlaps():
    text = "\n".join(f"Paragraph {i} " + "word " * 60 for i in range(20))
    chunks = chunk_text(text, max_chars=800, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 800 + 100 + 1 for c in chunks)
    assert chunks[1][:50] in chunks[0] or chunks[0][-100:].strip()[:20] in chunks[1]


def test_short_text_is_one_chunk():
    assert chunk_text("short") == ["short"]


def test_cited_numbers_parses_groups_and_ignores_out_of_range():
    assert cited_numbers("A [1]. B [2, 3]. C [9].", 4) == [1, 2, 3]


def make_index(provider):
    chunks = [Chunk(i, p["page_title"], p["section"], p["url"], p["text"]) for i, p in
              enumerate(extract_sections(PAGE, URL))]
    vecs = provider.embed([embed_input(c) for c in chunks])
    return Index([c.__dict__ for c in chunks], vecs)


def test_assistant_answers_with_cited_sources():
    p = FakeProvider(reply="Set the flag first [2].")
    a = Assistant(p, make_index(p), top_k=3, min_score=0.1)
    r = a.ask("How do I set migratedFromConnect for issue fields?")
    assert r["found"] is True
    assert [s["n"] for s in r["sources"] if s["cited"]] == [2]


def test_out_of_scope_question_skips_llm():
    p = FakeProvider()
    a = Assistant(p, make_index(p), top_k=3, min_score=0.9)
    r = a.ask("What is the weather in Lahore?")
    assert r["found"] is False and r["answer"] == NOT_FOUND_MESSAGE
    assert p.chat_calls == 0


def test_model_saying_not_in_docs_is_reported_as_not_found():
    p = FakeProvider(reply="NOT_IN_DOCS")
    a = Assistant(p, make_index(p), top_k=3, min_score=0.0)
    assert a.ask("issue fields")["found"] is False


class CountingProvider(FakeProvider):
    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed(self, texts):
        self.embedded += len(texts)
        return super().embed(texts)


def test_embedding_cache_only_embeds_new_or_changed_sections(tmp_path):
    from app.ingest import embed_with_cache
    chunks = [Chunk(i, p["page_title"], p["section"], p["url"], p["text"]) for i, p in
              enumerate(extract_sections(PAGE, URL))]
    p = CountingProvider()
    v1, n1 = embed_with_cache(p, chunks, "fake@256", tmp_path)
    v2, n2 = embed_with_cache(p, chunks, "fake@256", tmp_path)
    assert (n1, n2) == (3, 0) and p.embedded == 3
    assert np.allclose(v1, v2, atol=1e-2)                       # cache stores float16
    chunks[1].text += " Updated by Atlassian."
    _, n3 = embed_with_cache(p, chunks, "fake@256", tmp_path)
    assert n3 == 1


def test_index_rejects_mismatched_vectors():
    with pytest.raises(ValueError):
        Index([{"text": "a"}], np.zeros((2, 4)))


def test_api_ask_health_validation_and_rate_limit():
    # Default limit is 6 questions/minute per IP, so 9 requests must hit a 429.
    p = FakeProvider(reply="Use the same key [1].")
    app = create_app(provider=p, index=make_index(p))
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "ready" and h["chunks"] == 3
        assert c.post("/api/ask", json={"question": "x"}).status_code == 422      # too short
        ok = c.post("/api/ask", json={"question": "issue field key value"})
        assert ok.status_code == 200 and ok.json()["sources"]
        codes = [c.post("/api/ask", json={"question": "issue field key"}).status_code for _ in range(8)]
        assert 429 in codes
        assert c.get("/").status_code == 200
