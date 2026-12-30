---
title: Forge Migration Assistant
emoji: 🔁
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Forge Migration Assistant

Ask questions about moving an Atlassian app from **Connect to Forge** and get answers grounded **only** in Atlassian's public migration docs, with a link to the exact section behind every claim.

Atlassian is ending support for Connect, so hundreds of Marketplace vendors have to move their apps to Forge. The official guidance is spread across 30+ pages. This tool searches all of them and answers in one place.

**Live:** [forge.arcvale.app](https://forge.arcvale.app) · Built with FastAPI, the OpenAI Python SDK (running Gemini through its OpenAI-compatible API), NumPy and BM25.

![Answer with cited sources](docs/screenshot.png)

## Results

Measured with [`evals/run_eval.py`](evals/run_eval.py) on 20 real migration questions plus 2 off-topic ones ([full table](evals/results.md)):

| Metric | Vector only | Hybrid (vector + BM25) |
|---|---|---|
| Right doc page retrieved (top 6) | 90% | **95%** |
| Right doc page ranked first | **85%** | 75% |
| MRR | **0.87** | 0.82 |
| Generated answers citing the expected page | | **8 / 8** |
| Off-topic questions refused without calling the LLM | 2 / 2 | 2 / 2 |

The app uses **hybrid** search: the model reads all 6 retrieved sections, so getting the right page *into* the set matters more than ranking it first. The trade-off is shown above rather than hidden.

## How it works

```mermaid
flowchart LR
  A[sources.txt<br/>33 Atlassian doc URLs] --> B[Fetch + extract<br/>article sections, deep links]
  B --> C[Chunk by heading<br/>278 sections]
  C --> D{Embedding cache<br/>hash of section text}
  D -- unchanged --> E[Reuse vector]
  D -- new or edited --> F[Embed<br/>gemini-embedding-001, 768d]
  E & F --> G[(Index)]
  Q[Question] --> H[Embed question]
  H --> I[Hybrid search<br/>cosine + BM25, RRF]
  G --> I
  I --> J{Best cosine >= 0.6?}
  J -- no --> K[Not in docs<br/>no LLM call]
  J -- yes --> L[LLM answers from<br/>numbered sources only]
  L --> M[Answer + citations<br/>linked to exact sections]
```

## Ask with your own AI (MCP + AI Connect)

The page has a second way to ask: a chat that answers on the visitor's own ChatGPT, Claude or Gemini account, through [TensorPass AI Connect](https://github.com/tensorpass/aiconnect). The model is the visitor's; the docs search stays on this server, exposed as an MCP tool.

```mermaid
flowchart LR
  V[Visitor's AI<br/>ChatGPT, Claude, Gemini] <--> W[AI Wallet<br/>in the browser]
  W <--> P[Chat on the page<br/>aiconnect-chat]
  P -- tools/call search_forge_docs --> M[/api/mcp<br/>stateless MCP/]
  M --> S[Hybrid search<br/>or keyword-only fallback]
  S --> G[(Index)]
```

- **No chat-model quota.** The MCP tool only searches. The visitor's model reads the sections and writes the answer, so these answers cost this site no LLM calls.
- **Still works when the free quota is gone.** The tool tries one quick embedding call (8 s, no retries) for hybrid search and falls back to BM25 when it fails. When the site's own Ask hits its daily cap or the provider fails, the page offers the visitor's own AI and opens the chat.
- **Small, stateless MCP server.** [`app/mcp.py`](app/mcp.py) answers JSON-RPC over Streamable HTTP with plain JSON: `initialize`, `ping`, `tools/list` and one read-only tool. No session, a 16 KB body cap and its own per-IP limit (30/minute). It is tested with the official MCP TypeScript client that AI Connect uses.
- **Light on the page.** The loader is under 10 KB, pinned to one release with Subresource Integrity, and fetches the chat only when the visitor reaches for it.
- **Site key from the environment.** Set `TENSORPASS_SITE_KEY` (public, starts with `tpk_`) to turn on TensorPass's free answers and sign-in. The app also serves `tensorpass-key=<key>` at `/.well-known/tensorpass-site.txt`, the line TensorPass checks before it lists a site in Explore. Without a key, the chat works for visitors who have AI Wallet and that address returns 404.

## Engineering decisions

- **Section-level deep links.** Pages are split at their `h1`/`h2`/`h3` headings, keeping each heading's anchor, so a citation opens the exact paragraph, not just the page.
- **Incremental embedding cache.** Each section's vector is stored under a hash of its text ([`index/`](index/)). A rebuild re-embeds only sections Atlassian changed, so a server restart costs about 0 API calls instead of 278. Only the vectors are committed; the docs' text is fetched fresh and never stored in this repo.
- **Hybrid retrieval.** Embeddings blur exact product terms like `clientKey` or "Forge Remote". A small BM25 index catches them, and reciprocal rank fusion merges the two rankings.
- **Refuse instead of guess.** If no section scores at least 0.6 cosine similarity (calibrated on the eval set: real questions scored 0.69 or more, off-topic ones about 0.48), the app says so and never calls the LLM. The prompt also tells the model to reply `NOT_IN_DOCS` when the sources don't answer the question.
- **Free-tier aware.** Embedding batches stay under Gemini's 100 requests/minute limit, 429s wait exactly as long as the API says, and chat falls back to a second model when one is overloaded.
- **Abuse protection.** Per-IP rate limit (6 questions/minute) and a global daily cap, so a public demo can't drain the API quota.
- **Provider-agnostic.** All model calls go through the OpenAI SDK. Switching to OpenAI is a configuration change (see `.env.example`).

## Run locally

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env                                    # add a free key from https://aistudio.google.com/apikey
python -m app.ingest                                    # fetch docs + build index (reuses cached vectors)
uvicorn app.main:app --reload                           # http://localhost:8000
pytest -q                                               # 29 offline tests, no API key needed
python -m evals.run_eval --answers                      # reproduce the results table
```

## Deploy

- **Vercel (serverless, free Hobby plan):** import the repo and set `GEMINI_API_KEY` (and `TENSORPASS_SITE_KEY` for the AI Connect chat). With a custom domain, set `CANONICAL_HOST` to it and `REDIRECT_HOSTS` to the old `*.vercel.app` name: those requests get a 308 redirect, path and query kept, so the site key is used on one domain only. Vercel detects the FastAPI app in `app/main.py` and routes every path to it (no `vercel.json` needed). On a cold start the first request fetches the docs in parallel and loads vectors from the committed cache (about 10s, 0 embedding calls), then the instance stays warm.
- **Any Docker host** (Cloud Run, Render, Fly.io): the [`Dockerfile`](Dockerfile) builds the index into the image at build time, with no API key needed, so containers start instantly. [`render.yaml`](render.yaml) is a ready Render blueprint.

## Project layout

```
app/ingest.py     fetch docs, extract sections, chunk, embed with cache
app/rag.py        BM25 + vector hybrid search, grounded prompt, citation parsing
app/providers.py  OpenAI-compatible provider (Gemini/OpenAI) + fake provider for tests
app/main.py       FastAPI API, rate limiting, health check
app/mcp.py        MCP server (docs search tool) for the AI Connect chat
static/           single-page UI
evals/            question set, eval script, latest results
index/            committed embedding cache (vectors only)
```

## Notes

Unofficial project, not affiliated with Atlassian. Documentation content belongs to Atlassian and is linked, not redistributed. Always confirm details in the linked docs.

Built by [Idrees Raza](https://www.linkedin.com/in/idrees-raza), founder of [Arcvale Apps](https://arcvale.app). Code is MIT licensed.
