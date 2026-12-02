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

**Live:** [forge-migration-assistant.vercel.app](https://forge-migration-assistant.vercel.app) · Built with FastAPI, the OpenAI Python SDK (running Gemini through its OpenAI-compatible API), NumPy and BM25.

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
pytest -q                                               # 10 offline tests, no API key needed
python -m evals.run_eval --answers                      # reproduce the results table
```

## Deploy

- **Vercel (serverless, free Hobby plan):** import the repo and set `GEMINI_API_KEY`. Vercel detects the FastAPI app in `app/main.py` and routes every path to it (no `vercel.json` needed). On a cold start the first request fetches the docs in parallel and loads vectors from the committed cache (about 10s, 0 embedding calls), then the instance stays warm.
- **Any Docker host** (Cloud Run, Render, Fly.io): the [`Dockerfile`](Dockerfile) builds the index into the image at build time, with no API key needed, so containers start instantly. [`render.yaml`](render.yaml) is a ready Render blueprint.

## Project layout

```
app/ingest.py     fetch docs, extract sections, chunk, embed with cache
app/rag.py        BM25 + vector hybrid search, grounded prompt, citation parsing
app/providers.py  OpenAI-compatible provider (Gemini/OpenAI) + fake provider for tests
app/main.py       FastAPI API, rate limiting, health check
static/           single-page UI
evals/            question set, eval script, latest results
index/            committed embedding cache (vectors only)
```

## Notes

Unofficial project, not affiliated with Atlassian. Documentation content belongs to Atlassian and is linked, not redistributed. Always confirm details in the linked docs.

Built by [Idrees Raza](https://www.linkedin.com/in/idrees-raza), founder of [Arcvale Apps](https://arcvale.app). Code is MIT licensed.
