"""Measure retrieval quality and out-of-scope handling on a fixed question set.

python -m evals.run_eval            # retrieval only: vector vs hybrid (one embedding call per question)
python -m evals.run_eval --answers  # also generate answers and check that they cite the expected page
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

from app.config import settings
from app.providers import from_settings
from app.rag import Assistant, Index

HERE = Path(__file__).parent


def rank_of(hits, expect: str):
    return next((n for n, h in enumerate(hits, 1) if expect in h.chunk["url"]), None)


def metrics(ranks: list, k: int) -> dict:
    n = len(ranks)
    return {"hit1": sum(r == 1 for r in ranks) / n,
            "hitk": sum(r is not None for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n,
            "h1n": sum(r == 1 for r in ranks), "hkn": sum(r is not None for r in ranks), "n": n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true")
    args = ap.parse_args()

    provider = from_settings(settings)
    index = Index.load(settings.data_dir)
    a = Assistant(provider, index, settings.top_k, settings.min_score)
    items = [json.loads(l) for l in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    in_scope = [i for i in items if i["expect"]]
    out_scope = [i for i in items if not i["expect"]]
    k = settings.top_k

    rows, vec_ranks, hyb_ranks = [], [], []
    for it in in_scope:
        qvec = provider.embed([it["q"]])[0]
        v = rank_of(index.search(qvec, k), it["expect"])
        h = rank_of(index.search(qvec, k, it["q"]), it["expect"])
        vec_ranks.append(v); hyb_ranks.append(h)
        rows.append((it["q"], v, h, a.best_cosine(qvec)))
        time.sleep(0.3)

    refused = 0
    for it in out_scope:
        best = a.best_cosine(provider.embed([it["q"]])[0])
        refused += best < settings.min_score
        rows.append((it["q"], "refused" if best < settings.min_score else "ANSWERED", "", best))

    mv, mh = metrics(vec_ranks, k), metrics(hyb_ranks, k)
    lines = [f"# Eval results ({date.today()})", "",
             f"Index: {index.manifest.get('pages')} pages, {len(index.chunks)} chunks, "
             f"embeddings `{index.manifest.get('embed_model')}`, top_k={k}, out-of-scope threshold={settings.min_score}", "",
             "| Metric | Vector only | Hybrid (vector + BM25, RRF) |", "|---|---|---|",
             f"| Hit@1: right page ranked first | {mv['hit1']:.0%} ({mv['h1n']}/{mv['n']}) | {mh['hit1']:.0%} ({mh['h1n']}/{mh['n']}) |",
             f"| Hit@{k}: right page retrieved | {mv['hitk']:.0%} ({mv['hkn']}/{mv['n']}) | {mh['hitk']:.0%} ({mh['hkn']}/{mh['n']}) |",
             f"| MRR | {mv['mrr']:.2f} | {mh['mrr']:.2f} |",
             f"| Off-topic questions refused without calling the LLM | {refused}/{len(out_scope)} | {refused}/{len(out_scope)} |"]

    if args.answers:
        cited_ok, tried = 0, 0
        for it in in_scope[:8]:
            r = a.ask(it["q"])
            tried += 1
            cited_ok += bool(r["found"] and any(s["cited"] and it["expect"] in s["url"] for s in r["sources"]))
            time.sleep(6)  # free-tier friendly
        lines.append(f"| Generated answers that cite the expected page (first {tried}) | | {cited_ok}/{tried} |")

    lines += ["", "| Question | Rank (vector) | Rank (hybrid) | Best cosine |", "|---|---|---|---|"]
    lines += [f"| {q} | {v if v is not None else 'miss'} | {h if h is not None else ('miss' if h != '' else '')} | {s:.3f} |"
              for q, v, h, s in rows]
    out = "\n".join(lines) + "\n"
    (HERE / "results.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
