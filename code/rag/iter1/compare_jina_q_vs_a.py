"""Jina v4: index-eenheid test (validatie, dense-only FAISS, HR@k).

Rijen (zelfde protocol als de andere Q-vs-A-tests in iter1):
  qa_concat     — Vraag+Antwoord als één vector (hergebruik jina_v4_embeddings.json)
  question_only — alleen de vraag
  answer_only   — alleen het antwoord
  qa_separate   — vraag-vector én antwoord-vector, hit op unieke source_idx

Queries worden hergebruikt. Nieuw via API: losse vragen + losse antwoorden.
Output: experiments/iter1_embeddings/representation/jina_q_vs_a/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import rag.config  # noqa: F401

import numpy as np

from rag.config import CLEANED_CSV, ITER1_EMBEDDINGS_DIR
from rag.iter1.compare_embeddings import (
    _l2_normalize,
    _load_corpus_df,
    _print_table,
    build_faiss_index,
    hit_rate_at_k,
)
from rag.iter1.compare_jina_embeddings import PARAMS, _embed_jina

OUT_DIR = ITER1_EMBEDDINGS_DIR / "representation" / "jina_q_vs_a"
CACHED_JSON = ITER1_EMBEDDINGS_DIR / "models" / "jina_v4_embeddings.json"
KS = [1, 3, 5]


def _hit_rate_unique_source(
    query_vecs: np.ndarray,
    gold_src: list[int],
    index,
    corpus_src: list[int],
    k: int,
) -> float:
    n_vec = int(index.ntotal)
    fetch = min(n_vec, max(k * 10, k))
    hits = 0
    for q_vec, src in zip(query_vecs, gold_src):
        _, ids = index.search(q_vec.reshape(1, -1), fetch)
        seen: list[int] = []
        for pos in ids[0]:
            if int(pos) < 0:
                continue
            s = corpus_src[int(pos)]
            if s not in seen:
                seen.append(s)
            if len(seen) >= k:
                break
        if src in seen:
            hits += 1
    return hits / len(gold_src) if gold_src else 0.0


def _hr_block(query_vecs, gold_src, index, corpus_src, *, unique: bool) -> dict[int, float]:
    fn = _hit_rate_unique_source if unique else hit_rate_at_k
    return {k: fn(query_vecs, gold_src, index, corpus_src, k) for k in KS}


def _row(label: str, hr_exact, hr_para, n_corpus: int, n_q: int, n_p: int, elapsed: float) -> dict:
    return {
        "label": label,
        "params": PARAMS,
        "hit_rate_exact": hr_exact,
        "hit_rate_paraphrase": hr_para,
        "corpus_dim": 2048,
        "n_corpus": n_corpus,
        "n_queries_exact": n_q,
        "n_queries_paraphrase": n_p,
        "elapsed_s": round(elapsed, 1),
        "status": "ok",
    }


def main() -> None:
    if not CACHED_JSON.is_file():
        print(f"Cache ontbreekt: {CACHED_JSON}", file=sys.stderr)
        sys.exit(1)

    print("Cache laden …", file=sys.stderr, flush=True)
    cached = json.loads(CACHED_JSON.read_text(encoding="utf-8"))
    df_corpus = _load_corpus_df(CLEANED_CSV)
    questions = df_corpus["Vraag"].astype(str).str.strip().tolist()
    answers = df_corpus["Antwoord"].astype(str).str.strip().tolist()
    corpus_src = (
        [int(v) for v in df_corpus["source_idx"].tolist()]
        if "source_idx" in df_corpus.columns
        else list(range(len(questions)))
    )

    concat_by_src = {
        int(r["source_idx"]): r["embedding"] for r in cached["corpus"]
    }
    missing = [s for s in corpus_src if s not in concat_by_src]
    if missing:
        raise RuntimeError(f"Cache mist source_idx {missing[:5]!r} …")
    concat_vecs = _l2_normalize(
        np.asarray([concat_by_src[s] for s in corpus_src], dtype=np.float32)
    )

    def _qset(name: str) -> tuple[np.ndarray, list[int]]:
        items = cached["queries"][name]
        vecs = _l2_normalize(
            np.asarray([i["embedding"] for i in items], dtype=np.float32)
        )
        src = [int(i["source_idx"]) for i in items]
        return vecs, src

    exact_vecs, exact_src = _qset("exact")
    para_vecs, para_src = _qset("paraphrase")
    n_q, n_p = len(exact_src), len(para_src)

    t0 = time.time()
    print("Vragen embedden (retrieval.passage) …", file=sys.stderr, flush=True)
    q_vecs = _embed_jina(questions, task="retrieval.passage")
    print("Antwoorden embedden (retrieval.passage) …", file=sys.stderr, flush=True)
    a_vecs = _embed_jina(answers, task="retrieval.passage")
    embed_s = time.time() - t0

    sep_vecs = np.vstack([q_vecs, a_vecs])
    sep_src = corpus_src + corpus_src

    results: dict[str, dict] = {}

    t = time.time()
    idx = build_faiss_index(concat_vecs)
    results["qa_concat"] = _row(
        "jina-v4 Q+A concat",
        _hr_block(exact_vecs, exact_src, idx, corpus_src, unique=False),
        _hr_block(para_vecs, para_src, idx, corpus_src, unique=False),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    t = time.time()
    idx = build_faiss_index(q_vecs)
    results["question_only"] = _row(
        "jina-v4 question only",
        _hr_block(exact_vecs, exact_src, idx, corpus_src, unique=False),
        _hr_block(para_vecs, para_src, idx, corpus_src, unique=False),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    t = time.time()
    idx = build_faiss_index(a_vecs)
    results["answer_only"] = _row(
        "jina-v4 answer only",
        _hr_block(exact_vecs, exact_src, idx, corpus_src, unique=False),
        _hr_block(para_vecs, para_src, idx, corpus_src, unique=False),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    t = time.time()
    idx = build_faiss_index(sep_vecs)
    results["qa_separate"] = _row(
        "jina-v4 Q and A separate",
        _hr_block(exact_vecs, exact_src, idx, sep_src, unique=True),
        _hr_block(para_vecs, para_src, idx, sep_src, unique=True),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    _print_table(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vectors = {
        "model": "jina-embeddings-v4",
        "experiment": "jina_q_vs_a",
        "corpus_dim": int(q_vecs.shape[1]),
        "questions": [
            {
                "source_idx": int(corpus_src[i]),
                "text": questions[i],
                "embedding": q_vecs[i].tolist(),
            }
            for i in range(len(questions))
        ],
        "answers": [
            {
                "source_idx": int(corpus_src[i]),
                "text": answers[i],
                "embedding": a_vecs[i].tolist(),
            }
            for i in range(len(answers))
        ],
    }
    vec_path = OUT_DIR / "vectors.json"
    vec_path.write_text(json.dumps(vectors, ensure_ascii=False), encoding="utf-8")

    payload = {
        "k_values": KS,
        "corpus_csv": str(CLEANED_CSV),
        "cached_queries": str(CACHED_JSON),
        "n_corpus": len(corpus_src),
        "n_queries_exact": n_q,
        "n_queries_paraphrase": n_p,
        "embed_elapsed_s": round(embed_s, 1),
        "protocol": {
            "index": "FAISS IndexFlatIP",
            "retrieval": "dense-only",
            "hit_detection": "source_idx via corpus row mapping",
            "qa_separate_hit": "unique source_idx at k",
        },
        "models": results,
    }
    cmp_path = OUT_DIR / "comparison.json"
    cmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultaten: {cmp_path}")
    print(f"Vectoren:   {vec_path}")


if __name__ == "__main__":
    main()
