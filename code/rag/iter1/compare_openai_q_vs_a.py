"""text-embedding-3-small: index-eenheid test (validatie, dense-only FAISS, HR@k).

Zelfde protocol als de andere Q-vs-A-tests in iter1.
Concat + query-vectoren: quality_check_cache/azure_small.
Nieuw zijn losse vragen + losse antwoorden.

Output: experiments/iter1_embeddings/representation/openai_q_vs_a/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import rag.config 

import numpy as np

from rag.config import CLEANED_CSV, ITER1_EMBEDDINGS_DIR
from rag.iter1.compare_embeddings import (
    VALIDATION_CSV,
    _embed_azure,
    _l2_normalize,
    _load_corpus_df,
    _load_validation,
    _print_table,
    build_faiss_index,
    hit_rate_at_k,
)

OUT_DIR = ITER1_EMBEDDINGS_DIR / "representation" / "openai_q_vs_a"
AZURE_CACHE = ITER1_EMBEDDINGS_DIR / "quality_check_cache" / "azure_small"
CORPUS_JSONL = AZURE_CACHE / "corpus.jsonl"
QUERIES_JSON = AZURE_CACHE / "queries.json"
KS = [1, 3, 5]
PARAMS = "API"
LABEL_PREFIX = "text-embedding-3-small"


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
        "corpus_dim": 1536,
        "n_corpus": n_corpus,
        "n_queries_exact": n_q,
        "n_queries_paraphrase": n_p,
        "elapsed_s": round(elapsed, 1),
        "status": "ok",
    }


def _load_concat_cache(path: Path, corpus_src: list[int]) -> np.ndarray:
    by_src: dict[int, list[float]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            by_src[int(rec["source_idx"])] = rec["embedding"]
    missing = [s for s in corpus_src if s not in by_src]
    if missing:
        raise RuntimeError(f"azure_small corpus.jsonl mist source_idx {missing[:5]!r}")
    return _l2_normalize(
        np.asarray([by_src[s] for s in corpus_src], dtype=np.float32)
    )


def _load_query_cache(path: Path, val_df) -> tuple[np.ndarray, list[int], np.ndarray, list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    exact_csv = [
        (str(r["Vraag"]).strip(), int(r["source_idx"])) for _, r in val_df.iterrows()
    ]
    para_csv = [
        (str(r["Vraag_parafrase"]).strip(), int(r["source_idx"]))
        for _, r in val_df.iterrows()
    ]
    exact_c = [
        (x["query"].strip(), int(x["source_idx"])) for x in data["queries"]["exact"]
    ]
    para_c = [
        (x["query"].strip(), int(x["source_idx"]))
        for x in data["queries"]["paraphrase"]
    ]
    if exact_c != exact_csv or para_c != para_csv:
        raise RuntimeError(
            "azure_small queries.json komt niet overeen met windenergie_validation.csv"
        )

    def _mat(items: list[dict]) -> np.ndarray:
        return _l2_normalize(
            np.asarray([i["embedding"] for i in items], dtype=np.float32)
        )

    exact_src = [int(x["source_idx"]) for x in data["queries"]["exact"]]
    para_src = [int(x["source_idx"]) for x in data["queries"]["paraphrase"]]
    return (
        _mat(data["queries"]["exact"]),
        exact_src,
        _mat(data["queries"]["paraphrase"]),
        para_src,
    )


def main() -> None:
    if not CORPUS_JSONL.is_file() or not QUERIES_JSON.is_file():
        print(f"Thesis-cache ontbreekt: {AZURE_CACHE}", file=sys.stderr)
        sys.exit(1)

    df_corpus = _load_corpus_df(CLEANED_CSV)
    questions = df_corpus["Vraag"].astype(str).str.strip().tolist()
    answers = df_corpus["Antwoord"].astype(str).str.strip().tolist()
    corpus_src = (
        [int(v) for v in df_corpus["source_idx"].tolist()]
        if "source_idx" in df_corpus.columns
        else list(range(len(questions)))
    )
    val_df = _load_validation(VALIDATION_CSV)

    print("Thesis azure_small cache laden …", file=sys.stderr, flush=True)
    concat_vecs = _load_concat_cache(CORPUS_JSONL, corpus_src)
    exact_vecs, exact_src, para_vecs, para_src = _load_query_cache(QUERIES_JSON, val_df)
    n_q, n_p = len(exact_src), len(para_src)
    if concat_vecs.shape[1] != 1536:
        raise RuntimeError(f"Onverwachte dim {concat_vecs.shape[1]}, verwacht 1536")

    t0 = time.time()
    print("Vragen embedden (Azure text-embedding-3-small) …", file=sys.stderr, flush=True)
    q_vecs = _embed_azure(questions)
    print("Antwoorden embedden (Azure text-embedding-3-small) …", file=sys.stderr, flush=True)
    a_vecs = _embed_azure(answers)
    embed_s = time.time() - t0

    sep_vecs = np.vstack([q_vecs, a_vecs])
    sep_src = corpus_src + corpus_src

    results: dict[str, dict] = {}

    t = time.time()
    idx = build_faiss_index(concat_vecs)
    results["qa_concat"] = _row(
        f"{LABEL_PREFIX} Q+A concat",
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
        f"{LABEL_PREFIX} question only",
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
        f"{LABEL_PREFIX} answer only",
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
        f"{LABEL_PREFIX} Q and A separate",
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
        "model": "text-embedding-3-small",
        "experiment": "openai_q_vs_a",
        "corpus_dim": int(q_vecs.shape[1]),
        "concat_cache": str(CORPUS_JSONL),
        "query_cache": str(QUERIES_JSON),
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
        "validation_csv": str(VALIDATION_CSV),
        "concat_cache": str(CORPUS_JSONL),
        "query_cache": str(QUERIES_JSON),
        "n_corpus": len(corpus_src),
        "n_queries_exact": n_q,
        "n_queries_paraphrase": n_p,
        "embed_elapsed_s": round(embed_s, 1),
        "protocol": {
            "index": "FAISS IndexFlatIP",
            "retrieval": "dense-only",
            "hit_detection": "source_idx via corpus row mapping",
            "qa_separate_hit": "unique source_idx at k",
            "concat_and_queries": "reused thesis azure_small cache",
            "new_embeddings": "question-only and answer-only via Azure .env",
        },
        "models": results,
    }
    cmp_path = OUT_DIR / "comparison.json"
    cmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultaten: {cmp_path}")
    print(f"Vectoren:   {vec_path}")


if __name__ == "__main__":
    main()
