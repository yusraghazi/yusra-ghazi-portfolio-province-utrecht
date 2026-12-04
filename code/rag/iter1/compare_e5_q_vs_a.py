"""Iteratie 1: multilingual-e5-large-instruct, vraag versus antwoord als index.

Zelfde dense-only FAISS-vergelijking als de Jina- en OpenAI-tests, op de
validatieset. Concat- en queryvectoren komen uit quality_check_cache/e5.
Alleen losse vragen en antwoorden worden opnieuw als passage geëmbed
(zonder queryinstructie).

Output: experiments/iter1_embeddings/representation/e5_q_vs_a/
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
    MODEL_REGISTRY,
    VALIDATION_CSV,
    _l2_normalize,
    _load_corpus_df,
    _load_validation,
    _print_table,
    build_faiss_index,
    hit_rate_at_k,
)

OUT_DIR = ITER1_EMBEDDINGS_DIR / "representation" / "e5_q_vs_a"
E5_CACHE = ITER1_EMBEDDINGS_DIR / "quality_check_cache" / "e5"
CORPUS_JSONL = E5_CACHE / "corpus.jsonl"
QUERIES_JSON = E5_CACHE / "queries.json"
KS = [1, 3, 5]
PARAMS = MODEL_REGISTRY["e5"]["params"]
MODEL_NAME = MODEL_REGISTRY["e5"]["hf_name"]
LABEL_PREFIX = MODEL_REGISTRY["e5"]["label"]
DIMENSION = 1024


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
            source_idx = corpus_src[int(pos)]
            if source_idx not in seen:
                seen.append(source_idx)
            if len(seen) >= k:
                break
        if src in seen:
            hits += 1
    return hits / len(gold_src) if gold_src else 0.0


def _hr_block(
    query_vecs: np.ndarray,
    gold_src: list[int],
    index,
    corpus_src: list[int],
    *,
    unique: bool,
) -> dict[int, float]:
    fn = _hit_rate_unique_source if unique else hit_rate_at_k
    return {k: fn(query_vecs, gold_src, index, corpus_src, k) for k in KS}


def _row(
    label: str,
    hr_exact: dict[int, float],
    hr_para: dict[int, float],
    n_corpus: int,
    n_q: int,
    n_p: int,
    elapsed: float,
) -> dict:
    return {
        "label": label,
        "params": PARAMS,
        "hit_rate_exact": hr_exact,
        "hit_rate_paraphrase": hr_para,
        "corpus_dim": DIMENSION,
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
    missing = [src for src in corpus_src if src not in by_src]
    if missing:
        raise RuntimeError(f"e5 corpus.jsonl mist source_idx {missing[:5]!r}")
    return _l2_normalize(
        np.asarray([by_src[src] for src in corpus_src], dtype=np.float32)
    )


def _load_query_cache(
    path: Path, validation_df
) -> tuple[np.ndarray, list[int], np.ndarray, list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    exact_csv = [
        (str(row["Vraag"]).strip(), int(row["source_idx"]))
        for _, row in validation_df.iterrows()
    ]
    para_csv = [
        (str(row["Vraag_parafrase"]).strip(), int(row["source_idx"]))
        for _, row in validation_df.iterrows()
    ]
    exact_cached = [
        (item["query"].strip(), int(item["source_idx"]))
        for item in data["queries"]["exact"]
    ]
    para_cached = [
        (item["query"].strip(), int(item["source_idx"]))
        for item in data["queries"]["paraphrase"]
    ]
    if exact_cached != exact_csv or para_cached != para_csv:
        raise RuntimeError(
            "e5 queries.json komt niet overeen met windenergie_validation.csv"
        )

    def _matrix(items: list[dict]) -> np.ndarray:
        return _l2_normalize(
            np.asarray([item["embedding"] for item in items], dtype=np.float32)
        )

    exact_items = data["queries"]["exact"]
    para_items = data["queries"]["paraphrase"]
    return (
        _matrix(exact_items),
        [int(item["source_idx"]) for item in exact_items],
        _matrix(para_items),
        [int(item["source_idx"]) for item in para_items],
    )


def _embed_passages(
    model,
    texts: list[str],
    *,
    batch_size: int,
) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 20,
    )
    return _l2_normalize(np.asarray(vectors, dtype=np.float32))


def main() -> None:
    if not CORPUS_JSONL.is_file() or not QUERIES_JSON.is_file():
        print(f"Thesis-cache ontbreekt: {E5_CACHE}", file=sys.stderr)
        sys.exit(1)

    corpus_df = _load_corpus_df(CLEANED_CSV)
    questions = corpus_df["Vraag"].astype(str).str.strip().tolist()
    answers = corpus_df["Antwoord"].astype(str).str.strip().tolist()
    corpus_src = (
        [int(value) for value in corpus_df["source_idx"].tolist()]
        if "source_idx" in corpus_df.columns
        else list(range(len(questions)))
    )
    validation_df = _load_validation(VALIDATION_CSV)

    print("Thesis e5-cache laden …", file=sys.stderr, flush=True)
    concat_vecs = _load_concat_cache(CORPUS_JSONL, corpus_src)
    exact_vecs, exact_src, para_vecs, para_src = _load_query_cache(
        QUERIES_JSON, validation_df
    )
    n_q, n_p = len(exact_src), len(para_src)
    if concat_vecs.shape[1] != DIMENSION:
        raise RuntimeError(
            f"Onverwachte dimensie {concat_vecs.shape[1]}, verwacht {DIMENSION}"
        )

    from sentence_transformers import SentenceTransformer

    device = "mps"
    print(f"Model laden: {MODEL_NAME} ({device}) …", file=sys.stderr, flush=True)
    model = SentenceTransformer(MODEL_NAME, device=device)
    batch_size = 16

    t0 = time.time()
    print("Vragen embedden als passage (geen queryinstructie) …", file=sys.stderr)
    question_vecs = _embed_passages(model, questions, batch_size=batch_size)
    print("Antwoorden embedden als passage (geen queryinstructie) …", file=sys.stderr)
    answer_vecs = _embed_passages(model, answers, batch_size=batch_size)
    embed_s = time.time() - t0

    separate_vecs = np.vstack([question_vecs, answer_vecs])
    separate_src = corpus_src + corpus_src
    results: dict[str, dict] = {}

    t = time.time()
    index = build_faiss_index(concat_vecs)
    results["qa_concat"] = _row(
        f"{LABEL_PREFIX} Q+A concat",
        _hr_block(exact_vecs, exact_src, index, corpus_src, unique=False),
        _hr_block(para_vecs, para_src, index, corpus_src, unique=False),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    t = time.time()
    index = build_faiss_index(question_vecs)
    results["question_only"] = _row(
        f"{LABEL_PREFIX} question only",
        _hr_block(exact_vecs, exact_src, index, corpus_src, unique=False),
        _hr_block(para_vecs, para_src, index, corpus_src, unique=False),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    t = time.time()
    index = build_faiss_index(answer_vecs)
    results["answer_only"] = _row(
        f"{LABEL_PREFIX} answer only",
        _hr_block(exact_vecs, exact_src, index, corpus_src, unique=False),
        _hr_block(para_vecs, para_src, index, corpus_src, unique=False),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    t = time.time()
    index = build_faiss_index(separate_vecs)
    results["qa_separate"] = _row(
        f"{LABEL_PREFIX} Q and A separate",
        _hr_block(exact_vecs, exact_src, index, separate_src, unique=True),
        _hr_block(para_vecs, para_src, index, separate_src, unique=True),
        len(corpus_src),
        n_q,
        n_p,
        time.time() - t,
    )

    _print_table(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vectors = {
        "model": LABEL_PREFIX,
        "experiment": "e5_q_vs_a",
        "corpus_dim": int(question_vecs.shape[1]),
        "concat_cache": str(CORPUS_JSONL),
        "query_cache": str(QUERIES_JSON),
        "questions": [
            {
                "source_idx": int(corpus_src[i]),
                "text": questions[i],
                "embedding": question_vecs[i].tolist(),
            }
            for i in range(len(questions))
        ],
        "answers": [
            {
                "source_idx": int(corpus_src[i]),
                "text": answers[i],
                "embedding": answer_vecs[i].tolist(),
            }
            for i in range(len(answers))
        ],
    }
    vectors_path = OUT_DIR / "vectors.json"
    vectors_path.write_text(
        json.dumps(vectors, ensure_ascii=False), encoding="utf-8"
    )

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
            "concat_and_queries": "reused thesis e5 cache",
            "query_encoding": "instruction-prefixed vectors from thesis cache",
            "new_embeddings": "question-only and answer-only as passages without instruction",
            "document_max_tokens": 512,
        },
        "models": results,
    }
    comparison_path = OUT_DIR / "comparison.json"
    comparison_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResultaten: {comparison_path}")
    print(f"Vectoren:   {vectors_path}")


if __name__ == "__main__":
    main()
