from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import rag.config  

import numpy as np
import requests

from rag.config import CLEANED_CSV, ITER1_EMBEDDINGS_DIR
from rag.iter1.compare_embeddings import (
    VALIDATION_CSV,
    _l2_normalize,
    _load_corpus_df,
    _load_validation,
    _print_table,
    build_faiss_index,
    corpus_texts_from_df,
    hit_rate_at_k,
)

JINA_URL = "https://api.jina.ai/v1/embeddings"
JINA_MODEL = "jina-embeddings-v4"
LABEL = "jina-embeddings-v4"
PARAMS = "3.8B"


def _jina_api_key() -> str:
    key = os.environ.get("JINA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Zet JINA_API_KEY in .env.")
    return key


def _embed_jina(
    texts: Sequence[str],
    *,
    task: str,
    batch_size: int = 64,
    pause_s: float = 0.1,
) -> np.ndarray:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_jina_api_key()}",
    }
    out: list[list[float]] = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = list(texts[i : i + batch_size])
        payload = {
            "model": JINA_MODEL,
            "task": task,
            "normalized": True,
            "embedding_type": "float",
            "input": batch,
        }
        while True:
            resp = requests.post(JINA_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code == 429:
                time.sleep(2.0)
                continue
            resp.raise_for_status()
            break
        data = resp.json()["data"]
        batch_emb = [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]
        out.extend(batch_emb)
        if pause_s > 0:
            time.sleep(pause_s)
        done = min(i + batch_size, total)
        print(f"  Jina embedding ({task}): {done}/{total}", file=sys.stderr, end="\r", flush=True)
    print("", file=sys.stderr)
    mat = np.array(out, dtype=np.float32)
    return _l2_normalize(mat)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--corpus-csv", type=Path, default=CLEANED_CSV)
    p.add_argument("--validation-csv", type=Path, default=VALIDATION_CSV)
    p.add_argument(
        "--output-json",
        type=Path,
        default=ITER1_EMBEDDINGS_DIR / "models" / "embedding_comparison_jina_v4.json",
    )
    args = p.parse_args()

    if not args.validation_csv.is_file():
        print(f"Validatieset niet gevonden: {args.validation_csv}", file=sys.stderr)
        sys.exit(1)

    k_values = sorted(set(args.k))
    df_corpus = _load_corpus_df(args.corpus_csv)
    corpus_texts = corpus_texts_from_df(df_corpus)
    if "source_idx" in df_corpus.columns:
        corpus_source_indices = [int(v) for v in df_corpus["source_idx"].tolist()]
    else:
        corpus_source_indices = list(range(len(corpus_texts)))

    df_val = _load_validation(args.validation_csv)
    val_exact = df_val[
        df_val["Vraag"].notna() & (df_val["Vraag"].astype(str).str.strip() != "")
    ].copy().reset_index(drop=True)
    exact_queries = val_exact["Vraag"].astype(str).str.strip().tolist()
    source_indices = [int(v) for v in val_exact["source_idx"].tolist()]
    para_col = next(
        (c for c in ["Vraag_parafrase", "paraphrase", "parafrase"] if c in df_val.columns),
        None,
    )
    paraphrase_queries: list[str] = []
    val_para = None
    if para_col:
        val_para = df_val[
            df_val[para_col].notna() & (df_val[para_col].astype(str).str.strip() != "")
        ].copy().reset_index(drop=True)
        paraphrase_queries = val_para[para_col].astype(str).str.strip().tolist()

    t0 = time.time()
    corpus_vecs = _embed_jina(
        corpus_texts, task="retrieval.passage", batch_size=args.batch_size
    )
    index = build_faiss_index(corpus_vecs)
    query_vecs = _embed_jina(
        exact_queries, task="retrieval.query", batch_size=args.batch_size
    )
    hr_exact = {
        k: hit_rate_at_k(query_vecs, source_indices, index, corpus_source_indices, k=k)
        for k in k_values
    }
    hr_para: dict[int, float] | None = None
    para_vecs = None
    para_src: list[int] = []
    if paraphrase_queries and val_para is not None:
        para_src = [int(v) for v in val_para["source_idx"].tolist()]
        para_vecs = _embed_jina(
            paraphrase_queries, task="retrieval.query", batch_size=args.batch_size
        )
        hr_para = {
            k: hit_rate_at_k(para_vecs, para_src, index, corpus_source_indices, k=k)
            for k in k_values
        }

    elapsed = time.time() - t0
    results = {
        "jina_v4": {
            "label": LABEL,
            "params": PARAMS,
            "hit_rate_exact": hr_exact,
            "hit_rate_paraphrase": hr_para,
            "corpus_dim": int(corpus_vecs.shape[1]),
            "n_corpus": len(corpus_texts),
            "n_queries_exact": len(exact_queries),
            "n_queries_paraphrase": len(paraphrase_queries),
            "elapsed_s": round(elapsed, 1),
            "status": "ok",
        }
    }
    _print_table({k: v for k, v in results.items() if v.get("status") == "ok"})

    emb_path = ITER1_EMBEDDINGS_DIR / "models" / "jina_v4_embeddings.json"
    store = {
        "model": JINA_MODEL,
        "embedding_key": "jina_v4",
        "label": LABEL,
        "corpus_dim": int(corpus_vecs.shape[1]),
        "corpus": [
            {
                "source_idx": int(corpus_source_indices[i]),
                "content": corpus_texts[i],
                "embedding": corpus_vecs[i].tolist(),
            }
            for i in range(len(corpus_texts))
        ],
        "queries": {
            "exact": [
                {
                    "query": q,
                    "source_idx": int(s),
                    "embedding": query_vecs[i].tolist(),
                }
                for i, (q, s) in enumerate(zip(exact_queries, source_indices))
            ],
            "paraphrase": [
                {
                    "query": q,
                    "source_idx": int(s),
                    "embedding": para_vecs[i].tolist(),
                }
                for i, (q, s) in enumerate(zip(paraphrase_queries, para_src))
            ]
            if para_vecs is not None
            else [],
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    emb_path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "k_values": k_values,
        "corpus_csv": str(args.corpus_csv),
        "validation_csv": str(args.validation_csv),
        "n_corpus": len(corpus_texts),
        "n_queries_exact": len(exact_queries),
        "n_queries_paraphrase": len(paraphrase_queries),
        "protocol": {
            "index": "FAISS IndexFlatIP",
            "retrieval": "dense-only",
            "hit_detection": "source_idx via corpus row mapping",
            "vector_source": "iter1_embeddings/models/jina_v4_embeddings.json",
        },
        "models": results,
    }
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResultaten opgeslagen: {args.output_json}")
    print(f"Embeddings opgeslagen: {emb_path}")


if __name__ == "__main__":
    main()
