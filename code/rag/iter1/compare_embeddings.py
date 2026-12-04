from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import rag.config 
import faiss
import numpy as np
import pandas as pd

from rag.config import CLEANED_CSV, ROOT, ITER1_EMBEDDINGS_DIR

VALIDATION_CSV = ROOT / "eda" / "processed" / "windenergie_validation.csv"

MODEL_REGISTRY: dict[str, dict] = {
    "e5": {
        "label": "multilingual-e5-large-instruct",
        "type": "local",
        "hf_name": "intfloat/multilingual-e5-large-instruct",
        # Queries krijgen een taak-instructie, documenten niet (asymmetrisch gebruik).
        "query_prompt": (
            "Instruct: Retrieve relevant Q&A entries about wind energy in the Province of Utrecht.\nQuery: "
        ),
        "params": "560M",
    },
    "azure": {
        "label": "text-embedding-3-small",
        "type": "azure",
        "deployment": None, 
        "params": "API",
    },
}


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (mat / norms).astype(np.float32)


def _embed_local(
    texts: Sequence[str],
    hf_name: str,
    *,
    query_prompt: str = "",
    is_query: bool = False,
    batch_size: int = 16,
    device: str = "cpu",
    trust_remote_code: bool = False,
) -> np.ndarray:
    import os

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
    except Exception:
        pass

    from sentence_transformers import SentenceTransformer

    print(f"  Model laden: {hf_name} (device={device}) …", file=sys.stderr, flush=True)
    model = SentenceTransformer(hf_name, device=device, trust_remote_code=trust_remote_code)

    encode_kwargs: dict = dict(
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 20,
    )
    if is_query and query_prompt:
        encode_kwargs["prompt"] = query_prompt

    mat = model.encode(list(texts), **encode_kwargs)
    return _l2_normalize(np.asarray(mat, dtype=np.float32))


def _embed_azure(
    texts: Sequence[str],
    *,
    deployment: str | None = None,
    batch_size: int = 64,
    pause_s: float = 0.1,
) -> np.ndarray:
    from openai import AzureOpenAI, OpenAI
    from rag.config import (
        azure_openai_settings,
        azure_openai_uses_inference_v1_url,
        azure_openai_inference_v1_base_url,
        azure_openai_classic_resource_url,
    )

    s = azure_openai_settings()
    dep = deployment or s["embedding_deployment"]

    if azure_openai_uses_inference_v1_url(s["endpoint"]):
        client = OpenAI(
            api_key=s["api_key"],
            base_url=azure_openai_inference_v1_base_url(s["endpoint"]),
        )
    else:
        client = AzureOpenAI(
            azure_endpoint=azure_openai_classic_resource_url(s["endpoint"]),
            api_key=s["api_key"],
            api_version=s["api_version"],
        )

    out: list[list[float]] = []
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = list(texts[i : i + batch_size])
        resp = client.embeddings.create(input=batch, model=dep)
        batch_emb = [item.embedding for item in sorted(resp.data, key=lambda x: x.index)]
        out.extend(batch_emb)
        if pause_s > 0:
            time.sleep(pause_s)
        done = min(i + batch_size, total)
        print(f"  Azure embedding: {done}/{total}", file=sys.stderr, end="\r", flush=True)

    print("", file=sys.stderr)
    mat = np.array(out, dtype=np.float32)
    return _l2_normalize(mat)


def embed_corpus(
    model_key: str,
    corpus_texts: list[str],
    *,
    batch_size: int,
    device: str,
) -> np.ndarray:
    cfg = MODEL_REGISTRY[model_key]
    if cfg["type"] == "local":
        return _embed_local(
            corpus_texts,
            cfg["hf_name"],
            is_query=False,
            batch_size=batch_size,
            device=device,
        )
    return _embed_azure(corpus_texts, deployment=cfg["deployment"], batch_size=64)


def embed_queries(
    model_key: str,
    queries: list[str],
    *,
    batch_size: int,
    device: str,
) -> np.ndarray:
    cfg = MODEL_REGISTRY[model_key]
    if cfg["type"] == "local":
        return _embed_local(
            queries,
            cfg["hf_name"],
            query_prompt=cfg.get("query_prompt", ""),
            is_query=True,
            batch_size=batch_size,
            device=device,
        )
    return _embed_azure(queries, deployment=cfg["deployment"], batch_size=64)


def build_faiss_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


def hit_rate_at_k(
    query_vecs: np.ndarray,
    source_indices: list[int],
    index: faiss.IndexFlatIP,
    corpus_source_indices: list[int],
    k: int,
) -> float:
    if not source_indices:
        return 0.0
    hits = 0
    for q_vec, src_idx in zip(query_vecs, source_indices):
        q = q_vec.reshape(1, -1)
        _, retrieved = index.search(q, k)
        retrieved_src = {
            corpus_source_indices[int(pos)]
            for pos in retrieved[0]
            if int(pos) >= 0
        }
        if src_idx in retrieved_src:
            hits += 1
    return hits / len(source_indices)


def corpus_texts_from_df(df: pd.DataFrame) -> list[str]:
    texts: list[str] = []
    for _, row in df.iterrows():
        v = str(row.get("Vraag", "") or "").strip()
        a = str(row.get("Antwoord", "") or "").strip()
        texts.append(f"Vraag: {v}\n\nAntwoord: {a}")
    return texts


def _load_corpus_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["Vraag", "Antwoord"])
    df["Vraag"] = df["Vraag"].str.strip()
    df["Antwoord"] = df["Antwoord"].str.strip()
    return df.reset_index(drop=True)


def _load_validation(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"source_idx", "Vraag"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Validatie-CSV mist kolommen: {missing}. "
            "Draai eerst: python -m rag.data.make_validation_set"
        )
    return df


def _print_table(results: dict[str, dict]) -> None:
    k_vals = sorted({int(k) for r in results.values() for k in r["hit_rate_exact"].keys()})
    label_w = max(len(r["label"]) for r in results.values()) + 2
    col_w = 8

    has_para = any(r.get("hit_rate_paraphrase") for r in results.values())
    header = f"{'Model':<{label_w}} {'Param':>6}  "
    header += "  ".join(f"{'HR@'+str(k):>{col_w}}" for k in k_vals)
    if has_para:
        header += "  " + "  ".join(f"{'Para@'+str(k):>{col_w}}" for k in k_vals)

    sep = "=" * len(header)
    print("\n" + sep)
    print(header)
    print("-" * len(header))
    for r in results.values():
        row = f"{r['label']:<{label_w}} {r['params']:>6}  "
        def _get(d, k):
            return d.get(k, d.get(str(k), float('nan')))

        row += "  ".join(
            f"{_get(r['hit_rate_exact'], k):>{col_w}.3f}" for k in k_vals
        )
        if has_para and r.get("hit_rate_paraphrase"):
            row += "  " + "  ".join(
                f"{_get(r['hit_rate_paraphrase'], k):>{col_w}.3f}" for k in k_vals
            )
        elif has_para:
            row += "  " + "  ".join(f"{'n.v.t.':>{col_w}}" for _ in k_vals)
        print(row)
    print(sep)


def compare(
    model_keys: list[str],
    k_values: list[int],
    *,
    batch_size: int,
    device: str,
    corpus_csv: Path,
    validation_csv: Path,
    output_json: Path,
) -> dict:
    print(f"Corpus laden: {corpus_csv}")
    df_corpus = _load_corpus_df(corpus_csv)
    corpus_texts = corpus_texts_from_df(df_corpus)
    if "source_idx" in df_corpus.columns:
        corpus_source_indices = [int(v) for v in df_corpus["source_idx"].tolist()]
    else:
        corpus_source_indices = list(range(len(corpus_texts)))
    print(f"  {len(corpus_texts)} Q&A-entries in corpus")

    print(f"Validatieset laden: {validation_csv}")
    df_val = _load_validation(validation_csv)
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
    if para_col:
        val_para = df_val[
            df_val[para_col].notna() & (df_val[para_col].astype(str).str.strip() != "")
        ].copy().reset_index(drop=True)
        paraphrase_queries = val_para[para_col].astype(str).str.strip().tolist()
        if len(val_para) != len(val_exact):
            print(
                f"  WAARSCHUWING: {len(val_exact)} exacte vs {len(val_para)} parafrase-queries",
                file=sys.stderr,
            )
    print(f"  {len(exact_queries)} exacte queries (+ {len(paraphrase_queries)} parafrases)")

    max_k = max(k_values)
    results: dict[str, dict] = {}

    for model_key in model_keys:
        cfg = MODEL_REGISTRY[model_key]
        label = cfg["label"]
        print(f"\n{'─'*60}")
        print(f"Model: {label} ({cfg['params']})")

        try:
            t0 = time.time()
            print("  Corpus embedden …")
            corpus_vecs = embed_corpus(model_key, corpus_texts, batch_size=batch_size, device=device)
            print(f"  Corpus embedded: {corpus_vecs.shape}, {time.time()-t0:.1f}s")

            print("  FAISS-index bouwen …")
            index = build_faiss_index(corpus_vecs)

            print("  Exacte queries embedden …")
            query_vecs = embed_queries(model_key, exact_queries, batch_size=batch_size, device=device)

            hr_exact: dict[int, float] = {}
            for k in k_values:
                hr = hit_rate_at_k(
                    query_vecs, source_indices, index, corpus_source_indices, k=k
                )
                hr_exact[k] = hr
                print(f"  Hit rate@{k} (exact): {hr:.3f}")

            hr_para: dict[int, float] = {}
            if paraphrase_queries:
                para_src = [int(v) for v in val_para["source_idx"].tolist()]
                print("  Parafrase-queries embedden …")
                para_vecs = embed_queries(model_key, paraphrase_queries, batch_size=batch_size, device=device)
                for k in k_values:
                    hr = hit_rate_at_k(
                        para_vecs, para_src, index, corpus_source_indices, k=k
                    )
                    hr_para[k] = hr
                    print(f"  Hit rate@{k} (parafrase): {hr:.3f}")

            elapsed = time.time() - t0
            results[model_key] = {
                "label": label,
                "params": cfg["params"],
                "hit_rate_exact": hr_exact,
                "hit_rate_paraphrase": hr_para if hr_para else None,
                "corpus_dim": int(corpus_vecs.shape[1]),
                "n_corpus": len(corpus_texts),
                "n_queries_exact": len(exact_queries),
                "n_queries_paraphrase": len(paraphrase_queries),
                "elapsed_s": round(elapsed, 1),
                "status": "ok",
            }

            # Geheugen vrijgeven vóór het volgende model
            del corpus_vecs, query_vecs, index
            if paraphrase_queries and "para_vecs" in dir():
                del para_vecs

        except Exception as e:
            print(f"  MISLUKT: {e}", file=sys.stderr)
            results[model_key] = {
                "label": label,
                "params": cfg["params"],
                "status": "failed",
                "error": str(e),
            }

    _print_table(
        {k: v for k, v in results.items() if v.get("status") == "ok"},
    )

    payload = {
        "k_values": k_values,
        "corpus_csv": str(corpus_csv),
        "validation_csv": str(validation_csv),
        "n_corpus": len(corpus_texts),
        "n_queries_exact": len(exact_queries),
        "n_queries_paraphrase": len(paraphrase_queries),
        "models": results,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultaten opgeslagen: {output_json}")
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Vergelijk embedding-modellen op retrieval hit rate@k")
    p.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_REGISTRY.keys()),
        default=list(MODEL_REGISTRY.keys()),
        metavar="MODEL",
        help=f"Modellen om te vergelijken: {list(MODEL_REGISTRY.keys())} (standaard: alle)",
    )
    p.add_argument(
        "--k",
        nargs="+",
        type=int,
        default=[1, 3, 5],
        metavar="K",
        help="k-waarden voor hit rate@k (standaard: 1 3 5)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch-grootte voor lokale embedding (verlaag bij geheugenprobleem, standaard 16)",
    )
    p.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "mps", "cuda"],
        help="PyTorch-device voor lokale modellen (standaard cpu)",
    )
    p.add_argument("--corpus-csv", type=Path, default=CLEANED_CSV)
    p.add_argument("--validation-csv", type=Path, default=VALIDATION_CSV)
    p.add_argument(
        "--output-json",
        type=Path,
        default=ITER1_EMBEDDINGS_DIR / "models" / "embedding_comparison_thesis.json",
    )
    p.add_argument(
        "--print-table",
        type=Path,
        metavar="EXISTING_JSON",
        default=None,
        help="Print tabel van een bestaand embedding_comparison JSON-bestand (geen herberekening)",
    )
    args = p.parse_args()

    if args.print_table:
        data = json.loads(args.print_table.read_text(encoding="utf-8"))
        ok = {k: v for k, v in data["models"].items() if v.get("status") == "ok"}
        _print_table(ok)
        return

    if not args.validation_csv.is_file():
        print(
            f"Validatieset niet gevonden: {args.validation_csv}",
            file=sys.stderr,
        )
        sys.exit(1)

    compare(
        model_keys=args.models,
        k_values=sorted(set(args.k)),
        batch_size=args.batch_size,
        device=args.device,
        corpus_csv=args.corpus_csv,
        validation_csv=args.validation_csv,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
