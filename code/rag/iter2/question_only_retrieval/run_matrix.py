"""Iteratie 2: retrieval-matrix op de validatieset (n=66), question-only."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import rag.config 

import numpy as np
import pandas as pd
import tiktoken

from rag.data.make_validation_set import (
    _load_corpus,
    _load_holdout_keys,
    _stratified_sample,
)
from rag.iter2.question_only_retrieval.build_indices import (
    AzureQuestionOnlyBackend,
    EmbeddingSession,
    OpenSearchQuestionOnlyBackend,
)
from rag.iter2.question_only_retrieval.config import (
    AZURE_INDEX_NAME,
    CLEANED_CSV,
    EMBEDDING_DIMENSION,
    EMBEDDING_LABEL,
    HOLDOUT_CSV,
    INPUTS_DIR,
    KS,
    LOGS_DIR,
    MAX_K,
    OPENSEARCH_INDEX_NAME,
    OPENSEARCH_RRF_PIPELINE,
    OUTPUT_DIR,
    PLATFORMS,
    QUERY_TYPES,
    RUN_DIR,
    SEARCH_WORKERS,
    STRATEGIES,
    TABLES_DIR,
    VALIDATION_CSV,
    VALIDATION_N,
    VALIDATION_SEED,
    EventLog,
    load_experiment_env,
    retrieval_output_dir,
    sha256_file,
    summary_output_dir,
    utc_now,
    write_json,
    write_jsonl,
)
from rag.iter2.rewrite import rewrite_query

TEXT_FIELDS = (
    "Onderwerp",
    "Subcategorie",
    "Jaartal",
    "Gebiedsniveau",
    "Vraag",
    "Antwoord",
    "Link_1",
    "Link_2",
    "Link_3",
)


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _load_and_validate_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    for path in (CLEANED_CSV, VALIDATION_CSV, HOLDOUT_CSV):
        if not path.is_file():
            raise FileNotFoundError(path)

    corpus = _load_corpus(CLEANED_CSV).copy()
    validation = pd.read_csv(VALIDATION_CSV).copy()
    holdout = pd.read_csv(HOLDOUT_CSV).copy()

    required = {"source_idx", "Vraag", "Vraag_parafrase", "Antwoord"}
    missing = required - set(validation.columns)
    if missing:
        raise RuntimeError(
            f"Validatieset mist kolommen: {sorted(missing)}"
        )
    if len(validation) != VALIDATION_N:
        raise RuntimeError(
            f"Validatieset heeft n={len(validation)}, verwacht {VALIDATION_N}"
        )
    if validation["Vraag_parafrase"].isna().any():
        raise RuntimeError("Validatieset bevat lege parafrases")

    validation["source_idx"] = validation["source_idx"].astype(int)
    corpus["source_idx"] = corpus["source_idx"].astype(int)
    if validation["source_idx"].duplicated().any():
        raise RuntimeError("Validatieset bevat dubbele source_idx")

    holdout_keys = {
        (_text(row["Vraag"]), _text(row["Antwoord"]))
        for _, row in holdout.iterrows()
        if _text(row.get("Vraag")) and _text(row.get("Antwoord"))
    }
    validation_keys = {
        (_text(row["Vraag"]), _text(row["Antwoord"]))
        for _, row in validation.iterrows()
    }
    pair_overlap = validation_keys & holdout_keys
    if pair_overlap:
        raise RuntimeError(
            f"Validatie/holdout-overlap op Q&A: {len(pair_overlap)}"
        )

    holdout_source = (
        {int(value) for value in holdout["source_idx"].dropna().tolist()}
        if "source_idx" in holdout.columns
        else set()
    )
    source_overlap = set(validation["source_idx"]) & holdout_source
    if source_overlap:
        raise RuntimeError(
            f"Validatie/holdout-overlap op source_idx: {len(source_overlap)}"
        )

    reproduced = _stratified_sample(
        corpus,
        _load_holdout_keys(HOLDOUT_CSV),
        n_per_topic=5,
        seed=VALIDATION_SEED,
    )
    reproduced_source = [int(value) for value in reproduced["source_idx"]]
    actual_source = [int(value) for value in validation["source_idx"]]
    if reproduced_source != actual_source:
        raise RuntimeError(
            "Validatieset komt niet exact overeen met seed=0, "
            "n_per_topic=5 en uitgesloten holdout"
        )

    corpus_source = set(corpus["source_idx"])
    absent = set(actual_source) - corpus_source
    if absent:
        raise RuntimeError(
            f"{len(absent)} validatie-source_idx ontbreken in corpus"
        )

    metadata = {
        "validation_n": int(len(validation)),
        "validation_seed": VALIDATION_SEED,
        "n_per_topic": 5,
        "seed0_reproduced_exactly": True,
        "holdout_excluded": True,
        "qa_pair_overlap_with_holdout": 0,
        "source_idx_overlap_with_holdout": 0,
        "hit_key": "source_idx only",
        "corpus_n": int(len(corpus)),
        "input_sha256": {
            "cleaned_csv": sha256_file(CLEANED_CSV),
            "validation_csv": sha256_file(VALIDATION_CSV),
            "holdout_csv": sha256_file(HOLDOUT_CSV),
        },
    }
    return corpus, validation, metadata


def _preflight() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict,
    AzureQuestionOnlyBackend,
    OpenSearchQuestionOnlyBackend,
]:
    load_experiment_env()
    corpus, validation, input_metadata = _load_and_validate_inputs()
    azure = AzureQuestionOnlyBackend()
    opensearch = OpenSearchQuestionOnlyBackend()
    azure.preflight()
    opensearch.preflight()
    return corpus, validation, input_metadata, azure, opensearch


def _rewrite_with_retry(question: str) -> str:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            rewritten = rewrite_query(question, temperature=0.0).strip()
            if rewritten:
                return rewritten
        except Exception as exc: 
            last_error = exc
        time.sleep(2**attempt)
    raise RuntimeError(f"Query rewrite mislukt: {last_error}")


def _make_rewrites(
    validation: pd.DataFrame,
    event_log: EventLog,
) -> dict[str, list[str]]:
    jobs: list[tuple[str, int, str]] = []
    for query_type, column in (
        ("exact", "Vraag"),
        ("paraphrase", "Vraag_parafrase"),
    ):
        for row_index, question in enumerate(validation[column].tolist()):
            jobs.append((query_type, row_index, _text(question)))

    rewritten: dict[str, list[str]] = {
        query_type: [""] * len(validation) for query_type in QUERY_TYPES
    }
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {
            executor.submit(_rewrite_with_retry, question): (
                query_type,
                row_index,
                question,
            )
            for query_type, row_index, question in jobs
        }
        for completed, future in enumerate(as_completed(future_map), start=1):
            query_type, row_index, original = future_map[future]
            result = future.result()
            rewritten[query_type][row_index] = result
            rows.append(
                {
                    "query_type": query_type,
                    "row_index": row_index,
                    "source_idx": int(
                        validation.iloc[row_index]["source_idx"]
                    ),
                    "original_query": original,
                    "rewritten_query": result,
                }
            )
            if completed % 20 == 0:
                event_log.emit(
                    "rewrite_progress",
                    completed=completed,
                    total=len(jobs),
                )
    rows.sort(key=lambda row: (row["query_type"], row["row_index"]))
    write_jsonl(INPUTS_DIR / "queries" / "rewrites.jsonl", rows)
    return rewritten


def _record_from_corpus(row: pd.Series, vector: np.ndarray) -> dict:
    source_idx = int(row["source_idx"])
    vraag = _text(row["Vraag"])
    antwoord = _text(row["Antwoord"])
    return {
        "id": f"qa-{source_idx}",
        "source_idx": source_idx,
        "vraag": vraag,
        "antwoord": antwoord,
        "content": f"Vraag: {vraag}\nAntwoord: {antwoord}",
        "onderwerp": _text(row.get("Onderwerp")),
        "subcategorie": _text(row.get("Subcategorie")),
        "jaartal": _text(row.get("Jaartal")),
        "gebiedsniveau": _text(row.get("Gebiedsniveau")),
        "link_1": _text(row.get("Link_1")),
        "link_2": _text(row.get("Link_2")),
        "link_3": _text(row.get("Link_3")),
        "question_vector": vector.tolist(),
    }


def _embed_all_fresh(
    corpus: pd.DataFrame,
    validation: pd.DataFrame,
    rewrites: dict[str, list[str]],
    event_log: EventLog,
) -> tuple[list[dict], dict[str, dict[str, np.ndarray]], dict]:
    exact = [_text(value) for value in validation["Vraag"].tolist()]
    paraphrase = [
        _text(value) for value in validation["Vraag_parafrase"].tolist()
    ]
    groups: list[tuple[str, list[str]]] = [
        ("corpus_question", [_text(value) for value in corpus["Vraag"]]),
        ("query_exact", exact),
        ("query_paraphrase", paraphrase),
        ("query_rewrite_exact", rewrites["exact"]),
        ("query_rewrite_paraphrase", rewrites["paraphrase"]),
    ]
    offsets: dict[str, tuple[int, int]] = {}
    all_texts: list[str] = []
    for name, texts in groups:
        start = len(all_texts)
        all_texts.extend(texts)
        offsets[name] = (start, len(all_texts))

    event_log.emit(
        "fresh_embedding_started",
        n_texts=len(all_texts),
        groups={name: len(texts) for name, texts in groups},
    )
    session = EmbeddingSession()
    vectors = session.embed(all_texts)
    if vectors.shape != (len(all_texts), EMBEDDING_DIMENSION):
        raise RuntimeError(
            f"Embedding shape {vectors.shape}, verwacht "
            f"({len(all_texts)}, {EMBEDDING_DIMENSION})"
        )

    sliced = {
        name: vectors[start:end]
        for name, (start, end) in offsets.items()
    }
    documents = [
        _record_from_corpus(row, vector)
        for (_, row), vector in zip(
            corpus.iterrows(),
            sliced["corpus_question"],
            strict=True,
        )
    ]
    query_vectors = {
        "exact": {
            "original": sliced["query_exact"],
            "rewritten": sliced["query_rewrite_exact"],
        },
        "paraphrase": {
            "original": sliced["query_paraphrase"],
            "rewritten": sliced["query_rewrite_paraphrase"],
        },
    }

    corpus_vector_rows = [
        {
            "id": document["id"],
            "source_idx": document["source_idx"],
            "embedded_text_field": "Vraag",
            "embedded_text": document["vraag"],
            "vector": document["question_vector"],
        }
        for document in documents
    ]
    write_jsonl(
        INPUTS_DIR / "vectors" / "corpus_question_vectors.jsonl",
        corpus_vector_rows,
    )
    for query_type in QUERY_TYPES:
        rows: list[dict] = []
        originals = exact if query_type == "exact" else paraphrase
        for row_index, source_idx in enumerate(validation["source_idx"]):
            rows.append(
                {
                    "row_index": row_index,
                    "source_idx": int(source_idx),
                    "original_text": originals[row_index],
                    "original_vector": query_vectors[query_type][
                        "original"
                    ][row_index].tolist(),
                    "rewritten_text": rewrites[query_type][row_index],
                    "rewritten_vector": query_vectors[query_type][
                        "rewritten"
                    ][row_index].tolist(),
                }
            )
        write_jsonl(
            INPUTS_DIR
            / "vectors"
            / f"{query_type}_query_vectors.jsonl",
            rows,
        )

    norms = np.linalg.norm(vectors, axis=1)
    metadata = {
        **session.public_metadata(),
        "model_label": EMBEDDING_LABEL,
        "dimension": int(vectors.shape[1]),
        "fresh_no_cache": True,
        "single_process": True,
        "single_client_instance": True,
        "n_vectors": int(vectors.shape[0]),
        "groups": {name: len(texts) for name, texts in groups},
        "l2_norm_min": float(norms.min()),
        "l2_norm_mean": float(norms.mean()),
        "l2_norm_max": float(norms.max()),
    }
    write_json(INPUTS_DIR / "metadata" / "embeddings.json", metadata)
    event_log.emit("fresh_embedding_completed", **metadata)
    return documents, query_vectors, metadata


def _context_tokens(
    hits: list[dict],
    k: int,
    encoding: tiktoken.Encoding,
) -> int:
    context = "\n\n".join(
        (
            f"Vraag: {_text(hit.get('vraag'))}\n"
            f"Antwoord: {_text(hit.get('antwoord'))}"
        )
        for hit in hits[:k]
    )
    return len(encoding.encode(context))


def _search_one(
    backend: AzureQuestionOnlyBackend | OpenSearchQuestionOnlyBackend,
    strategy: str,
    original_query: str,
    rewritten_query: str,
    original_vector: list[float],
    rewritten_vector: list[float],
) -> tuple[list[dict], str, str]:
    if strategy == "bm25_question":
        return (
            backend.bm25(original_query, "question", MAX_K),
            original_query,
            "",
        )
    if strategy == "bm25_qa":
        return (
            backend.bm25(original_query, "qa", MAX_K),
            original_query,
            "",
        )
    if strategy == "dense":
        return (
            backend.dense(original_vector, MAX_K),
            "",
            original_query,
        )
    if strategy == "hybrid_question":
        return (
            backend.hybrid(
                original_query,
                original_vector,
                "question",
                MAX_K,
            ),
            original_query,
            original_query,
        )
    if strategy == "hybrid_qa":
        return (
            backend.hybrid(
                original_query,
                original_vector,
                "qa",
                MAX_K,
            ),
            original_query,
            original_query,
        )
    if strategy == "rewrite_hybrid_question":
        return (
            backend.hybrid(
                rewritten_query,
                rewritten_vector,
                "question",
                MAX_K,
            ),
            rewritten_query,
            rewritten_query,
        )
    if strategy == "rewrite_hybrid_qa":
        return (
            backend.hybrid(
                rewritten_query,
                rewritten_vector,
                "qa",
                MAX_K,
            ),
            rewritten_query,
            rewritten_query,
        )
    raise ValueError(f"Onbekende strategie: {strategy}")


def _evaluate_run(
    platform: str,
    backend: AzureQuestionOnlyBackend | OpenSearchQuestionOnlyBackend,
    strategy: str,
    query_type: str,
    validation: pd.DataFrame,
    rewrites: dict[str, list[str]],
    query_vectors: dict[str, dict[str, np.ndarray]],
) -> tuple[dict, list[dict]]:
    encoding = tiktoken.get_encoding("cl100k_base")
    column = "Vraag" if query_type == "exact" else "Vraag_parafrase"
    rows: list[dict] = []
    for row_index, (_, validation_row) in enumerate(validation.iterrows()):
        original_query = _text(validation_row[column])
        rewritten_query = rewrites[query_type][row_index]
        original_vector = query_vectors[query_type]["original"][
            row_index
        ].tolist()
        rewritten_vector = query_vectors[query_type]["rewritten"][
            row_index
        ].tolist()
        hits, lexical_query, dense_query_text = _search_one(
            backend,
            strategy,
            original_query,
            rewritten_query,
            original_vector,
            rewritten_vector,
        )
        target_source_idx = int(validation_row["source_idx"])
        retrieved_source_idxs = [
            int(hit["source_idx"])
            for hit in hits
            if hit.get("source_idx") is not None
        ]
        retrieved_ids = [str(hit.get("id", "")) for hit in hits]
        scores = [
            float(hit.get("@search.score") or 0.0) for hit in hits
        ]
        metrics = {
            str(k): {
                "hit": int(target_source_idx in retrieved_source_idxs[:k]),
                "context_tokens": _context_tokens(hits, k, encoding),
            }
            for k in KS
        }
        rows.append(
            {
                "platform": platform,
                "strategy": strategy,
                "query_type": query_type,
                "row_index": row_index,
                "target_source_idx": target_source_idx,
                "original_query": original_query,
                "rewritten_query": (
                    rewritten_query
                    if strategy.startswith("rewrite_")
                    else None
                ),
                "lexical_query": lexical_query or None,
                "dense_query_text": dense_query_text or None,
                "retrieved_ids": retrieved_ids,
                "retrieved_source_idxs": retrieved_source_idxs,
                "scores": scores,
                "metrics_by_k": metrics,
            }
        )

    summary = {
        "platform": platform,
        "strategy": strategy,
        "query_type": query_type,
        "n_queries": len(rows),
    }
    for k in KS:
        summary[f"hr_at_{k}"] = sum(
            row["metrics_by_k"][str(k)]["hit"] for row in rows
        ) / len(rows)
        summary[f"avg_context_tokens_at_{k}"] = sum(
            row["metrics_by_k"][str(k)]["context_tokens"] for row in rows
        ) / len(rows)
    return summary, rows


def _old_and_new_bm25_metadata() -> dict:
    return {
        "old_concat_platform_comparison": {
            "azure": {
                "search_fields_parameter": None,
                "effective_searchable_fields": [
                    "vraag",
                    "antwoord",
                    "content",
                ],
                "content_duplicates_qa_text": True,
            },
            "opensearch": {
                "effective_searchable_fields": ["content"],
                "content_contains": "Vraag + Antwoord",
            },
            "confound": (
                "Old Azure and OpenSearch BM25 field configurations differed."
            ),
        },
        "new_question_only_comparison": {
            "same_explicit_fields_on_both_platforms": True,
            "question_variant": ["vraag"],
            "qa_variant": ["vraag", "antwoord"],
            "content_used_for_bm25": False,
        },
    }


def _run_full() -> None:
    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Outputmap bestaat al; niets wordt overschreven: {OUTPUT_DIR}"
        )

    corpus, validation, input_metadata, azure, opensearch = _preflight()
    OUTPUT_DIR.mkdir(parents=True)
    event_log = EventLog(LOGS_DIR / "events.jsonl")
    started_at = utc_now()
    manifest_path = RUN_DIR / "run_manifest.json"
    write_json(
        manifest_path,
        {
            "status": "running",
            "started_at": started_at,
            "fresh_no_cache": True,
            "azure_index": AZURE_INDEX_NAME,
            "opensearch_index": OPENSEARCH_INDEX_NAME,
            "opensearch_rrf_pipeline": OPENSEARCH_RRF_PIPELINE,
        },
    )
    event_log.emit("run_started", started_at=started_at)
    write_json(INPUTS_DIR / "metadata" / "inputs.json", input_metadata)
    write_json(
        INPUTS_DIR / "metadata" / "bm25_field_comparison.json",
        _old_and_new_bm25_metadata(),
    )

    try:
        rewrites = _make_rewrites(validation, event_log)
        documents, query_vectors, embedding_metadata = _embed_all_fresh(
            corpus,
            validation,
            rewrites,
            event_log,
        )
        dimension = int(embedding_metadata["dimension"])

        event_log.emit("index_creation_started")
        azure.create(dimension)
        azure.upload(documents)
        event_log.emit(
            "azure_index_ready",
            index_name=AZURE_INDEX_NAME,
            n_documents=len(documents),
        )
        opensearch.create(dimension)
        opensearch.upload(documents)
        event_log.emit(
            "opensearch_index_ready",
            index_name=OPENSEARCH_INDEX_NAME,
            n_documents=len(documents),
        )
        write_json(
            INPUTS_DIR / "metadata" / "indices.json",
            {
                "azure": azure.metadata(dimension, len(documents)),
                "opensearch": opensearch.metadata(
                    dimension, len(documents)
                ),
            },
        )

        backends = {"azure": azure, "opensearch": opensearch}
        jobs = [
            (platform, strategy, query_type)
            for platform in PLATFORMS
            for strategy in STRATEGIES
            for query_type in QUERY_TYPES
        ]
        summaries: list[dict] = []
        event_log.emit("matrix_started", n_runs=len(jobs))
        with ThreadPoolExecutor(max_workers=SEARCH_WORKERS) as executor:
            future_map = {
                executor.submit(
                    _evaluate_run,
                    platform,
                    backends[platform],
                    strategy,
                    query_type,
                    validation,
                    rewrites,
                    query_vectors,
                ): (platform, strategy, query_type)
                for platform, strategy, query_type in jobs
            }
            for future in as_completed(future_map):
                platform, strategy, query_type = future_map[future]
                summary, rows = future.result()
                write_jsonl(
                    retrieval_output_dir(platform)
                    / strategy
                    / f"{query_type}.jsonl",
                    rows,
                )
                write_json(
                    summary_output_dir(platform)
                    / strategy
                    / f"{query_type}.json",
                    summary,
                )
                summaries.append(summary)
                event_log.emit("matrix_run_completed", **summary)

        summaries.sort(
            key=lambda row: (
                row["platform"],
                row["strategy"],
                row["query_type"],
            )
        )
        table_summaries = [
            row for row in summaries if row["platform"] == "azure"
        ]
        write_json(TABLES_DIR / "azure_results_table.json", table_summaries)
        numeric_summary: dict[str, Any] = {}
        for row in table_summaries:
            metrics = {
                key: value
                for key, value in row.items()
                if key
                not in {
                    "platform",
                    "strategy",
                    "query_type",
                }
            }
            numeric_summary.setdefault(row["platform"], {}).setdefault(
                row["strategy"], {}
            )[row["query_type"]] = metrics
        write_json(TABLES_DIR / "numeric_summary.json", numeric_summary)

        completed_at = utc_now()
        write_json(
            manifest_path,
            {
                "status": "completed",
                "started_at": started_at,
                "completed_at": completed_at,
                "fresh_no_cache": True,
                "single_embedding_client_instance": True,
                "validation_n": VALIDATION_N,
                "validation_seed": VALIDATION_SEED,
                "hit_key": "source_idx only",
                "n_matrix_runs": len(summaries),
                "azure_index": AZURE_INDEX_NAME,
                "opensearch_index": OPENSEARCH_INDEX_NAME,
                "opensearch_rrf_pipeline": OPENSEARCH_RRF_PIPELINE,
            },
        )
        event_log.emit(
            "run_completed",
            completed_at=completed_at,
            n_matrix_runs=len(summaries),
        )
    except Exception as exc:
        write_json(
            manifest_path,
            {
                "status": "failed",
                "started_at": started_at,
                "failed_at": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "azure_index": AZURE_INDEX_NAME,
                "opensearch_index": OPENSEARCH_INDEX_NAME,
            },
        )
        event_log.emit(
            "run_failed",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate inputs/services/index names without writing or creating.",
    )
    args = parser.parse_args()
    if args.preflight_only:
        corpus, validation, metadata, _, _ = _preflight()
        print(
            json.dumps(
                {
                    "status": "preflight_ok",
                    "corpus_n": len(corpus),
                    "validation_n": len(validation),
                    "validation_seed": metadata["validation_seed"],
                    "holdout_excluded": metadata["holdout_excluded"],
                    "azure_index_available": AZURE_INDEX_NAME,
                    "opensearch_index_available": OPENSEARCH_INDEX_NAME,
                    "opensearch_pipeline_available": (
                        OPENSEARCH_RRF_PIPELINE
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    _run_full()


if __name__ == "__main__":
    main()
