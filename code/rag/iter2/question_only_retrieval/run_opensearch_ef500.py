"""Iteratie 2: OpenSearch-vectorzoeken opnieuw met ef_search=500."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import rag.config 
import tiktoken

from rag.iter2.question_only_retrieval.build_indices import (
    OpenSearchQuestionOnlyBackend,
    RETURN_FIELDS,
)
from rag.iter2.question_only_retrieval.config import (
    BM25_FIELDS,
    INPUTS_DIR,
    KS,
    LOGS_DIR,
    MAX_K,
    OPENSEARCH_INDEX_NAME,
    OPENSEARCH_RRF_PIPELINE,
    RUN_DIR,
    TABLES_DIR,
    VALIDATION_N,
    VALIDATION_SEED,
    VECTOR_FIELD,
    EventLog,
    load_experiment_env,
    retrieval_output_dir,
    sha256_file,
    summary_output_dir,
    utc_now,
    write_json,
    write_jsonl,
)

EF_SEARCH = 500
PLATFORM = "opensearch_ef500"
QUERY_TYPES = ("exact", "paraphrase")
STRATEGIES = (
    "dense",
    "hybrid_question",
    "hybrid_qa",
    "rewrite_dense",
    "rewrite_hybrid_question",
    "rewrite_hybrid_qa",
)


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _output_paths() -> list[Path]:
    paths = [
        RUN_DIR / "opensearch_ef500_run_manifest.json",
        TABLES_DIR / "opensearch_ef500_results_table.json",
        TABLES_DIR / "opensearch_ef500_numeric_summary.json",
        LOGS_DIR / "opensearch_ef500_events.jsonl",
    ]
    for strategy in STRATEGIES:
        for query_type in QUERY_TYPES:
            paths.extend(
                [
                    retrieval_output_dir(PLATFORM)
                    / strategy
                    / f"{query_type}.jsonl",
                    summary_output_dir(PLATFORM)
                    / strategy
                    / f"{query_type}.json",
                ]
            )
    return paths


def _parse_hits(response: dict) -> list[dict]:
    rows: list[dict] = []
    for hit in response.get("hits", {}).get("hits", []):
        row = dict(hit.get("_source", {}))
        row["id"] = str(hit.get("_id", row.get("id", "")))
        row["@search.score"] = float(hit.get("_score") or 0.0)
        rows.append(row)
    return rows


def _knn_query(vector: list[float]) -> dict:
    return {
        "knn": {
            VECTOR_FIELD: {
                "vector": vector,
                "k": MAX_K,
                "method_parameters": {"ef_search": EF_SEARCH},
            }
        }
    }


def _lexical_query(query: str, fields_key: str) -> dict:
    if fields_key == "question":
        return {"match": {"vraag": query}}
    return {
        "multi_match": {
            "query": query,
            "fields": BM25_FIELDS["qa"],
        }
    }


def _dense(
    backend: OpenSearchQuestionOnlyBackend,
    vector: list[float],
) -> list[dict]:
    response = backend.client.search(
        index=OPENSEARCH_INDEX_NAME,
        body={
            "size": MAX_K,
            "_source": RETURN_FIELDS,
            "query": _knn_query(vector),
        },
    )
    return _parse_hits(response)


def _hybrid(
    backend: OpenSearchQuestionOnlyBackend,
    query: str,
    vector: list[float],
    fields_key: str,
) -> list[dict]:
    response = backend.client.search(
        index=OPENSEARCH_INDEX_NAME,
        params={"search_pipeline": OPENSEARCH_RRF_PIPELINE},
        body={
            "size": MAX_K,
            "_source": RETURN_FIELDS,
            "query": {
                "hybrid": {
                    "queries": [
                        _lexical_query(query, fields_key),
                        _knn_query(vector),
                    ]
                }
            },
        },
    )
    return _parse_hits(response)


def _search(
    backend: OpenSearchQuestionOnlyBackend,
    strategy: str,
    vector_row: dict,
) -> tuple[list[dict], str | None, str]:
    original_query = _text(vector_row["original_text"])
    rewritten_query = _text(vector_row["rewritten_text"])
    original_vector = vector_row["original_vector"]
    rewritten_vector = vector_row["rewritten_vector"]

    if strategy == "dense":
        return _dense(backend, original_vector), None, original_query
    if strategy == "hybrid_question":
        return (
            _hybrid(
                backend,
                original_query,
                original_vector,
                "question",
            ),
            original_query,
            original_query,
        )
    if strategy == "hybrid_qa":
        return (
            _hybrid(backend, original_query, original_vector, "qa"),
            original_query,
            original_query,
        )
    if strategy == "rewrite_dense":
        return _dense(backend, rewritten_vector), None, rewritten_query
    if strategy == "rewrite_hybrid_question":
        return (
            _hybrid(
                backend,
                rewritten_query,
                rewritten_vector,
                "question",
            ),
            rewritten_query,
            rewritten_query,
        )
    if strategy == "rewrite_hybrid_qa":
        return (
            _hybrid(backend, rewritten_query, rewritten_vector, "qa"),
            rewritten_query,
            rewritten_query,
        )
    raise ValueError(f"Onbekende strategie: {strategy}")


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


def _evaluate(
    backend: OpenSearchQuestionOnlyBackend,
    strategy: str,
    query_type: str,
    vector_rows: list[dict],
) -> tuple[dict, list[dict]]:
    encoding = tiktoken.get_encoding("cl100k_base")
    rows: list[dict] = []
    uses_rewrite = strategy.startswith("rewrite_")
    for vector_row in vector_rows:
        hits, lexical_query, dense_query_text = _search(
            backend,
            strategy,
            vector_row,
        )
        target_source_idx = int(vector_row["source_idx"])
        retrieved_source_idxs = [
            int(hit["source_idx"])
            for hit in hits
            if hit.get("source_idx") is not None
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
                "platform": PLATFORM,
                "strategy": strategy,
                "query_type": query_type,
                "row_index": int(vector_row["row_index"]),
                "target_source_idx": target_source_idx,
                "original_query": _text(vector_row["original_text"]),
                "rewritten_query": (
                    _text(vector_row["rewritten_text"])
                    if uses_rewrite
                    else None
                ),
                "lexical_query": lexical_query,
                "dense_query_text": dense_query_text,
                "retrieved_ids": [
                    str(hit.get("id", "")) for hit in hits
                ],
                "retrieved_source_idxs": retrieved_source_idxs,
                "scores": [
                    float(hit.get("@search.score") or 0.0) for hit in hits
                ],
                "metrics_by_k": metrics,
            }
        )

    summary: dict[str, Any] = {
        "platform": PLATFORM,
        "strategy": strategy,
        "query_type": query_type,
        "n_queries": len(rows),
        "ef_search": EF_SEARCH,
    }
    for k in KS:
        summary[f"hr_at_{k}"] = sum(
            row["metrics_by_k"][str(k)]["hit"] for row in rows
        ) / len(rows)
        summary[f"avg_context_tokens_at_{k}"] = sum(
            row["metrics_by_k"][str(k)]["context_tokens"] for row in rows
        ) / len(rows)
    return summary, rows


def main() -> None:
    existing_outputs = [path for path in _output_paths() if path.exists()]
    if existing_outputs:
        joined = "\n".join(str(path) for path in existing_outputs)
        raise RuntimeError(
            f"ef500-output bestaat al; niets overschreven:\n{joined}"
        )

    source_paths = {
        query_type: INPUTS_DIR
        / "vectors"
        / f"{query_type}_query_vectors.jsonl"
        for query_type in QUERY_TYPES
    }
    vector_rows: dict[str, list[dict]] = {}
    for query_type, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = _load_jsonl(path)
        if len(rows) != VALIDATION_N:
            raise RuntimeError(
                f"{path.name}: n={len(rows)}, verwacht {VALIDATION_N}"
            )
        vector_rows[query_type] = rows

    load_experiment_env()
    backend = OpenSearchQuestionOnlyBackend()
    if not backend.client.ping():
        raise RuntimeError("OpenSearch is niet bereikbaar")
    if not backend.client.indices.exists(index=OPENSEARCH_INDEX_NAME):
        raise RuntimeError(
            f"OpenSearch-index ontbreekt: {OPENSEARCH_INDEX_NAME}"
        )
    document_count = int(
        backend.client.count(index=OPENSEARCH_INDEX_NAME)["count"]
    )

    started_at = utc_now()
    manifest_path = RUN_DIR / "opensearch_ef500_run_manifest.json"
    event_log = EventLog(
        LOGS_DIR / "opensearch_ef500_events.jsonl"
    )
    shared_metadata = {
        "platform": PLATFORM,
        "ef_search": EF_SEARCH,
        "engine": "lucene",
        "space_type": "cosinesimil",
        "opensearch_index": OPENSEARCH_INDEX_NAME,
        "validation_n": VALIDATION_N,
        "validation_seed": VALIDATION_SEED,
        "hit_key": "source_idx only",
        "vectors_reused": True,
        "vectors_regenerated": False,
        "bm25_rerun": False,
        "source_vector_sha256": {
            query_type: sha256_file(path)
            for query_type, path in source_paths.items()
        },
    }
    write_json(
        manifest_path,
        {
            "status": "running",
            "started_at": started_at,
            **shared_metadata,
        },
    )
    event_log.emit(
        "opensearch_ef500_started",
        n_documents=document_count,
        n_runs=len(STRATEGIES) * len(QUERY_TYPES),
        **shared_metadata,
    )

    try:
        summaries: list[dict] = []
        for strategy in STRATEGIES:
            for query_type in QUERY_TYPES:
                summary, rows = _evaluate(
                    backend,
                    strategy,
                    query_type,
                    vector_rows[query_type],
                )
                write_jsonl(
                    retrieval_output_dir(PLATFORM)
                    / strategy
                    / f"{query_type}.jsonl",
                    rows,
                )
                write_json(
                    summary_output_dir(PLATFORM)
                    / strategy
                    / f"{query_type}.json",
                    summary,
                )
                summaries.append(summary)
                event_log.emit("matrix_run_completed", **summary)

        write_json(
            TABLES_DIR / "opensearch_ef500_results_table.json",
            summaries,
        )
        numeric = {
            PLATFORM: {
                strategy: {
                    summary["query_type"]: {
                        key: value
                        for key, value in summary.items()
                        if key
                        not in {
                            "platform",
                            "strategy",
                            "query_type",
                        }
                    }
                    for summary in summaries
                    if summary["strategy"] == strategy
                }
                for strategy in STRATEGIES
            }
        }
        write_json(
            TABLES_DIR / "opensearch_ef500_numeric_summary.json",
            numeric,
        )
        completed_at = utc_now()
        write_json(
            manifest_path,
            {
                "status": "completed",
                "started_at": started_at,
                "completed_at": completed_at,
                "n_runs": len(summaries),
                **shared_metadata,
            },
        )
        event_log.emit(
            "opensearch_ef500_completed",
            completed_at=completed_at,
            n_runs=len(summaries),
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
                **shared_metadata,
            },
        )
        event_log.emit(
            "opensearch_ef500_failed",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise


if __name__ == "__main__":
    main()
