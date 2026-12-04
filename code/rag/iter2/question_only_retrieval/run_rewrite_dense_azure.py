"""Iteratie 2: Azure rewrite+dense, met de al opgeslagen queryvectoren."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import rag.config
import tiktoken

from rag.iter2.question_only_retrieval.build_indices import (
    AzureQuestionOnlyBackend,
)
from rag.iter2.question_only_retrieval.config import (
    AZURE_INDEX_NAME,
    INPUTS_DIR,
    KS,
    LOGS_DIR,
    MAX_K,
    OUTPUT_DIR,
    RUN_DIR,
    TABLES_DIR,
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

STRATEGY = "rewrite_dense"
QUERY_TYPES = ("exact", "paraphrase")


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _output_paths() -> list[Path]:
    paths = [
        RUN_DIR / "rewrite_dense_run_manifest.json",
        TABLES_DIR / "rewrite_dense_results_table.json",
        TABLES_DIR / "rewrite_dense_numeric_summary.json",
        LOGS_DIR / "rewrite_dense_events.jsonl",
    ]
    for query_type in QUERY_TYPES:
        paths.extend(
            [
                retrieval_output_dir("azure")
                / STRATEGY
                / f"{query_type}.jsonl",
                summary_output_dir("azure")
                / STRATEGY
                / f"{query_type}.json",
            ]
        )
    return paths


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
    backend: AzureQuestionOnlyBackend,
    query_type: str,
    vector_rows: list[dict],
) -> tuple[dict, list[dict]]:
    encoding = tiktoken.get_encoding("cl100k_base")
    results: list[dict] = []
    for vector_row in vector_rows:
        rewritten_query = _text(vector_row["rewritten_text"])
        rewritten_vector = vector_row["rewritten_vector"]
        if not rewritten_query or len(rewritten_vector) != 1536:
            raise RuntimeError(
                f"Ongeldige rewrite-vector op rij {vector_row['row_index']}"
            )

        hits = backend.dense(rewritten_vector, MAX_K)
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
        results.append(
            {
                "platform": "azure",
                "strategy": STRATEGY,
                "query_type": query_type,
                "row_index": int(vector_row["row_index"]),
                "target_source_idx": target_source_idx,
                "original_query": _text(vector_row["original_text"]),
                "rewritten_query": rewritten_query,
                "lexical_query": None,
                "dense_query_text": rewritten_query,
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
        "platform": "azure",
        "strategy": STRATEGY,
        "query_type": query_type,
        "n_queries": len(results),
    }
    for k in KS:
        summary[f"hr_at_{k}"] = sum(
            row["metrics_by_k"][str(k)]["hit"] for row in results
        ) / len(results)
        summary[f"avg_context_tokens_at_{k}"] = sum(
            row["metrics_by_k"][str(k)]["context_tokens"]
            for row in results
        ) / len(results)
    return summary, results


def main() -> None:
    if not OUTPUT_DIR.is_dir():
        raise FileNotFoundError(
            f"Bestaande experimentmap ontbreekt: {OUTPUT_DIR}"
        )
    existing_outputs = [path for path in _output_paths() if path.exists()]
    if existing_outputs:
        joined = "\n".join(str(path) for path in existing_outputs)
        raise RuntimeError(
            f"Rewrite+dense-output bestaat al; niets overschreven:\n{joined}"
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
        if [int(row["row_index"]) for row in rows] != list(
            range(VALIDATION_N)
        ):
            raise RuntimeError(f"{path.name}: ongeldige rijvolgorde")
        vector_rows[query_type] = rows

    load_experiment_env()
    backend = AzureQuestionOnlyBackend()
    index_names = set(backend.index_client.list_index_names())
    if AZURE_INDEX_NAME not in index_names:
        raise RuntimeError(f"Azure-index ontbreekt: {AZURE_INDEX_NAME}")
    document_count = backend.search_client.get_document_count()
    if document_count <= 0:
        raise RuntimeError("Azure-index bevat geen documenten")

    started_at = utc_now()
    manifest_path = RUN_DIR / "rewrite_dense_run_manifest.json"
    event_log = EventLog(LOGS_DIR / "rewrite_dense_events.jsonl")
    write_json(
        manifest_path,
        {
            "status": "running",
            "started_at": started_at,
            "platform": "azure",
            "strategy": STRATEGY,
            "azure_index": AZURE_INDEX_NAME,
            "validation_n": VALIDATION_N,
            "validation_seed": VALIDATION_SEED,
            "hit_key": "source_idx only",
            "vectors_reused": True,
            "vectors_regenerated": False,
            "source_vector_sha256": {
                query_type: sha256_file(path)
                for query_type, path in source_paths.items()
            },
        },
    )
    event_log.emit(
        "rewrite_dense_started",
        azure_index=AZURE_INDEX_NAME,
        n_documents=document_count,
    )

    try:
        summaries: list[dict] = []
        for query_type in QUERY_TYPES:
            summary, rows = _evaluate(
                backend,
                query_type,
                vector_rows[query_type],
            )
            write_jsonl(
                retrieval_output_dir("azure")
                / STRATEGY
                / f"{query_type}.jsonl",
                rows,
            )
            write_json(
                summary_output_dir("azure")
                / STRATEGY
                / f"{query_type}.json",
                summary,
            )
            summaries.append(summary)
            event_log.emit("query_type_completed", **summary)

        write_json(
            TABLES_DIR / "rewrite_dense_results_table.json",
            summaries,
        )
        numeric = {
            "azure": {
                STRATEGY: {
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
                }
            }
        }
        write_json(
            TABLES_DIR / "rewrite_dense_numeric_summary.json",
            numeric,
        )
        completed_at = utc_now()
        write_json(
            manifest_path,
            {
                "status": "completed",
                "started_at": started_at,
                "completed_at": completed_at,
                "platform": "azure",
                "strategy": STRATEGY,
                "azure_index": AZURE_INDEX_NAME,
                "validation_n": VALIDATION_N,
                "validation_seed": VALIDATION_SEED,
                "hit_key": "source_idx only",
                "vectors_reused": True,
                "vectors_regenerated": False,
                "n_runs": len(summaries),
                "source_vector_sha256": {
                    query_type: sha256_file(path)
                    for query_type, path in source_paths.items()
                },
            },
        )
        event_log.emit(
            "rewrite_dense_completed",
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
                "platform": "azure",
                "strategy": STRATEGY,
                "azure_index": AZURE_INDEX_NAME,
                "vectors_regenerated": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        event_log.emit(
            "rewrite_dense_failed",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise


if __name__ == "__main__":
    main()
