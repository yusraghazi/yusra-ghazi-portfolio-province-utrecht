from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import statistics
import traceback
from pathlib import Path
from typing import Any

import rag.config

from rag.config import HOLDOUT_EVAL_CSV, ROOT
from rag.core.answer import (
    SYSTEM_PROMPT,
    _USER_TEMPLATE,
    build_question_for_prompt,
    hits_to_context,
    is_unknown_answer,
)
from rag.iter2.question_only_retrieval.build_indices import EmbeddingSession
from rag.iter3.run_generation import DenseRetriever, GPT4oGenerator, _render_generic_prompt
from rag.iter3.run_metrics import (
    METRIC_NAMES,
    _answer_relevancy_summary,
    _embedding_metadata,
    _error,
    _failure_summary,
    _fallback_summary,
    _metric_outcomes,
    _ollama_metadata,
    _write_metric_failures,
)
from rag.iter4.b1_gold_examples import (
    B1_GOLD_ONE_SHOT_SOURCE_IDX,
    format_b1_gold_one_shot_prefix,
)
from rag.heldout.common import (
    AZURE_INDEX_NAME,
    EXPECTED_ROWS,
    EXPERIMENT_DIR,
    INPUTS_DIR,
    LOGS_DIR,
    METRICS_DIR,
    PROGRESS_DIR,
    QUERY_TYPES,
    RUNS,
    SEED,
    TEMPERATURE,
    TOP_K,
    VECTOR_FIELD,
    HoldoutRun,
    append_jsonl_durable,
    atomic_write_json,
    hash_files,
    load_jsonl,
    load_progress_by_index,
    sha256_file,
    sha256_text,
    utc_now,
)
from rag.heldout.iter4_guard import assert_no_leesplank_pipeline
from rag.heldout.load_holdout import HOLDOUT_EVAL_JSON, load_holdout_eval, query_text


def _mean(values: list[Any]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.mean(clean) if clean else None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _prompt_payload(
    *,
    question: str,
    hits: list[Any],
) -> tuple[list[dict[str, str]], dict[str, Any], list[str]]:
    context = hits_to_context(hits, question=question)
    prompt_question = build_question_for_prompt(question, hits)
    prefix = format_b1_gold_one_shot_prefix()
    user_prompt = prefix + _USER_TEMPLATE.format(
        context=context,
        question=prompt_question,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    contexts = [
        (
            f"Vraag: {hit.metadata.get('vraag', '')}\n"
            f"Antwoord: {hit.metadata.get('antwoord', '')}"
        )
        for hit in hits
    ]
    full_prompt = {
        "messages": messages,
        "rendered_text": _render_generic_prompt(messages),
        "prompt_question": prompt_question,
        "prompt_variant": "one_shot",
        "example_source_idxs": [B1_GOLD_ONE_SHOT_SOURCE_IDX],
    }
    return messages, full_prompt, contexts


def _ensure_query_vectors(
    *,
    query_type: str,
    rows: list[dict[str, Any]],
    embedder: EmbeddingSession,
    path: Path,
) -> dict[int, dict[str, Any]]:
    existing = load_jsonl(path)
    by_source: dict[int, dict[str, Any]] = {}
    for item in existing:
        source_idx = int(item["source_idx"])
        if source_idx in by_source:
            raise RuntimeError(f"Dubbele source_idx={source_idx} in {path}")
        by_source[source_idx] = item

    missing = [
        row
        for row in rows
        if int(row["source_idx"]) not in by_source
    ]
    if missing:
        texts = [query_text(row, query_type) for row in missing]
        print(
            f"[vectors:{query_type}] embed {len(texts)} queries",
            flush=True,
        )
        matrix = embedder.embed(texts)
        if len(matrix) != len(missing):
            raise RuntimeError("Embedding-batchlengte komt niet overeen")
        for row, vector in zip(missing, matrix, strict=True):
            payload = {
                "row_index": int(row["row_index"]),
                "source_idx": int(row["source_idx"]),
                "query_type": query_type,
                "original_text": query_text(row, query_type),
                "original_vector": [float(value) for value in vector.tolist()],
            }
            append_jsonl_durable(path, payload)
            by_source[payload["source_idx"]] = payload

    if len(by_source) < EXPECTED_ROWS:
        raise RuntimeError(
            f"{path}: {len(by_source)} vectoren; verwacht {EXPECTED_ROWS}"
        )
    for row in rows:
        source_idx = int(row["source_idx"])
        item = by_source[source_idx]
        question = query_text(row, query_type)
        if str(item["original_text"]).strip() != question:
            raise RuntimeError(
                f"Vectortekst komt niet overeen voor source_idx={source_idx}"
            )
        vector = item["original_vector"]
        if len(vector) != 1536:
            raise RuntimeError(
                f"Queryvector source_idx={source_idx} heeft dimensie "
                f"{len(vector)}; verwacht 1536"
            )
    return by_source


def _materialize_generation(
    run: HoldoutRun,
    progress: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if len(progress) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.stem}: {len(progress)}/{EXPECTED_ROWS} generation rows"
        )
    rows = [progress[index] for index in range(EXPECTED_ROWS)]
    successful = [row for row in rows if row["status"] == "ok"]
    source_idxs = [
        int(row["source_idx"])
        for row in rows
        if isinstance(row.get("source_idx"), int)
    ]
    if len(set(source_idxs)) != EXPECTED_ROWS:
        raise RuntimeError(f"{run.stem}: generation source_idx is niet uniek")
    summary = {
        "run_id": run.stem,
        "generator": run.generator,
        "prompt_variant": run.prompt_variant,
        "query_type": run.query_type,
        "n_questions": len(rows),
        "n_success": len(successful),
        "n_errors": len(rows) - len(successful),
        "n_paired": len(set(source_idxs)),
        "paired_on": "source_idx",
        "retrieval": {
            "platform": "azure_ai_search",
            "index_name": AZURE_INDEX_NAME,
            "vector_field": VECTOR_FIELD,
            "strategy": "dense_only",
            "top_k": TOP_K,
            "query_rewriting": False,
            "embedding": "text-embedding-3-small",
        },
        "temperature": TEMPERATURE,
        "seed": SEED,
        "hit_rate_at_1": (
            sum(int(row["hit_at_1"]) for row in successful) / len(successful)
            if successful
            else None
        ),
        "hit_rate_at_3": (
            sum(int(row["hit_at_3"]) for row in successful) / len(successful)
            if successful
            else None
        ),
        "fallback_rate": (
            sum(int(row["fallback"]) for row in successful) / len(successful)
            if successful
            else None
        ),
        "generator_latency_ms_mean": _mean(
            [row.get("generator_latency_ms") for row in successful]
        ),
        "output_tokens_mean": _mean(
            [row.get("output_tokens") for row in successful]
        ),
        "input_tokens_mean": _mean(
            [row.get("input_tokens") for row in successful]
        ),
    }
    atomic_write_json(
        run.output_json,
        {
            "summary": summary,
            "rows": rows,
            "notes": {
                "checkpoint_jsonl": str(run.generation_progress),
                "error_log": str(run.generation_errors),
            },
        },
    )
    return summary


def _run_generation(
    *,
    run: HoldoutRun,
    rows: list[dict[str, Any]],
    vectors: dict[int, dict[str, Any]],
    retriever: DenseRetriever,
    generator: GPT4oGenerator,
) -> dict[str, Any]:
    if run.output_json.is_file():
        existing = json.loads(run.output_json.read_text(encoding="utf-8"))
        existing_rows = existing.get("rows", [])
        if len(existing_rows) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Existing final output is incomplete: {run.output_json}"
            )
        return dict(existing["summary"])

    progress = load_progress_by_index(run.generation_progress)
    for row in rows:
        row_index = int(row["row_index"])
        if row_index in progress:
            continue
        started_at = utc_now()
        question = ""
        source_idx = int(row["source_idx"])
        try:
            question = query_text(row, run.query_type)
            vector_row = vectors[source_idx]
            if int(vector_row["source_idx"]) != source_idx:
                raise ValueError("Vector source_idx mismatch")
            if str(vector_row["original_text"]).strip() != question:
                raise ValueError("Vector text does not match query")
            hits, retrieved = retriever.retrieve(vector_row["original_vector"])
            if len(hits) != TOP_K:
                raise ValueError(
                    f"Retrieval returned {len(hits)} hits; expected {TOP_K}"
                )
            messages, full_prompt, contexts = _prompt_payload(
                question=question,
                hits=hits,
            )
            generated = generator.generate(messages)
            answer = generated.pop("answer")
            retrieved_source_idxs = [
                int(record["source_idx"]) for record in retrieved
            ]
            row_payload = {
                "status": "ok",
                "run_id": run.stem,
                "row_index": row_index,
                "query_type": run.query_type,
                "generator": run.generator,
                "prompt_variant": run.prompt_variant,
                "question": question,
                "reference_answer": row["reference_answer"],
                "source_idx": source_idx,
                "retrieved_records": retrieved,
                "retrieved_ids": [record["id"] for record in retrieved],
                "retrieved_source_idxs": retrieved_source_idxs,
                "contexts": contexts,
                "hit_at_1": source_idx in retrieved_source_idxs[:1],
                "hit_at_3": source_idx in retrieved_source_idxs[:3],
                "full_prompt": full_prompt,
                "generated_answer": answer,
                **generated,
                "temperature": TEMPERATURE,
                "seed": SEED,
                "fallback": is_unknown_answer(answer),
                "started_at": started_at,
                "completed_at": utc_now(),
                "error": None,
            }
        except Exception as exc:
            row_payload = {
                "status": "error",
                "run_id": run.stem,
                "row_index": row_index,
                "query_type": run.query_type,
                "generator": run.generator,
                "prompt_variant": run.prompt_variant,
                "question": question,
                "source_idx": source_idx,
                "started_at": started_at,
                "completed_at": utc_now(),
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
            append_jsonl_durable(run.generation_errors, row_payload)
        append_jsonl_durable(run.generation_progress, row_payload)
        progress[row_index] = row_payload
        print(
            f"[{run.stem}] {len(progress)}/{EXPECTED_ROWS} "
            f"row={row_index} source_idx={source_idx} "
            f"status={row_payload['status']}",
            flush=True,
        )
    return _materialize_generation(run, progress)


def _materialize_metrics(
    run: HoldoutRun,
    progress: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if len(progress) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.stem}: {len(progress)}/{EXPECTED_ROWS} metricsrijen"
        )
    rows = [progress[index] for index in range(EXPECTED_ROWS)]
    metric_summaries = {
        name: _failure_summary(rows, name) for name in METRIC_NAMES
    }
    questions_with_errors = sum(
        any(
            outcome["status"] == "error"
            for outcome in row["metrics"].values()
        )
        for row in rows
    )
    ok_rows = [row for row in rows if row.get("generation", {}).get("status") == "ok"]
    summary = {
        "run_id": run.stem,
        "generator": run.generator,
        "prompt_variant": run.prompt_variant,
        "query_type": run.query_type,
        "n_questions": len(rows),
        "n_questions_with_metric_errors": questions_with_errors,
        "metrics": metric_summaries,
        "answer_relevancy_details": _answer_relevancy_summary(rows),
        "fallback_details": _fallback_summary(rows),
        "generator_latency_ms_mean": _mean(
            [row.get("generator_latency_ms") for row in ok_rows]
        ),
        "output_tokens_mean": _mean(
            [row.get("output_tokens") for row in ok_rows]
        ),
        "judge_model": "qwen2.5:32b",
        "metrics_version": "v3",
    }
    atomic_write_json(
        run.metrics_output_json,
        {
            "summary": summary,
            "rows": rows,
            "notes": {
                "generation_input": str(run.output_json),
                "checkpoint_jsonl": str(run.metrics_progress),
                "metric_failure_log": str(run.metric_errors),
            },
        },
    )
    return summary


def _run_metrics(run: HoldoutRun) -> dict[str, Any]:
    if not run.output_json.is_file():
        raise FileNotFoundError(
            f"Generatierun ontbreekt; metrics starten niet: {run.output_json}"
        )
    generation = json.loads(run.output_json.read_text(encoding="utf-8"))
    generation_rows = generation.get("rows", [])
    if len(generation_rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.output_json}: {len(generation_rows)} rijen; "
            f"verwacht {EXPECTED_ROWS}"
        )
    if run.metrics_output_json.is_file():
        existing = json.loads(
            run.metrics_output_json.read_text(encoding="utf-8")
        )
        if len(existing.get("rows", [])) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Bestaande metrics-output onvolledig: "
                f"{run.metrics_output_json}"
            )
        return dict(existing["summary"])

    progress = load_progress_by_index(run.metrics_progress)
    for row_index, generation_row in enumerate(generation_rows):
        if row_index in progress:
            continue
        if int(generation_row.get("row_index", row_index)) != row_index:
            raise RuntimeError(
                f"{run.stem}: generation row_index mismatch at {row_index}"
            )
        if generation_row.get("source_idx") is None:
            raise RuntimeError(
                f"{run.stem}: generation row {row_index} mist source_idx"
            )
        try:
            outcomes = _metric_outcomes(generation_row)
        except Exception as exc:
            outcomes = {}
            for metric_name in METRIC_NAMES:
                outcomes[metric_name] = _error(exc)
        _write_metric_failures(run, row_index, outcomes)
        row_payload = {
            "run_id": run.stem,
            "row_index": row_index,
            "generator": run.generator,
            "prompt_variant": run.prompt_variant,
            "query_type": run.query_type,
            "question": generation_row.get("question"),
            "source_idx": generation_row.get("source_idx"),
            "retrieved_ids": generation_row.get("retrieved_ids"),
            "retrieved_source_idxs": generation_row.get(
                "retrieved_source_idxs"
            ),
            "correct_record_in_top_3": generation_row.get("hit_at_3"),
            "full_prompt": generation_row.get("full_prompt"),
            "generated_answer": generation_row.get("generated_answer"),
            "generator_latency_ms": generation_row.get(
                "generator_latency_ms"
            ),
            "input_tokens": generation_row.get("input_tokens"),
            "output_tokens": generation_row.get("output_tokens"),
            "generation": generation_row,
            "metrics": outcomes,
            "completed_at": utc_now(),
        }
        append_jsonl_durable(run.metrics_progress, row_payload)
        progress[row_index] = row_payload
        print(
            f"[metrics:{run.stem}] {len(progress)}/{EXPECTED_ROWS} "
            f"row={row_index} source_idx={generation_row.get('source_idx')}",
            flush=True,
        )
    return _materialize_metrics(run, progress)


def _code_paths() -> list[Path]:
    return [
        path
        for path in (
            Path(__file__),
            ROOT / "rag" / "heldout" / "common.py",
            ROOT / "rag" / "heldout" / "load_holdout.py",
            ROOT / "rag" / "heldout" / "iter4_guard.py",
            ROOT / "rag" / "iter4" / "b1_gold_examples.py",
            ROOT / "rag" / "iter3" / "run_generation.py",
            ROOT / "rag" / "iter3" / "run_metrics.py",
            ROOT / "rag" / "metrics" / "metrics_judge.py",
            ROOT / "rag" / "metrics" / "evaluate.py",
            ROOT / "rag" / "metrics" / "lint_ii_score.py",
            ROOT / "rag" / "core" / "answer.py",
            ROOT / "rag" / "core" / "retrieve.py",
            ROOT / "rag" / "config.py",
        )
        if path.is_file()
    ]


def _write_experiment_config(
    *,
    generator: GPT4oGenerator,
    embedder: EmbeddingSession,
    holdout: dict[str, Any],
) -> None:
    path = EXPERIMENT_DIR / "experiment_config.json"
    if path.exists():
        return
    prompt_components = {
        "system": SYSTEM_PROMPT,
        "one_shot_prefix": format_b1_gold_one_shot_prefix(),
        "user_template": _USER_TEMPLATE,
        "example_source_idx": B1_GOLD_ONE_SHOT_SOURCE_IDX,
    }
    _write_exclusive(
        path,
        {
            "experiment": "heldout/rag",
            "created_at": utc_now(),
            "output_dir": str(EXPERIMENT_DIR),
            "n": EXPECTED_ROWS,
            "paired_on": "source_idx",
            "holdout": {
                "eval_csv": str(HOLDOUT_EVAL_CSV),
                "eval_csv_sha256": sha256_file(HOLDOUT_EVAL_CSV),
                "eval_json": str(HOLDOUT_EVAL_JSON),
                "n_paired": holdout["n_paired"],
                "paired_on": "source_idx",
            },
            "retrieval": {
                "platform": "azure_ai_search",
                "index_name": AZURE_INDEX_NAME,
                "vector_field": VECTOR_FIELD,
                "strategy": "dense_only",
                "top_k": TOP_K,
                "query_rewriting": False,
                "embedding": {
                    "model": "text-embedding-3-small",
                    **embedder.public_metadata(),
                },
            },
            "generation": {
                "model": generator.metadata(),
                "prompt_variant": "one_shot",
                "temperature": TEMPERATURE,
                "seed": SEED,
                "one_shot_example_source_idx": B1_GOLD_ONE_SHOT_SOURCE_IDX,
            },
            "metrics": {
                "version": "v3",
                "metric_names": list(METRIC_NAMES),
                "ragas_version": _package_version("ragas"),
                "judge": _ollama_metadata(),
                "answer_relevancy_embeddings": _embedding_metadata(),
                "bertscore_model": "sentence-transformers/LaBSE",
                "lint_ii_version": _package_version("lint-ii"),
                "noise_sensitivity_mode": "relevant",
                "answer_relevancy": (
                    "noncommittal zeros + mean excluding those zeros"
                ),
                "temperature": 0.0,
                "seed": 0,
            },
            "prompt": {
                "sha256": sha256_text(
                    json.dumps(
                        prompt_components,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                ),
                "components": prompt_components,
            },
            "code_sha256": hash_files(_code_paths()),
            "durability": {
                "checkpoint_after_every_question": True,
                "resume_by_row_index": True,
                "vectors_resume_by_source_idx": True,
                "question_errors_do_not_abort_run": True,
            },
        },
    )


def _write_summaries(
    generation_summaries: list[dict[str, Any]],
    metric_summaries: list[dict[str, Any]],
) -> None:
    headline = {}
    for run, generation, metrics in zip(
        RUNS, generation_summaries, metric_summaries, strict=True
    ):
        relevancy = metrics["answer_relevancy_details"]
        headline[run.query_type] = {
            "hr@1": metrics["metrics"]["hit_at_1"]["average"],
            "hr@3": metrics["metrics"]["hit_at_3"]["average"],
            "faithfulness": metrics["metrics"]["ragas_faithfulness"]["average"],
            "context_relevance": metrics["metrics"]["ragas_context_relevance"][
                "average"
            ],
            "noise_sensitivity": metrics["metrics"][
                "ragas_noise_sensitivity_relevant"
            ]["average"],
            "answer_relevancy_mean": metrics["metrics"][
                "ragas_answer_relevancy"
            ]["average"],
            "answer_relevancy_n_noncommittal_zeros": relevancy[
                "n_noncommittal_zeros"
            ],
            "answer_relevancy_mean_excluding_noncommittal_zeros": relevancy[
                "average_excluding_noncommittal_zeros"
            ],
            "bertscore_labse": metrics["metrics"]["bertscore_f1_labse"][
                "average"
            ],
            "lint_ii": metrics["metrics"]["lint_ii"]["average"],
            "fallback_rate": metrics["fallback_details"]["fallback_rate"],
            "generator_latency_ms_mean": generation[
                "generator_latency_ms_mean"
            ],
            "output_tokens_mean": generation["output_tokens_mean"],
        }
    outputs = (
        (
            EXPERIMENT_DIR / "generation_summary.json",
            {
                "completed_at": utc_now(),
                "n_runs": len(generation_summaries),
                "n_questions_with_errors": sum(
                    int(summary["n_errors"])
                    for summary in generation_summaries
                ),
                "runs": generation_summaries,
            },
        ),
        (
            METRICS_DIR / "numeric_summary.json",
            {
                run.stem: summary
                for run, summary in zip(RUNS, metric_summaries, strict=True)
            },
        ),
        (
            METRICS_DIR / "run_summary.json",
            {
                "completed_at": utc_now(),
                "n_runs": len(metric_summaries),
                "n_questions_with_metric_errors": sum(
                    int(summary["n_questions_with_metric_errors"])
                    for summary in metric_summaries
                ),
                "runs": metric_summaries,
            },
        ),
        (
            EXPERIMENT_DIR / "headline_metrics.json",
            {
                "completed_at": utc_now(),
                "n": EXPECTED_ROWS,
                "paired_on": "source_idx",
                "rag": headline,
            },
        ),
    )
    for path, payload in outputs:
        if not path.exists():
            _write_exclusive(path, payload)


def _question_count(path: Path) -> int:
    if path.suffix == ".jsonl":
        return len(
            {
                int(row["row_index"])
                for row in load_jsonl(path)
                if row.get("row_index") is not None
            }
        )
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows") if isinstance(payload, dict) else None
        return len(rows) if isinstance(rows, list) else 0
    return 0


def _write_manifest() -> None:
    manifest_path = LOGS_DIR / "manifest.json"
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise RuntimeError(f"Bestaand manifest is incompleet: {manifest_path}")
        return
    checks: dict[str, Any] = {}
    failures: list[str] = []
    for run in RUNS:
        generation_n = _question_count(run.output_json)
        metrics_n = _question_count(run.metrics_output_json)
        metrics_payload = json.loads(
            run.metrics_output_json.read_text(encoding="utf-8")
        )
        metric_failures = {
            metric: {
                "n_failed": summary["n_failed"],
                "failure_reasons": summary["failure_reasons"],
            }
            for metric, summary in metrics_payload["summary"][
                "metrics"
            ].items()
        }
        checks[run.stem] = {
            "generation_questions": generation_n,
            "metrics_questions": metrics_n,
            "metric_failures": metric_failures,
        }
        if generation_n != EXPECTED_ROWS:
            failures.append(
                f"{run.stem}: generation={generation_n}, "
                f"expected={EXPECTED_ROWS}"
            )
        if metrics_n != EXPECTED_ROWS:
            failures.append(
                f"{run.stem}: metrics={metrics_n}, expected={EXPECTED_ROWS}"
            )
    files = sorted(
        file_path
        for file_path in EXPERIMENT_DIR.rglob("*")
        if file_path.is_file()
        and file_path != manifest_path
        and not file_path.name.endswith(".tmp")
    )
    _write_exclusive(
        manifest_path,
        {
            "created_at": utc_now(),
            "status": "complete" if not failures else "incomplete",
            "expected_questions_per_run": EXPECTED_ROWS,
            "paired_on": "source_idx",
            "validation_failures": failures,
            "run_checks": checks,
            "n_files": len(files),
            "files": [
                {
                    "path": str(file_path.relative_to(EXPERIMENT_DIR)),
                    "sha256": sha256_file(file_path),
                    "size_bytes": file_path.stat().st_size,
                    "n_questions": _question_count(file_path),
                }
                for file_path in files
            ],
        },
    )
    if failures:
        raise RuntimeError("\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="heldout holdout one-shot GPT-4o dense k=3, n=235"
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Verify completed outputs and write the final manifest",
    )
    args = parser.parse_args()
    if args.manifest_only:
        _write_manifest()
        print(LOGS_DIR / "manifest.json", flush=True)
        return

    assert_no_leesplank_pipeline(strict=True)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)

    holdout = load_holdout_eval(write=True)
    if int(holdout["n_paired"]) != EXPECTED_ROWS:
        raise RuntimeError(
            f"n_paired={holdout['n_paired']}; verwacht {EXPECTED_ROWS}"
        )
    rows = holdout["rows"]
    embedder = EmbeddingSession()
    deployment = str(embedder.deployment)
    if "text-embedding-3-small" not in deployment:
        raise RuntimeError(
            "Holdout vereist text-embedding-3-small; "
            f"deployment={deployment}"
        )
    retriever = DenseRetriever()
    generator = GPT4oGenerator()

    print("[1/3] Queryvectors (text-embedding-3-small)", flush=True)
    vectors_by_type = {
        query_type: _ensure_query_vectors(
            query_type=query_type,
            rows=rows,
            embedder=embedder,
            path=HoldoutRun(query_type=query_type).vector_jsonl,
        )
        for query_type in QUERY_TYPES
    }

    print("[2/3] Generatie: one-shot GPT-4o dense k=3", flush=True)
    generation_summaries = [
        _run_generation(
            run=run,
            rows=rows,
            vectors=vectors_by_type[run.query_type],
            retriever=retriever,
            generator=generator,
        )
        for run in RUNS
    ]
    if any(summary["n_errors"] for summary in generation_summaries):
        raise RuntimeError(
            "Generation contains errors; metrics were not started"
        )

    print("[3/3] Metrics met Qwen 2.5 32B", flush=True)
    metric_summaries = [_run_metrics(run) for run in RUNS]
    _write_experiment_config(
        generator=generator,
        embedder=embedder,
        holdout=holdout,
    )
    _write_summaries(
        generation_summaries,
        metric_summaries,
    )
    _write_manifest()
    print(
        json.dumps(
            {
                "status": "complete",
                "output_dir": str(EXPERIMENT_DIR),
                "n_paired": EXPECTED_ROWS,
                "runs": [run.stem for run in RUNS],
                "headline": str(EXPERIMENT_DIR / "headline_metrics.json"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
