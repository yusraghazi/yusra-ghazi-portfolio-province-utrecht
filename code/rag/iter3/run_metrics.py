from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import statistics
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import rag.config  

from rag.config import ROOT
from rag.metrics.evaluate import _bertscore_f1
from rag.metrics.lint_ii_score import score_lint_ii
from rag.metrics.metrics_judge import (
    compute_ragas_metrics_detailed,
    get_judge_embeddings,
    judge_base_url,
    judge_embedding_model,
    judge_model_name,
)
from rag.iter3.common import (
    EXPECTED_ROWS,
    METRICS_DIR,
    OUTPUT_DIR,
    RUN_DIR,
    Iter3Run,
    append_jsonl_durable,
    atomic_write_json,
    load_progress_by_index,
    select_runs,
    utc_now,
)

METRIC_NAMES = (
    "hit_at_1",
    "hit_at_3",
    "ragas_context_relevance",
    "ragas_faithfulness",
    "ragas_answer_relevancy",
    "ragas_noise_sensitivity_relevant",
    "bertscore_f1_labse",
    "lint_ii",
    "fallback",
)


def _ok(score: float, details: dict[str, Any] | None = None) -> dict:
    value = float(score)
    if not math.isfinite(value):
        raise ValueError(f"Niet-eindige metriekwaarde: {value}")
    return {
        "status": "ok",
        "score": value,
        "details": details or {},
        "error": None,
    }


def _error(exc: Exception) -> dict:
    return {
        "status": "error",
        "score": None,
        "details": None,
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        },
    }


def _run_local_metric(
    function: Callable[[], dict],
) -> dict:
    try:
        return function()
    except Exception as exc:
        return _error(exc)


def _bertscore_outcome(answer: str, reference: str) -> dict:
    value = _bertscore_f1(answer, reference)
    if value is None:
        raise RuntimeError("BERTScore F1 returned None")
    return _ok(value, {"model": "sentence-transformers/LaBSE"})


def _lint_outcome(answer: str) -> dict:
    result = score_lint_ii(answer, active=True)
    if not result:
        raise RuntimeError("LiNT-II returned no result")
    score = result.get("lint_score")
    if score is None:
        raise RuntimeError("LiNT-II result has no lint_score")
    return _ok(
        float(score),
        {
            "level": result.get("moeilijkheidsniveau"),
            "raw": result,
        },
    )


def _generation_error_metrics(row: dict) -> dict[str, dict]:
    message = json.dumps(row.get("error"), ensure_ascii=False)
    outcomes: dict[str, dict] = {}
    for metric in METRIC_NAMES:
        try:
            raise RuntimeError(
                f"Generatie voor deze vraag mislukte: {message}"
            )
        except RuntimeError as exc:
            outcomes[metric] = _error(exc)
    return outcomes


def _metric_outcomes(row: dict) -> dict[str, dict]:
    if row.get("status") != "ok":
        return _generation_error_metrics(row)

    question = str(row["question"])
    answer = str(row["generated_answer"])
    reference = str(row["reference_answer"])
    contexts = [str(value) for value in row["contexts"]]
    outcomes = {
        "hit_at_1": _ok(
            int(bool(row["hit_at_1"])),
            {"correct_record_in_top_1": bool(row["hit_at_1"])},
        ),
        "hit_at_3": _ok(
            int(bool(row["hit_at_3"])),
            {"correct_record_in_top_3": bool(row["hit_at_3"])},
        ),
        "fallback": _ok(
            int(bool(row["fallback"])),
            {
                "is_fallback": bool(row["fallback"]),
                "correct_record_in_top_3": bool(row["hit_at_3"]),
            },
        ),
        "bertscore_f1_labse": _run_local_metric(
            lambda: _bertscore_outcome(answer, reference)
        ),
        "lint_ii": _run_local_metric(lambda: _lint_outcome(answer)),
    }
    try:
        ragas = compute_ragas_metrics_detailed(
            question=question,
            answer=answer,
            contexts=contexts,
            reference=reference,
            include_noise_sensitivity=True,
            verbose=False,
        )
    except Exception as exc:
        failed = _error(exc)
        ragas = {
            name: failed
            for name in (
                "ragas_context_relevance",
                "ragas_faithfulness",
                "ragas_answer_relevancy",
                "ragas_noise_sensitivity_relevant",
            )
        }
    outcomes.update(ragas)
    missing = set(METRIC_NAMES) - set(outcomes)
    if missing:
        raise RuntimeError(
            f"Interne fout: ontbrekende metric outcomes: {sorted(missing)}"
        )
    return outcomes


def _write_metric_failures(
    run: Iter3Run,
    row_index: int,
    outcomes: dict[str, dict],
) -> None:
    for metric_name, outcome in outcomes.items():
        if outcome["status"] != "error":
            continue
        append_jsonl_durable(
            run.metric_errors,
            {
                "timestamp": utc_now(),
                "run_id": run.stem,
                "row_index": row_index,
                "metric": metric_name,
                **outcome["error"],
            },
        )


def _failure_summary(
    rows: list[dict],
    metric_name: str,
) -> dict[str, Any]:
    outcomes = [row["metrics"][metric_name] for row in rows]
    failed = [
        outcome for outcome in outcomes if outcome["status"] == "error"
    ]
    reasons = Counter(
        (
            f"{outcome['error']['type']}: "
            f"{outcome['error']['message']}"
        )
        for outcome in failed
    )
    scores = [
        float(outcome["score"])
        for outcome in outcomes
        if outcome["status"] == "ok"
    ]
    return {
        "n_scores": len(outcomes),
        "n_success": len(scores),
        "n_failed": len(failed),
        "average": statistics.mean(scores) if scores else None,
        "failure_reasons": dict(sorted(reasons.items())),
    }


def _answer_relevancy_summary(rows: list[dict]) -> dict[str, Any]:
    successful = [
        row["metrics"]["ragas_answer_relevancy"]
        for row in rows
        if row["metrics"]["ragas_answer_relevancy"]["status"] == "ok"
    ]
    forced_zero = [
        outcome
        for outcome in successful
        if outcome["details"].get("forced_zero_by_noncommittal")
    ]
    remaining_scores = [
        float(outcome["score"])
        for outcome in successful
        if not outcome["details"].get("forced_zero_by_noncommittal")
    ]
    return {
        "n_success": len(successful),
        "n_noncommittal_zeros": len(forced_zero),
        "share_noncommittal_zeros": (
            len(forced_zero) / len(successful) if successful else None
        ),
        "average_excluding_noncommittal_zeros": (
            statistics.mean(remaining_scores)
            if remaining_scores
            else None
        ),
    }


def _fallback_summary(rows: list[dict]) -> dict[str, Any]:
    successful = [
        row for row in rows if row["metrics"]["fallback"]["status"] == "ok"
    ]
    fallbacks = [
        row
        for row in successful
        if bool(row["metrics"]["fallback"]["score"])
    ]
    with_hit = sum(
        bool(row["generation"]["hit_at_3"]) for row in fallbacks
    )
    return {
        "n_success": len(successful),
        "n_fallback": len(fallbacks),
        "fallback_rate": (
            len(fallbacks) / len(successful) if successful else None
        ),
        "fallback_with_hit_at_3": with_hit,
        "fallback_with_miss_at_3": len(fallbacks) - with_hit,
    }


def _materialize(run: Iter3Run, progress: dict[int, dict]) -> dict:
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
    summary = {
        "run_id": run.stem,
        "generator": run.generator,
        "query_type": run.query_type,
        "n_questions": len(rows),
        "n_questions_with_metric_errors": questions_with_errors,
        "metrics": metric_summaries,
        "answer_relevancy_details": _answer_relevancy_summary(rows),
        "fallback_details": _fallback_summary(rows),
        "judge_model": judge_model_name(),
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


def _run_one(run: Iter3Run) -> dict:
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
            f"row={row_index}",
            flush=True,
        )
    return _materialize(run, progress)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _ollama_metadata() -> dict[str, Any]:
    import requests

    base = judge_base_url()
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        root = base.rstrip("/")
        response = requests.post(
            f"{root}/api/show",
            json={"name": judge_model_name()},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        tags_response = requests.get(f"{root}/api/tags", timeout=30)
        tags_response.raise_for_status()
        models = tags_response.json().get("models", [])
        tag = next(
            (
                model
                for model in models
                if model.get("name") == judge_model_name()
                or model.get("model") == judge_model_name()
            ),
            {},
        )
        return {
            "status": "ok",
            "model": judge_model_name(),
            "digest": tag.get("digest"),
            "details": payload.get("details"),
            "modified_at": payload.get("modified_at"),
            "model_info": payload.get("model_info"),
        }
    except Exception as exc:
        return {
            "status": "error",
            "model": judge_model_name(),
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }


def _embedding_metadata() -> dict[str, Any]:
    embeddings = get_judge_embeddings()
    instance = getattr(embeddings, "model_instance", None)
    first_module = None
    try:
        first_module = instance[0] if instance is not None else None
    except Exception:
        first_module = None
    auto_model = getattr(first_module, "auto_model", None)
    config = getattr(auto_model, "config", None)
    return {
        "model": judge_embedding_model(),
        "device": getattr(embeddings, "device", None),
        "revision": getattr(config, "_commit_hash", None),
    }


def _update_experiment_config() -> None:
    path = RUN_DIR / "experiment_config.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    config["metrics"] = {
        "version": "v3",
        "ragas_version": _package_version("ragas"),
        "bertscore_model": "sentence-transformers/LaBSE",
        "lint_ii_version": _package_version("lint-ii"),
        "judge": _ollama_metadata(),
        "answer_relevancy_embeddings": _embedding_metadata(),
        "temperature": 0.0,
        "seed": 0,
        "metric_names": list(METRIC_NAMES),
        "noise_sensitivity_mode": "relevant",
    }
    config["created_or_updated_at"] = utc_now()
    atomic_write_json(path, config)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Metrics voor nieuwe iter3-generatie"
    )
    parser.add_argument(
        "--generator",
        choices=("gpt4o", "llama"),
        default=None,
    )
    parser.add_argument(
        "--query-type",
        choices=("exact", "paraphrase"),
        default=None,
    )
    args = parser.parse_args()
    selected = select_runs(
        generator=args.generator,
        query_type=args.query_type,
    )
    missing_generation = [
        str(run.output_json)
        for run in selected
        if not run.output_json.is_file()
    ]
    if missing_generation:
        raise RuntimeError(
            "Alle generatie moet gereed zijn vóór metrics. Ontbrekend:\n"
            + "\n".join(missing_generation)
        )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    _update_experiment_config()
    summaries = [_run_one(run) for run in selected]
    numeric_summary = {
        run.stem: summary
        for run, summary in zip(selected, summaries, strict=True)
    }
    atomic_write_json(
        METRICS_DIR / "numeric_summary.json",
        numeric_summary,
    )
    atomic_write_json(
        METRICS_DIR / "run_summary.json",
        {
            "completed_at": utc_now(),
            "n_runs": len(summaries),
            "n_questions_with_metric_errors": sum(
                int(summary["n_questions_with_metric_errors"])
                for summary in summaries
            ),
            "runs": summaries,
        },
    )


if __name__ == "__main__":
    main()
