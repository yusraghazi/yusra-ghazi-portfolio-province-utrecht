"""Iteratie 5: tekstvereenvoudiging genereren en scoren (in-prompt, post-hoc, beide)."""


from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.config import (
    ITER4_PROMPTING_DIR,
    ITER5_SIMPLIFICATION_DIR,
    ROOT,
    leesplank_model,
)
from rag.core.answer import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_NEUTRAL,
    _USER_TEMPLATE,
    _USER_TEMPLATE_NEUTRAL,
    build_question_for_prompt,
    hits_to_context,
    is_unknown_answer,
)
from rag.core.retrieve import Hit
from rag.iter3.common import (
    EXPECTED_ROWS,
    SEED,
    TEMPERATURE,
    append_jsonl_durable,
    atomic_write_json,
    hash_files,
    load_jsonl,
    load_progress_by_index,
    sha256_file,
    sha256_text,
    utc_now,
)
from rag.iter3.run_generation import GPT4oGenerator, _render_generic_prompt
from rag.iter3.run_metrics import (
    METRIC_NAMES,
    _embedding_metadata,
    _ollama_metadata,
    _run_one as run_metrics,
)
from rag.iter4.b1_gold_examples import (
    B1_GOLD_ONE_SHOT_SOURCE_IDX,
    _format_demo_block,
    b1_gold_example_by_idx,
    format_b1_gold_one_shot_prefix,
)
from rag.iter5.official_leesplank import load_leesplank, simplify_official


EXPERIMENT_DIR = ITER5_SIMPLIFICATION_DIR
RUN_DIR = EXPERIMENT_DIR / "run"
METRICS_DIR = RUN_DIR
LOGS_DIR = RUN_DIR / "logs"
PROGRESS_DIR = EXPERIMENT_DIR
TOP_K = 3
EXAMPLE_COUNT = 5
CONDITIONS = ("in_prompt", "post_hoc", "beide")
QUERY_TYPES = ("exact", "paraphrase")


@dataclass(frozen=True)
class Iter5Run:
    condition: str
    query_type: str
    generator: str = "gpt4o"

    @property
    def stem(self) -> str:
        return f"eval_{self.generator}_{self.condition}_{self.query_type}"

    @property
    def condition_dir(self) -> Path:
        folder = "both" if self.condition == "beide" else self.condition
        return EXPERIMENT_DIR / folder / self.query_type

    @property
    def output_json(self) -> Path:
        return self.condition_dir / "answers.json"

    @property
    def generation_progress(self) -> Path:
        return self.condition_dir / "progress" / "generation.jsonl"

    @property
    def generation_errors(self) -> Path:
        return self.condition_dir / "logs" / "errors.jsonl"

    @property
    def metrics_output_json(self) -> Path:
        return self.condition_dir / "scores.json"

    @property
    def metrics_progress(self) -> Path:
        return self.condition_dir / "progress" / "scores.jsonl"

    @property
    def metric_errors(self) -> Path:
        return self.condition_dir / "logs" / "failures.jsonl"

    @property
    def iter4_generation(self) -> Path:
        return ITER4_PROMPTING_DIR / "one_shot" / self.query_type / "answers.json"

    @property
    def iter4_metrics(self) -> Path:
        return ITER4_PROMPTING_DIR / "one_shot" / self.query_type / "scores.json"


RUNS = tuple(
    Iter5Run(condition=condition, query_type=query_type)
    for condition in CONDITIONS
    for query_type in QUERY_TYPES
)


def _load_iter4_one_shot_rows(query_type: str) -> list[dict[str, Any]]:
    path = ITER4_PROMPTING_DIR / "one_shot" / query_type / "answers.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{path}: {len(rows)} rijen; verwacht {EXPECTED_ROWS}"
        )
    failed = [
        row.get("row_index")
        for row in rows
        if row.get("status") != "ok"
    ]
    if failed:
        raise RuntimeError(f"iter4 one-shot bevat fouten: {failed}")
    return rows


def _hits_from_records(records: list[dict[str, Any]]) -> list[Hit]:
    return [
        Hit(
            id=int(record["source_idx"]),
            score=float(record.get("score") or 0.0),
            metadata={
                "source_idx": int(record["source_idx"]),
                "vraag": record.get("vraag", ""),
                "antwoord": record.get("antwoord", ""),
            },
        )
        for record in records
    ]


def _format_post_hoc_one_shot_prefix() -> str:
    ex = b1_gold_example_by_idx(B1_GOLD_ONE_SHOT_SOURCE_IDX)
    return "Voorbeeld:\n\n" + _format_demo_block(ex)


def _post_hoc_messages(baseline_row: dict[str, Any]) -> tuple[
    list[dict[str, str]],
    dict[str, Any],
]:
    hits = _hits_from_records(baseline_row["retrieved_records"])
    question = str(baseline_row["question"])
    context = hits_to_context(hits, question=question)
    prompt_question = build_question_for_prompt(question, hits)
    prefix = _format_post_hoc_one_shot_prefix()
    user_prompt = prefix + _USER_TEMPLATE_NEUTRAL.format(
        context=context,
        question=prompt_question,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_NEUTRAL},
        {"role": "user", "content": user_prompt},
    ]
    return messages, {
        "messages": messages,
        "rendered_text": _render_generic_prompt(messages),
        "prompt_question": prompt_question,
        "prompt_variant": "one_shot_without_simplification_instructions",
        "example_source_idxs": [B1_GOLD_ONE_SHOT_SOURCE_IDX],
        "simplification_instructions_removed": True,
    }


def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _materialize_generation(
    run: Iter5Run,
    progress: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if len(progress) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.stem}: {len(progress)}/{EXPECTED_ROWS} generation rows"
        )
    rows = [progress[index] for index in range(EXPECTED_ROWS)]
    successful = [row for row in rows if row["status"] == "ok"]
    summary = {
        "run_id": run.stem,
        "generator": run.generator,
        "condition": run.condition,
        "query_type": run.query_type,
        "n_questions": len(rows),
        "n_success": len(successful),
        "n_errors": len(rows) - len(successful),
        "retrieval": {
            "platform": "azure_ai_search",
            "index_name": "windenergie-qa-index-question-only-v1",
            "vector_field": "question_vector",
            "strategy": "dense_only",
            "top_k": TOP_K,
            "query_rewriting": False,
            "contexts_reused_from": str(run.iter4_generation),
        },
        "prompt_variant": "one_shot",
        "example_source_idxs": [B1_GOLD_ONE_SHOT_SOURCE_IDX],
        "temperature": TEMPERATURE,
        "seed": SEED,
        "leesplank_applied": run.condition != "in_prompt",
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
    }
    if not run.output_json.exists():
        atomic_write_json(
            run.output_json,
            {
                "summary": summary,
                "rows": rows,
                "notes": {
                    "checkpoint_jsonl": str(run.generation_progress),
                    "error_log": str(run.generation_errors),
                    "iter4_one_shot_source": str(run.iter4_generation),
                },
            },
        )
    return summary


def _copy_in_prompt_metrics(run: Iter5Run) -> None:
    if run.metrics_output_json.exists():
        return
    source = json.loads(run.iter4_metrics.read_text(encoding="utf-8"))
    source["summary"]["run_id"] = run.stem
    source["summary"]["condition"] = run.condition
    for row in source.get("rows", []):
        row["run_id"] = run.stem
        row["condition"] = run.condition
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run.metrics_output_json, source)


def _run_in_prompt(run: Iter5Run) -> dict[str, Any]:
    if run.output_json.is_file():
        existing = json.loads(run.output_json.read_text(encoding="utf-8"))
        if len(existing.get("rows", [])) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Bestaande output is onvolledig: {run.output_json}"
            )
        _copy_in_prompt_metrics(run)
        return dict(existing["summary"])

    progress = load_progress_by_index(run.generation_progress)
    for baseline_row in _load_iter4_one_shot_rows(run.query_type):
        row_index = int(baseline_row["row_index"])
        if row_index in progress:
            continue
        answer = str(baseline_row["generated_answer"])
        row_payload = {
            **baseline_row,
            "status": "ok",
            "run_id": run.stem,
            "condition": run.condition,
            "prompt_variant": "one_shot",
            "answer_before_leesplank": answer,
            "answer_after_leesplank": answer,
            "generated_answer": answer,
            "leesplank_applied": False,
            "leesplank_latency_ms": 0,
            "leesplank_input_tokens": 0,
            "leesplank_output_tokens": 0,
            "copied_from": str(run.iter4_generation),
            "error": None,
        }
        append_jsonl_durable(run.generation_progress, row_payload)
        progress[row_index] = row_payload
        print(
            f"[{run.stem}] {len(progress)}/{EXPECTED_ROWS} "
            f"row={row_index} status=copied",
            flush=True,
        )
    summary = _materialize_generation(run, progress)
    _copy_in_prompt_metrics(run)
    return summary


def _apply_leesplank_or_error(
    *,
    run: Iter5Run,
    baseline_row: dict[str, Any],
    source_answer: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    started_at = utc_now()
    try:
        simplified = simplify_official(source_answer)
        answer = simplified.pop("answer")
        return {
            "status": "ok",
            "run_id": run.stem,
            "row_index": baseline_row["row_index"],
            "query_type": run.query_type,
            "generator": run.generator,
            "condition": run.condition,
            "prompt_variant": "one_shot",
            "question": baseline_row["question"],
            "reference_answer": baseline_row["reference_answer"],
            "source_idx": baseline_row["source_idx"],
            "retrieved_records": baseline_row["retrieved_records"],
            "retrieved_ids": baseline_row["retrieved_ids"],
            "retrieved_source_idxs": baseline_row["retrieved_source_idxs"],
            "contexts": baseline_row["contexts"],
            "hit_at_1": baseline_row["hit_at_1"],
            "hit_at_3": baseline_row["hit_at_3"],
            "answer_before_leesplank": source_answer,
            "answer_after_leesplank": answer,
            "generated_answer": answer,
            "leesplank_applied": True,
            "temperature": TEMPERATURE,
            "seed": SEED,
            "fallback": is_unknown_answer(answer),
            "started_at": started_at,
            "completed_at": utc_now(),
            "error": None,
            **extra,
            **simplified,
        }
    except Exception as exc:
        row_payload = {
            "status": "error",
            "run_id": run.stem,
            "row_index": baseline_row["row_index"],
            "query_type": run.query_type,
            "generator": run.generator,
            "condition": run.condition,
            "question": baseline_row.get("question"),
            "source_idx": baseline_row.get("source_idx"),
            "started_at": started_at,
            "completed_at": utc_now(),
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        }
        append_jsonl_durable(run.generation_errors, row_payload)
        return row_payload


def _run_post_hoc(run: Iter5Run, generator: GPT4oGenerator) -> dict[str, Any]:
    if run.output_json.is_file():
        existing = json.loads(run.output_json.read_text(encoding="utf-8"))
        if len(existing.get("rows", [])) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Bestaande output is onvolledig: {run.output_json}"
            )
        return dict(existing["summary"])

    progress = load_progress_by_index(run.generation_progress)
    for baseline_row in _load_iter4_one_shot_rows(run.query_type):
        row_index = int(baseline_row["row_index"])
        if row_index in progress:
            continue
        try:
            messages, full_prompt = _post_hoc_messages(baseline_row)
            generated = generator.generate(messages)
            source_answer = generated.pop("answer")
            extra = {
                "full_prompt": full_prompt,
                "generator_latency_ms": generated["generator_latency_ms"],
                "input_tokens": generated["input_tokens"],
                "output_tokens": generated["output_tokens"],
                "model_reported": generated.get("model_reported"),
                "system_fingerprint": generated.get("system_fingerprint"),
            }
            row_payload = _apply_leesplank_or_error(
                run=run,
                baseline_row=baseline_row,
                source_answer=source_answer,
                extra=extra,
            )
        except Exception as exc:
            row_payload = {
                "status": "error",
                "run_id": run.stem,
                "row_index": row_index,
                "query_type": run.query_type,
                "generator": run.generator,
                "condition": run.condition,
                "question": baseline_row.get("question"),
                "source_idx": baseline_row.get("source_idx"),
                "started_at": utc_now(),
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
            f"row={row_index} status={row_payload['status']}",
            flush=True,
        )
    return _materialize_generation(run, progress)


def _run_beide(run: Iter5Run) -> dict[str, Any]:
    if run.output_json.is_file():
        existing = json.loads(run.output_json.read_text(encoding="utf-8"))
        if len(existing.get("rows", [])) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Bestaande output is onvolledig: {run.output_json}"
            )
        return dict(existing["summary"])

    progress = load_progress_by_index(run.generation_progress)
    for baseline_row in _load_iter4_one_shot_rows(run.query_type):
        row_index = int(baseline_row["row_index"])
        if row_index in progress:
            continue
        extra = {
            "full_prompt": baseline_row.get("full_prompt"),
            "generator_latency_ms": baseline_row.get("generator_latency_ms"),
            "input_tokens": baseline_row.get("input_tokens"),
            "output_tokens": baseline_row.get("output_tokens"),
            "model_reported": baseline_row.get("model_reported"),
            "system_fingerprint": baseline_row.get("system_fingerprint"),
        }
        row_payload = _apply_leesplank_or_error(
            run=run,
            baseline_row=baseline_row,
            source_answer=str(baseline_row["generated_answer"]),
            extra=extra,
        )
        append_jsonl_durable(run.generation_progress, row_payload)
        progress[row_index] = row_payload
        print(
            f"[{run.stem}] {len(progress)}/{EXPECTED_ROWS} "
            f"row={row_index} status={row_payload['status']}",
            flush=True,
        )
    return _materialize_generation(run, progress)


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _code_paths() -> list[Path]:
    return [
        path
        for path in (
            Path(__file__),
            ROOT / "rag" / "iter5" / "official_leesplank.py",
            ROOT / "rag" / "iter5" / "run_simplification_wilcoxon.py",
            ROOT / "rag" / "iter4" / "b1_gold_examples.py",
            ROOT / "rag" / "iter3" / "run_generation.py",
            ROOT / "rag" / "iter3" / "run_metrics.py",
            ROOT / "rag" / "metrics" / "metrics_judge.py",
            ROOT / "rag" / "core" / "answer.py",
            ROOT / "rag" / "config.py",
        )
        if path.is_file()
    ]


def _write_examples() -> None:
    path = EXPERIMENT_DIR / "examples" / "five_examples_per_condition.json"
    if path.exists():
        return
    examples: dict[str, list[dict[str, Any]]] = {}
    for condition in CONDITIONS:
        run = Iter5Run(condition=condition, query_type="exact")
        rows = json.loads(run.output_json.read_text(encoding="utf-8"))["rows"]
        chosen: list[dict[str, Any]] = []
        for row in rows:
            if row.get("status") != "ok":
                continue
            chosen.append(
                {
                    "condition": condition,
                    "query_type": "exact",
                    "row_index": row["row_index"],
                    "source_idx": row["source_idx"],
                    "question": row["question"],
                    "answer_before_leesplank": row.get(
                        "answer_before_leesplank"
                    ),
                    "answer_after_leesplank": row.get(
                        "answer_after_leesplank"
                    ),
                    "leesplank_applied": row.get("leesplank_applied"),
                }
            )
            if len(chosen) == EXAMPLE_COUNT:
                break
        examples[condition] = chosen
    _write_exclusive(
        path,
        {
            "created_at": utc_now(),
            "n_examples_per_condition": EXAMPLE_COUNT,
            "query_type": "exact",
            "examples": examples,
        },
    )


def _write_summaries(
    generation_summaries: list[dict[str, Any]],
    metric_summaries: list[dict[str, Any]],
) -> None:
    outputs = (
        (
            RUN_DIR / "generation_summary.json",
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
    )
    for path, payload in outputs:
        if not path.exists():
            _write_exclusive(path, payload)


def _write_experiment_config(generator: GPT4oGenerator) -> None:
    path = RUN_DIR / "experiment_config.json"
    if path.exists():
        return
    one_shot_prefix = format_b1_gold_one_shot_prefix()
    post_hoc_prefix = _format_post_hoc_one_shot_prefix()
    prompt_texts = {
        "in_prompt": {
            "system": SYSTEM_PROMPT,
            "one_shot_prefix": one_shot_prefix,
            "user_template": _USER_TEMPLATE,
            "simplification_instructions": True,
            "leesplank": False,
        },
        "post_hoc": {
            "system": SYSTEM_PROMPT_NEUTRAL,
            "one_shot_prefix": post_hoc_prefix,
            "user_template": _USER_TEMPLATE_NEUTRAL,
            "simplification_instructions": False,
            "leesplank": True,
        },
        "beide": {
            "system": SYSTEM_PROMPT,
            "one_shot_prefix": one_shot_prefix,
            "user_template": _USER_TEMPLATE,
            "simplification_instructions": True,
            "leesplank": True,
        },
    }
    _write_exclusive(
        path,
        {
            "experiment": "iter5_simplification",
            "created_at": utc_now(),
            "output_dir": str(EXPERIMENT_DIR),
            "validation_n": EXPECTED_ROWS,
            "validation_seed": SEED,
            "retrieval": {
                "platform": "azure_ai_search",
                "index_name": "windenergie-qa-index-question-only-v1",
                "vector_field": "question_vector",
                "strategy": "dense_only",
                "top_k": TOP_K,
                "query_rewriting": False,
                "frozen_from_iter4_one_shot": True,
            },
            "generation": {
                "model": generator.metadata(),
                "temperature": TEMPERATURE,
                "seed": SEED,
                "prompt_variant": "one_shot",
                "example_source_idxs": [B1_GOLD_ONE_SHOT_SOURCE_IDX],
                "conditions": list(CONDITIONS),
            },
            "leesplank": {
                "model": leesplank_model(),
                "instruction": "Vereenvoudig: {text}",
                "system_prompt": None,
                "do_sample": False,
                "max_new_tokens": 256,
                "source": (
                    "https://huggingface.co/UWV/leesplank-noot-eurollm-1.7b"
                ),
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
                "temperature": 0.0,
                "seed": 0,
                "in_prompt_metrics_reused_from_iter4": True,
            },
            "prompt_texts": prompt_texts,
            "prompt_sha256": {
                condition: sha256_text(
                    json.dumps(
                        text,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
                for condition, text in prompt_texts.items()
            },
            "iter4_one_shot_sha256": {
                query_type: sha256_file(
                    ITER4_PROMPTING_DIR / "one_shot" / query_type / "answers.json"
                )
                for query_type in QUERY_TYPES
            },
            "code_sha256": hash_files(_code_paths()),
            "durability": {
                "checkpoint_after_every_question": True,
                "resume_by_row_index": True,
                "question_errors_do_not_abort_run": True,
            },
        },
    )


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
        description="iter5 text simplification pipeline"
    )
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    if args.manifest_only:
        _write_manifest()
        print(LOGS_DIR / "manifest.json", flush=True)
        return

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    generator = GPT4oGenerator()
    print("[1/4] Conditie 1: bestaande iter4 one-shot, ongewijzigd", flush=True)
    generation_summaries = [
        _run_in_prompt(Iter5Run("in_prompt", query_type))
        for query_type in QUERY_TYPES
    ]

    print("[2/4] Conditie 2: opnieuw genereren zonder B1, daarna Leesplank", flush=True)
    load_leesplank()
    generation_summaries.extend(
        [
            _run_post_hoc(Iter5Run("post_hoc", query_type), generator)
            for query_type in QUERY_TYPES
        ]
    )

    print("[3/4] Conditie 3: Leesplank op bestaande one-shotantwoorden", flush=True)
    generation_summaries.extend(
        [
            _run_beide(Iter5Run("beide", query_type))
            for query_type in QUERY_TYPES
        ]
    )
    if any(summary["n_errors"] for summary in generation_summaries):
        raise RuntimeError(
            "Generatie/Leesplank bevat fouten; metrics niet gestart"
        )

    print("[4/4] Metrics over de uiteindelijke antwoorden", flush=True)
    metric_summaries = [run_metrics(run) for run in RUNS]
    _write_examples()
    _write_summaries(generation_summaries, metric_summaries)
    _write_experiment_config(generator)
    print(
        json.dumps(
            {
                "status": "generation_and_metrics_complete",
                "output_dir": str(EXPERIMENT_DIR),
                "runs": [run.stem for run in RUNS],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
