"""Iteratie 4: one-shot en few-shot genereren en scoren."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.config import ITER3_GENERATOR_DIR, ITER4_PROMPTING_DIR, ROOT
from rag.core.answer import (
    SYSTEM_PROMPT,
    _USER_TEMPLATE,
    build_question_for_prompt,
    hits_to_context,
    is_unknown_answer,
)
from rag.iter3.common import (
    EXPECTED_ROWS,
    SEED,
    TEMPERATURE,
    append_jsonl_durable,
    atomic_write_json,
    base_input_paths,
    hash_files,
    load_jsonl,
    load_progress_by_index,
    sha256_file,
    sha256_text,
    utc_now,
)
from rag.iter3.run_generation import (
    DenseRetriever,
    GPT4oGenerator,
    _load_validation,
    _load_vectors,
    _query_text,
    _render_generic_prompt,
)
from rag.iter3.run_metrics import (
    METRIC_NAMES,
    _embedding_metadata,
    _ollama_metadata,
    _run_one as run_metrics,
)
from rag.iter4.b1_gold_examples import (
    B1_GOLD_FEW_SHOT_SOURCE_IDXS,
    B1_GOLD_ONE_SHOT_SOURCE_IDX,
    format_b1_gold_few_shot_prefix,
    format_b1_gold_one_shot_prefix,
)


EXPERIMENT_DIR = ITER4_PROMPTING_DIR
RUN_DIR = EXPERIMENT_DIR / "run"
METRICS_DIR = RUN_DIR
LOGS_DIR = RUN_DIR / "logs"
PROGRESS_DIR = EXPERIMENT_DIR
ZERO_SHOT_BASELINE_DIR = ITER3_GENERATOR_DIR
TOP_K = 3

PROMPT_PREFIXES = {
    "one_shot": format_b1_gold_one_shot_prefix,
    "few_shot": format_b1_gold_few_shot_prefix,
}


@dataclass(frozen=True)
class PromptRun:
    prompt_variant: str
    query_type: str
    generator: str = "gpt4o"

    @property
    def stem(self) -> str:
        return (
            f"eval_{self.generator}_{self.prompt_variant}_{self.query_type}"
        )

    @property
    def condition_dir(self) -> Path:
        return EXPERIMENT_DIR / self.prompt_variant / self.query_type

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


RUNS = tuple(
    PromptRun(prompt_variant=variant, query_type=query_type)
    for variant in ("one_shot", "few_shot")
    for query_type in ("exact", "paraphrase")
)


def _prompt_payload(
    *,
    question: str,
    hits: list[Any],
    prompt_variant: str,
) -> tuple[list[dict[str, str]], dict[str, Any], list[str]]:
    context = hits_to_context(hits, question=question)
    prompt_question = build_question_for_prompt(question, hits)
    prefix = PROMPT_PREFIXES[prompt_variant]()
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
        "prompt_variant": prompt_variant,
        "example_source_idxs": (
            [B1_GOLD_ONE_SHOT_SOURCE_IDX]
            if prompt_variant == "one_shot"
            else list(B1_GOLD_FEW_SHOT_SOURCE_IDXS)
        ),
    }
    return messages, full_prompt, contexts


def _materialize_generation(
    run: PromptRun,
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
        "prompt_variant": run.prompt_variant,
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
        },
        "temperature": TEMPERATURE,
        "seed": SEED,
        "hit_rate_at_1": (
            sum(int(row["hit_at_1"]) for row in successful)
            / len(successful)
            if successful
            else None
        ),
        "hit_rate_at_3": (
            sum(int(row["hit_at_3"]) for row in successful)
            / len(successful)
            if successful
            else None
        ),
        "fallback_rate": (
            sum(int(row["fallback"]) for row in successful)
            / len(successful)
            if successful
            else None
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
    run: PromptRun,
    validation: list[dict[str, Any]],
    vectors: list[dict[str, Any]],
    retriever: DenseRetriever,
    generator: GPT4oGenerator,
) -> dict[str, Any]:
    if run.output_json.is_file():
        existing = json.loads(run.output_json.read_text(encoding="utf-8"))
        if len(existing.get("rows", [])) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Existing final output is incomplete: {run.output_json}"
            )
        return dict(existing["summary"])

    progress = load_progress_by_index(run.generation_progress)
    for row_index, (validation_row, vector_row) in enumerate(
        zip(validation, vectors, strict=True)
    ):
        if row_index in progress:
            continue
        started_at = utc_now()
        question = ""
        try:
            question = _query_text(validation_row, run.query_type)
            source_idx = int(validation_row["source_idx"])
            if int(vector_row["row_index"]) != row_index:
                raise ValueError("Vector row_index mismatch")
            if int(vector_row["source_idx"]) != source_idx:
                raise ValueError("Vector source_idx mismatch")
            if vector_row["original_text"].strip() != question:
                raise ValueError("Vector text does not match query")

            hits, retrieved = retriever.retrieve(
                vector_row["original_vector"]
            )
            if len(hits) != TOP_K:
                raise ValueError(
                    f"Retrieval returned {len(hits)} hits; expected {TOP_K}"
                )
            messages, full_prompt, contexts = _prompt_payload(
                question=question,
                hits=hits,
                prompt_variant=run.prompt_variant,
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
                "reference_answer": (
                    validation_row.get("Antwoord") or ""
                ).strip(),
                "source_idx": source_idx,
                "retrieved_records": retrieved,
                "retrieved_ids": [
                    record["id"] for record in retrieved
                ],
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
                "source_idx": (
                    int(validation_row["source_idx"])
                    if validation_row.get("source_idx")
                    else None
                ),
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
            f"row={row_index} status={row_payload['status']}",
            flush=True,
        )
    return _materialize_generation(run, progress)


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


def _code_paths() -> list[Path]:
    return [
        path
        for path in (
            Path(__file__),
            ROOT / "rag" / "iter4" / "b1_gold_examples.py",
            ROOT / "rag" / "iter4" / "run_prompt_strategy_wilcoxon.py",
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
                for run, summary in zip(
                    RUNS,
                    metric_summaries,
                    strict=True,
                )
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
    prompt_components = {
        "system": SYSTEM_PROMPT,
        "zero_shot_user_template": _USER_TEMPLATE,
        "one_shot_prefix": format_b1_gold_one_shot_prefix(),
        "few_shot_prefix": format_b1_gold_few_shot_prefix(),
    }
    input_paths = base_input_paths()
    zero_shot_paths = {
        query_type: (
            ZERO_SHOT_BASELINE_DIR
            / "gpt4o"
            / query_type
            / "answers.json"
        )
        for query_type in ("exact", "paraphrase")
    }
    _write_exclusive(
        path,
        {
            "experiment": "iter4_prompting",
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
                "query_vectors_reused_from_iter2": True,
            },
            "generation": {
                "model": generator.metadata(),
                "temperature": TEMPERATURE,
                "seed": SEED,
                "new_prompt_variants": ["one_shot", "few_shot"],
                "zero_shot_baseline": {
                    "directory": str(ZERO_SHOT_BASELINE_DIR),
                    "sha256": {
                        query_type: sha256_file(baseline_path)
                        for query_type, baseline_path in (
                            zero_shot_paths.items()
                        )
                    },
                },
                "one_shot_example_source_idxs": [
                    B1_GOLD_ONE_SHOT_SOURCE_IDX
                ],
                "few_shot_example_source_idxs": list(
                    B1_GOLD_FEW_SHOT_SOURCE_IDXS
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
            },
            "input_sha256": {
                name: sha256_file(input_path)
                for name, input_path in input_paths.items()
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
                    "path": str(
                        file_path.relative_to(EXPERIMENT_DIR)
                    ),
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
        description="iter4 prompt strategy generation and metrics"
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

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    validation = _load_validation()
    retriever = DenseRetriever()
    generator = GPT4oGenerator()

    print("[1/3] Generatie: one-shot en few-shot", flush=True)
    generation_summaries = [
        _run_generation(
            run=run,
            validation=validation,
            vectors=_load_vectors(run.query_type),
            retriever=retriever,
            generator=generator,
        )
        for run in RUNS
    ]
    if any(summary["n_errors"] for summary in generation_summaries):
        raise RuntimeError(
            "Generation contains errors; metrics were not started"
        )

    print("[2/3] Metrics met Qwen 2.5 32B", flush=True)
    metric_summaries = [run_metrics(run) for run in RUNS]
    _write_summaries(generation_summaries, metric_summaries)
    _write_experiment_config(generator)

    print("[3/3] Generatie en metrics gereed", flush=True)
    print(
        json.dumps(
            {
                "status": "complete",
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
