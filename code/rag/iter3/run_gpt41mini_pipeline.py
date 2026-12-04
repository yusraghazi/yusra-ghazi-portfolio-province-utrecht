"""Iteratie 3: GPT-4.1-mini genereren en scoren (exact + parafrase), niks overschrijven."""

from __future__ import annotations

import importlib.metadata
import json
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from rag.core.answer import SYSTEM_PROMPT, _USER_TEMPLATE
from rag.iter3.common import (
    EXPECTED_ROWS,
    LOGS_DIR,
    OUTPUT_DIR,
    RUN_DIR,
    ROOT,
    SEED,
    TEMPERATURE,
    Iter3Run,
    hash_files,
    sha256_file,
    sha256_text,
    utc_now,
)
from rag.iter3.run_generation import (
    DenseRetriever,
    GPT4oGenerator,
    _load_validation,
    _load_vectors,
    _run_one as run_generation,
)
from rag.iter3.run_metrics import (
    METRIC_NAMES,
    _embedding_metadata,
    _ollama_metadata,
    _run_one as run_metrics,
)


GENERATOR_NAME = "gpt41mini"
RUNS = tuple(
    Iter3Run(generator=GENERATOR_NAME, query_type=query_type)
    for query_type in ("exact", "paraphrase")
)
GENERATION_SUMMARY_PATH = RUN_DIR / "generation_summary_gpt41mini.json"
NUMERIC_SUMMARY_PATH = RUN_DIR / "numeric_summary_gpt41mini.json"
RUN_SUMMARY_PATH = RUN_DIR / "run_summary_gpt41mini.json"
CONFIG_PATH = RUN_DIR / "experiment_config_gpt41mini.json"
MANIFEST_PATH = LOGS_DIR / "manifest_gpt41mini.json"


def _required_env(name: str) -> str:
    value = (os.environ.get(name) or "").strip().strip("'\"")
    if not value:
        raise RuntimeError(f"Ontbrekende .env-variabele: {name}")
    return value


class GPT41MiniGenerator(GPT4oGenerator):
    """The GPT-4o Azure generation path with only deployment settings changed."""

    generator_name = GENERATOR_NAME

    def __init__(self) -> None:
        endpoint = _required_env("AZURE_OPENAI_GPT41_MINI_ENDPOINT").rstrip("/")
        if not endpoint.endswith("/openai/v1"):
            raise RuntimeError(
                "AZURE_OPENAI_GPT41_MINI_ENDPOINT moet eindigen op /openai/v1"
            )
        self.deployment = _required_env(
            "AZURE_OPENAI_GPT41_MINI_DEPLOYMENT"
        )
        self.settings = {
            "endpoint": endpoint,
            "api_version": "v1",
        }
        self.client = OpenAI(
            base_url=endpoint + "/",
            api_key=_required_env("AZURE_OPENAI_GPT41_MINI_API_KEY"),
        )
        self.observed_models: set[str] = set()
        self.system_fingerprints: set[str] = set()

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,  # type: ignore[arg-type]
            temperature=TEMPERATURE,
            seed=SEED,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise ValueError("GPT-4.1 mini returned an empty answer")
        usage = response.usage
        if usage is None:
            raise ValueError(
                "GPT-4.1 mini response has no token usage metadata"
            )
        if usage.prompt_tokens is None or usage.completion_tokens is None:
            raise ValueError("GPT-4.1 mini token usage is incomplete")
        if response.model:
            self.observed_models.add(response.model)
        if response.system_fingerprint:
            self.system_fingerprints.add(response.system_fingerprint)
        return {
            "answer": answer,
            "generator_latency_ms": latency_ms,
            "input_tokens": int(usage.prompt_tokens),
            "output_tokens": int(usage.completion_tokens),
            "model_reported": response.model,
            "system_fingerprint": response.system_fingerprint,
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": "azure_ai_foundry_openai_v1",
            "deployment": self.deployment,
            "endpoint": self.settings["endpoint"],
            "api_version": "v1",
            "observed_models": sorted(self.observed_models),
            "system_fingerprints": sorted(self.system_fingerprints),
            "runs_at": "Azure AI Foundry remote API",
        }


def _write_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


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
            ROOT / "rag" / "iter3" / "common.py",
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


def _row_count(path: Path) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows")
    return len(rows) if isinstance(rows, list) else 0


def _failure_counts(run: Iter3Run) -> dict[str, Any]:
    payload = json.loads(run.metrics_output_json.read_text(encoding="utf-8"))
    return {
        metric: {
            "n_failed": summary["n_failed"],
            "failure_reasons": summary["failure_reasons"],
        }
        for metric, summary in payload["summary"]["metrics"].items()
    }


def _write_final_metadata(
    *,
    generator: GPT41MiniGenerator,
    generation_summaries: list[dict[str, Any]],
    metric_summaries: list[dict[str, Any]],
) -> None:
    if not GENERATION_SUMMARY_PATH.exists():
        _write_exclusive(
            GENERATION_SUMMARY_PATH,
            {
                "completed_at": utc_now(),
                "runs": generation_summaries,
                "n_runs": len(generation_summaries),
                "n_questions_with_errors": sum(
                    int(summary["n_errors"])
                    for summary in generation_summaries
                ),
            },
        )

    if not NUMERIC_SUMMARY_PATH.exists():
        _write_exclusive(
            NUMERIC_SUMMARY_PATH,
            {
                run.stem: summary
                for run, summary in zip(
                    RUNS,
                    metric_summaries,
                    strict=True,
                )
            },
        )

    if not RUN_SUMMARY_PATH.exists():
        _write_exclusive(
            RUN_SUMMARY_PATH,
            {
                "completed_at": utc_now(),
                "n_runs": len(metric_summaries),
                "n_questions_with_metric_errors": sum(
                    int(summary["n_questions_with_metric_errors"])
                    for summary in metric_summaries
                ),
                "runs": metric_summaries,
            },
        )

    if not CONFIG_PATH.exists():
        prompt_templates = {
            "system": SYSTEM_PROMPT,
            "user_template": _USER_TEMPLATE,
        }
        _write_exclusive(
            CONFIG_PATH,
            {
                "experiment": "iter3_generator",
                "created_at": utc_now(),
                "generator": generator.metadata(),
                "generation": {
                    "prompt_variant": "zero_shot",
                    "temperature": TEMPERATURE,
                    "seed": SEED,
                    "query_types": ["exact", "paraphrase"],
                    "checkpoint_after_every_question": True,
                    "resume_by_row_index": True,
                },
                "retrieval": {
                    "platform": "azure_ai_search",
                    "index_name": "windenergie-qa-index-question-only-v1",
                    "vector_field": "question_vector",
                    "strategy": "dense_only",
                    "top_k": 3,
                    "query_rewriting": False,
                    "query_vectors_reused_from_iter2": True,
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
                "prompt": {
                    "sha256": sha256_text(
                        json.dumps(
                            prompt_templates,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    ),
                    "templates": prompt_templates,
                },
                "code_sha256": hash_files(_code_paths()),
            },
        )

    if MANIFEST_PATH.exists():
        return
    checks: dict[str, Any] = {}
    failures: list[str] = []
    for run in RUNS:
        generation_rows = _row_count(run.output_json)
        metric_rows = _row_count(run.metrics_output_json)
        checks[run.stem] = {
            "generation_questions": generation_rows,
            "metrics_questions": metric_rows,
            "metric_failures": _failure_counts(run),
        }
        if generation_rows != EXPECTED_ROWS:
            failures.append(
                f"{run.stem}: generation={generation_rows}, "
                f"expected={EXPECTED_ROWS}"
            )
        if metric_rows != EXPECTED_ROWS:
            failures.append(
                f"{run.stem}: metrics={metric_rows}, expected={EXPECTED_ROWS}"
            )
    _write_exclusive(
        MANIFEST_PATH,
        {
            "created_at": utc_now(),
            "status": "complete" if not failures else "incomplete",
            "expected_questions_per_run": EXPECTED_ROWS,
            "validation_failures": failures,
            "run_checks": checks,
            "files": {
                str(path.relative_to(OUTPUT_DIR)): sha256_file(path)
                for path in (
                    *(run.output_json for run in RUNS),
                    *(run.metrics_output_json for run in RUNS),
                    GENERATION_SUMMARY_PATH,
                    NUMERIC_SUMMARY_PATH,
                    RUN_SUMMARY_PATH,
                    CONFIG_PATH,
                )
            },
        },
    )
    if failures:
        raise RuntimeError("\n".join(failures))


def main() -> None:
    validation = _load_validation()
    retriever = DenseRetriever()
    generator = GPT41MiniGenerator()

    print("[1/2] GPT-4.1 mini generatie: exact en paraphrase", flush=True)
    generation_summaries = [
        run_generation(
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
            "GPT-4.1-mini-generatie bevat fouten; metrics niet gestart"
        )

    print("[2/2] Metrics met Qwen 2.5 32B", flush=True)
    metric_summaries = [run_metrics(run) for run in RUNS]
    _write_final_metadata(
        generator=generator,
        generation_summaries=generation_summaries,
        metric_summaries=metric_summaries,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "runs": [run.stem for run in RUNS],
                "manifest": str(MANIFEST_PATH),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
