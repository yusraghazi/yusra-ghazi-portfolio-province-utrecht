"""Directe GPT-4o-baseline op de holdout, zonder retrieval.

Schrijft alleen naar direct_gpt4o/ en wilcoxon/.
Laat de RAG-holdout en overige holdout-bestanden ongemoeid.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import statistics
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.stats import wilcoxon
from openai import AzureOpenAI, OpenAI

import rag.config  

from rag.config import (
    HELDOUT_DIR,
    azure_chat_settings,
    azure_openai_classic_resource_url,
    azure_openai_force_v1_inference,
    azure_openai_inference_v1_base_url,
    azure_openai_uses_inference_v1_url,
)
from rag.iter4.b1_gold_examples import (
    B1_GOLD_ONE_SHOT_SOURCE_IDX,
    format_b1_gold_one_shot_prefix,
)
from rag.heldout.common import (
    EXPECTED_ROWS,
    EXPERIMENT_DIR,
    QUERY_TYPES,
    SEED,
    TEMPERATURE,
    utc_now,
)
from rag.iter3.common import append_jsonl_durable, atomic_write_json, load_progress_by_index
from rag.heldout.load_holdout import load_holdout_eval, query_text
from rag.metrics.lint_ii_score import LINT_II_WRITING_INSTRUCTIONS

BASELINE_DIR = HELDOUT_DIR / "direct_gpt4o"
METRICS_DIR = BASELINE_DIR
PROGRESS_DIR = BASELINE_DIR
LOGS_DIR = BASELINE_DIR / "logs"
WILCOXON_DIR = HELDOUT_DIR / "wilcoxon"
WILCOXON_PATH = WILCOXON_DIR / "results.json"
ALPHA = 0.05
DIFFERENCE_DECIMALS = 12
METRIC_NAMES = (
    "ragas_answer_relevancy",
    "bertscore_f1_labse",
    "lint_ii",
)
WILCOXON_METRICS = ("bertscore_f1_labse", "lint_ii")

# Frozen SYSTEM_PROMPT minus fragment-grounding en fallback.
DIRECT_SYSTEM_PROMPT = (
    "Je bent een assistent voor vragen over windenergie en beleid in de "
    "provincie Utrecht.\n\n"
    "Gebiedsniveau: antwoorden gelden voor de hele provincie Utrecht of voor "
    "een windprojectgebied (Stichtse Vecht, Montfoort-Oudewater, Wijk bij "
    "Duurstede, Lopik). Bij een gekozen projectgebied: geef altijd eerst het "
    "volledige algemene antwoord uit provinciale fragmenten, en voeg daarna "
    "gebiedsspecifieke details toe. Vermeld duidelijk voor welk gebied het "
    f"geldt.\n\n{LINT_II_WRITING_INSTRUCTIONS}"
)

DIRECT_USER_TEMPLATE = (
    "Vraag: {question}\n\n"
    "Geef het volledige antwoord. "
    "Schrijf op LiNT-II niveau 2 (B1), scoreband [34, 46): korte zinnen, "
    "gewone woorden. Splits alleen op, gooi niets weg. "
    "Verwijs NOOIT naar 'bron [1]', 'fragment [2]' of soortgelijke "
    "referenties in je antwoord. Geef gewoon de inhoud."
)


@dataclass(frozen=True)
class DirectRun:
    query_type: str

    @property
    def stem(self) -> str:
        return f"eval_gpt4o_direct_{self.query_type}"

    @property
    def condition_dir(self) -> Path:
        return BASELINE_DIR / self.query_type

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


RUNS = tuple(DirectRun(query_type=query_type) for query_type in QUERY_TYPES)


def _render_generic_prompt(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f"### {message['role'].upper()}\n{message['content']}"
        for message in messages
    )


class GPT4oGenerator:
    def __init__(self) -> None:
        settings = azure_chat_settings()
        self.settings = settings
        self.deployment = settings["chat_deployment"]
        uses_v1 = (
            azure_openai_uses_inference_v1_url(settings["endpoint"])
            or azure_openai_force_v1_inference()
        )
        if uses_v1:
            host = azure_openai_classic_resource_url(settings["endpoint"])
            self.client: AzureOpenAI | OpenAI = OpenAI(
                api_key=settings["api_key"],
                base_url=azure_openai_inference_v1_base_url(host),
            )
        else:
            self.client = AzureOpenAI(
                azure_endpoint=azure_openai_classic_resource_url(
                    settings["endpoint"]
                ),
                api_key=settings["api_key"],
                api_version=settings["api_version"],
            )
        self.observed_models: set[str] = set()
        self.system_fingerprints: set[str] = set()

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,  
            temperature=TEMPERATURE,
            seed=SEED,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise ValueError("GPT-4o returned an empty answer")
        usage = response.usage
        if usage is None:
            raise ValueError("GPT-4o response has no token usage metadata")
        if usage.prompt_tokens is None or usage.completion_tokens is None:
            raise ValueError("GPT-4o token usage is incomplete")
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


def _refuse_existing(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Weigert te overschrijven: {path}")


def _mean(values: list[Any]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.mean(clean) if clean else None


def _error(exc: Exception) -> dict[str, Any]:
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


def _run_local_metric(function: Any) -> dict[str, Any]:
    try:
        return function()
    except Exception as exc:
        return _error(exc)


def _failure_summary(rows: list[dict[str, Any]], metric_name: str) -> dict[str, Any]:
    from collections import Counter

    outcomes = [row["metrics"][metric_name] for row in rows]
    failed = [outcome for outcome in outcomes if outcome["status"] == "error"]
    reasons = Counter(
        f"{outcome['error']['type']}: {outcome['error']['message']}"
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


def _answer_relevancy_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
            statistics.mean(remaining_scores) if remaining_scores else None
        ),
    }


def _prompt_messages(question: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    prefix = format_b1_gold_one_shot_prefix()
    user_prompt = prefix + DIRECT_USER_TEMPLATE.format(question=question)
    messages = [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    full_prompt = {
        "messages": messages,
        "rendered_text": _render_generic_prompt(messages),
        "prompt_question": question,
        "prompt_variant": "one_shot_direct",
        "example_source_idxs": [B1_GOLD_ONE_SHOT_SOURCE_IDX],
        "retrieval": False,
        "fallback_instruction": False,
    }
    return messages, full_prompt


def _answer_relevancy_outcome(question: str, answer: str) -> dict[str, Any]:
    from rag.metrics.metrics_judge import (
        _answer_relevancy_detailed,
        get_judge_embeddings,
        get_judge_llm,
    )

    async def _run() -> dict[str, Any]:
        return await _answer_relevancy_detailed(
            question=question,
            answer=answer,
            llm=get_judge_llm(),
            embeddings=get_judge_embeddings(),
        )

    return asyncio.run(_run())


def _metric_outcomes(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    from rag.iter3.run_metrics import _bertscore_outcome, _lint_outcome

    if row.get("status") != "ok":
        message = json.dumps(row.get("error"), ensure_ascii=False)
        outcomes: dict[str, dict[str, Any]] = {}
        for metric in METRIC_NAMES:
            try:
                raise RuntimeError(f"Generatie mislukte: {message}")
            except RuntimeError as exc:
                outcomes[metric] = _error(exc)
        return outcomes
    question = str(row["question"])
    answer = str(row["generated_answer"])
    reference = str(row["reference_answer"])
    outcomes = {
        "bertscore_f1_labse": _run_local_metric(
            lambda: _bertscore_outcome(answer, reference)
        ),
        "lint_ii": _run_local_metric(lambda: _lint_outcome(answer)),
    }
    try:
        outcomes["ragas_answer_relevancy"] = _answer_relevancy_outcome(
            question, answer
        )
    except Exception as exc:
        outcomes["ragas_answer_relevancy"] = _error(exc)
    missing = set(METRIC_NAMES) - set(outcomes)
    if missing:
        raise RuntimeError(f"Ontbrekende metrics: {sorted(missing)}")
    return outcomes


def _materialize_generation(
    run: DirectRun,
    progress: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if len(progress) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.stem}: {len(progress)}/{EXPECTED_ROWS} generation rows"
        )
    rows = [progress[index] for index in range(EXPECTED_ROWS)]
    successful = [row for row in rows if row.get("status") == "ok"]
    summary = {
        "run_id": run.stem,
        "generator": "gpt4o",
        "prompt_variant": "one_shot_direct",
        "query_type": run.query_type,
        "n_questions": len(rows),
        "n_success": len(successful),
        "n_errors": len(rows) - len(successful),
        "n_paired": len(rows),
        "paired_on": "source_idx",
        "retrieval": False,
        "temperature": TEMPERATURE,
        "seed": SEED,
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
    _refuse_existing(run.output_json)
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
    run: DirectRun,
    holdout_rows: list[dict[str, Any]],
    generator: GPT4oGenerator,
) -> dict[str, Any]:
    if run.output_json.is_file():
        existing = json.loads(run.output_json.read_text(encoding="utf-8"))
        rows = existing.get("rows", [])
        if len(rows) != EXPECTED_ROWS:
            raise RuntimeError(f"Incomplete direct output: {run.output_json}")
        return dict(existing["summary"])
    progress = load_progress_by_index(run.generation_progress)
    for row in holdout_rows:
        row_index = int(row["row_index"])
        if row_index in progress:
            continue
        started_at = utc_now()
        source_idx = int(row["source_idx"])
        question = ""
        try:
            question = query_text(row, run.query_type)
            messages, full_prompt = _prompt_messages(question)
            generated = generator.generate(messages)
            answer = generated.pop("answer")
            row_payload = {
                "status": "ok",
                "run_id": run.stem,
                "row_index": row_index,
                "query_type": run.query_type,
                "generator": "gpt4o",
                "prompt_variant": "one_shot_direct",
                "question": question,
                "reference_answer": row["reference_answer"],
                "source_idx": source_idx,
                "retrieved_records": [],
                "retrieved_ids": [],
                "retrieved_source_idxs": [],
                "contexts": [],
                "full_prompt": full_prompt,
                "generated_answer": answer,
                **generated,
                "temperature": TEMPERATURE,
                "seed": SEED,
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
                "generator": "gpt4o",
                "prompt_variant": "one_shot_direct",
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
    run: DirectRun,
    progress: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    if len(progress) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.stem}: {len(progress)}/{EXPECTED_ROWS} metricsrijen"
        )
    rows = [progress[index] for index in range(EXPECTED_ROWS)]
    ok_rows = [
        row for row in rows if row.get("generation", {}).get("status") == "ok"
    ]
    summary = {
        "run_id": run.stem,
        "generator": "gpt4o",
        "prompt_variant": "one_shot_direct",
        "query_type": run.query_type,
        "n_questions": len(rows),
        "n_questions_with_metric_errors": sum(
            any(
                outcome["status"] == "error"
                for outcome in row["metrics"].values()
            )
            for row in rows
        ),
        "metrics": {
            name: _failure_summary(rows, name) for name in METRIC_NAMES
        },
        "answer_relevancy_details": _answer_relevancy_summary(rows),
        "generator_latency_ms_mean": _mean(
            [row.get("generator_latency_ms") for row in ok_rows]
        ),
        "output_tokens_mean": _mean(
            [row.get("output_tokens") for row in ok_rows]
        ),
        "judge_model": __import__(
            "rag.metrics.metrics_judge", fromlist=["judge_model_name"]
        ).judge_model_name(),
        "metrics_version": "v3",
        "omitted_metrics": [
            "hit_at_1",
            "hit_at_3",
            "ragas_faithfulness",
            "ragas_context_relevance",
            "ragas_noise_sensitivity_relevant",
        ],
    }
    _refuse_existing(run.metrics_output_json)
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


def _run_metrics(run: DirectRun) -> dict[str, Any]:
    if not run.output_json.is_file():
        raise FileNotFoundError(f"Generatie ontbreekt: {run.output_json}")
    if run.metrics_output_json.is_file():
        existing = json.loads(run.metrics_output_json.read_text(encoding="utf-8"))
        if len(existing.get("rows", [])) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Incomplete metrics: {run.metrics_output_json}"
            )
        return dict(existing["summary"])
    generation = json.loads(run.output_json.read_text(encoding="utf-8"))
    generation_rows = generation.get("rows", [])
    if len(generation_rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.output_json}: {len(generation_rows)} rijen; "
            f"verwacht {EXPECTED_ROWS}"
        )
    progress = load_progress_by_index(run.metrics_progress)
    for row_index, generation_row in enumerate(generation_rows):
        if row_index in progress:
            continue
        if int(generation_row.get("row_index", row_index)) != row_index:
            raise RuntimeError(f"{run.stem}: row_index mismatch at {row_index}")
        try:
            outcomes = _metric_outcomes(generation_row)
        except Exception as exc:
            outcomes = {name: _error(exc) for name in METRIC_NAMES}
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
                    **(outcome.get("error") or {}),
                },
            )
        row_payload = {
            "run_id": run.stem,
            "row_index": row_index,
            "generator": "gpt4o",
            "prompt_variant": "one_shot_direct",
            "query_type": run.query_type,
            "question": generation_row.get("question"),
            "source_idx": generation_row.get("source_idx"),
            "full_prompt": generation_row.get("full_prompt"),
            "generated_answer": generation_row.get("generated_answer"),
            "generator_latency_ms": generation_row.get("generator_latency_ms"),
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


def _rows_by_source_idx(path: Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    indexed: dict[int, dict[str, Any]] = {}
    for row in payload.get("rows", []):
        source_idx = row.get("source_idx")
        if not isinstance(source_idx, int):
            raise RuntimeError(f"{path}: rij zonder geldige source_idx")
        if source_idx in indexed:
            raise RuntimeError(f"{path}: dubbele source_idx={source_idx}")
        indexed[source_idx] = row
    if len(indexed) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{path}: n={len(indexed)}; verwacht {EXPECTED_ROWS}"
        )
    return indexed


def _metric_value(row: dict[str, Any], metric: str) -> float | None:
    outcome = row.get("metrics", {}).get(metric, {})
    value = outcome.get("score")
    if outcome.get("status") != "ok" or not isinstance(value, (int, float)):
        return None
    return float(value)


def _run_wilcoxon(
    query_type: str,
    metric: str,
) -> dict[str, Any]:
    rag_path = EXPERIMENT_DIR / query_type / "scores.json"
    direct_path = BASELINE_DIR / query_type / "scores.json"
    rag_rows = _rows_by_source_idx(rag_path)
    direct_rows = _rows_by_source_idx(direct_path)
    if set(rag_rows) != set(direct_rows):
        raise RuntimeError(
            f"Wilcoxon source_idx mismatch {query_type}: "
            f"ontbreekt in direct {sorted(set(rag_rows) - set(direct_rows))}; "
            f"ontbreekt in RAG {sorted(set(direct_rows) - set(rag_rows))}"
        )
    rag_scores: list[float] = []
    direct_scores: list[float] = []
    excluded: list[dict[str, Any]] = []
    for source_idx in sorted(rag_rows):
        rag_value = _metric_value(rag_rows[source_idx], metric)
        direct_value = _metric_value(direct_rows[source_idx], metric)
        if rag_value is None or direct_value is None:
            excluded.append(
                {
                    "source_idx": source_idx,
                    "rag_score_available": rag_value is not None,
                    "direct_score_available": direct_value is not None,
                }
            )
            continue
        rag_scores.append(rag_value)
        direct_scores.append(direct_value)
    if not rag_scores:
        raise RuntimeError(f"Geen geldige paren voor {query_type}/{metric}")
    rag_array = np.asarray(rag_scores, dtype=float)
    direct_array = np.asarray(direct_scores, dtype=float)
    differences = np.around(
        rag_array - direct_array,
        decimals=DIFFERENCE_DECIMALS,
    )
    zero_differences = int(np.count_nonzero(differences == 0))
    if zero_differences == len(differences):
        statistic = 0.0
        p_value = 1.0
        status = "all_differences_zero"
    else:
        test = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
            method="asymptotic",
            correction=False,
        )
        statistic = float(test.statistic)
        p_value = float(test.pvalue)
        status = "ok"
    return {
        "status": status,
        "paired_on": "source_idx",
        "n_available_rag": len(rag_rows),
        "n_available_direct": len(direct_rows),
        "n_valid_pairs": len(differences),
        "n_excluded_pairs": len(excluded),
        "n_zero_differences_omitted": zero_differences,
        "rag_mean": float(np.mean(rag_array)),
        "rag_median": float(np.median(rag_array)),
        "direct_mean": float(np.mean(direct_array)),
        "direct_median": float(np.median(direct_array)),
        "mean_difference_rag_minus_direct": float(np.mean(differences)),
        "median_difference_rag_minus_direct": float(np.median(differences)),
        "wilcoxon_statistic_w": statistic,
        "p_value_two_sided": p_value,
        "alpha": ALPHA,
        "significant_unadjusted": bool(p_value < ALPHA),
        "excluded_pairs": excluded,
        "rag_path": str(rag_path),
        "direct_path": str(direct_path),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_wilcoxon() -> dict[str, Any]:
    _refuse_existing(WILCOXON_PATH)
    results = {
        query_type: {
            metric: _run_wilcoxon(query_type, metric)
            for metric in WILCOXON_METRICS
        }
        for query_type in QUERY_TYPES
    }
    payload = {
        "created_at": utc_now(),
        "experiment_dir": str(EXPERIMENT_DIR),
        "direct_dir": str(BASELINE_DIR),
        "comparison": "rag_one_shot_vs_direct",
        "difference_definition": "rag_score_minus_direct_score",
        "test": {
            "name": "Wilcoxon signed-rank test",
            "paired_on": "source_idx",
            "alternative": "two-sided",
            "zero_method": "wilcox",
            "method": "asymptotic",
            "continuity_correction": False,
            "tie_handling": (
                "average ranks; asymptotic variance adjusted by SciPy"
            ),
            "difference_rounding_decimals": DIFFERENCE_DECIMALS,
            "alpha": ALPHA,
            "multiplicity_correction": None,
            "sources": [
                (
                    "https://itl.nist.gov/div898/software/dataplot/"
                    "refman1/auxillar/signrank.htm"
                ),
                (
                    "https://docs.scipy.org/doc/scipy/reference/"
                    "generated/scipy.stats.wilcoxon.html"
                ),
            ],
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "script": {
            "path": str(Path(__file__).resolve()),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "results": results,
    }
    WILCOXON_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(WILCOXON_PATH, payload)
    return payload


def _write_headline(
    generation: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
) -> None:
    path = BASELINE_DIR / "headline_metrics.json"
    _refuse_existing(path)
    headline = {}
    for gen, met in zip(generation, metrics, strict=True):
        relevancy = met["answer_relevancy_details"]
        headline[gen["query_type"]] = {
            "answer_relevancy_mean": met["metrics"]["ragas_answer_relevancy"][
                "average"
            ],
            "answer_relevancy_n_noncommittal_zeros": relevancy[
                "n_noncommittal_zeros"
            ],
            "answer_relevancy_mean_excluding_noncommittal_zeros": relevancy[
                "average_excluding_noncommittal_zeros"
            ],
            "bertscore_labse": met["metrics"]["bertscore_f1_labse"]["average"],
            "lint_ii": met["metrics"]["lint_ii"]["average"],
            "generator_latency_ms_mean": gen["generator_latency_ms_mean"],
            "output_tokens_mean": gen["output_tokens_mean"],
        }
    atomic_write_json(
        path,
        {
            "completed_at": utc_now(),
            "n": EXPECTED_ROWS,
            "paired_on": "source_idx",
            "retrieval": False,
            "direct": headline,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Direct GPT-4o baseline without retrieval, n=235"
    )
    parser.add_argument("--generation-only", action="store_true")
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--wilcoxon-only", action="store_true")
    args = parser.parse_args()
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if args.wilcoxon_only:
        payload = run_wilcoxon()
        print(WILCOXON_PATH, flush=True)
        print(json.dumps(payload["results"], ensure_ascii=False, indent=2))
        return

    holdout = load_holdout_eval(write=False)
    holdout_rows = holdout["rows"]
    if len(holdout_rows) != EXPECTED_ROWS:
        raise RuntimeError("Holdout n ≠ 235")

    generation_summaries: list[dict[str, Any]] = []
    if not args.metrics_only:
        generator = GPT4oGenerator()
        print("[1/3] Directe generatie GPT-4o, zonder retrieval", flush=True)
        for run in RUNS:
            generation_summaries.append(
                _run_generation(run, holdout_rows, generator)
            )
        if any(summary["n_errors"] for summary in generation_summaries):
            raise RuntimeError("Generatie bevat errors; metrics niet gestart")
    else:
        for run in RUNS:
            if not run.output_json.is_file():
                raise FileNotFoundError(run.output_json)
            generation_summaries.append(
                json.loads(run.output_json.read_text(encoding="utf-8"))["summary"]
            )

    if args.generation_only:
        print(json.dumps(generation_summaries, ensure_ascii=False, indent=2))
        return

    print("[2/3] Metrics: Answer Relevancy, BERTScore LaBSE, LiNT-II", flush=True)
    metric_summaries = [_run_metrics(run) for run in RUNS]
    if not (BASELINE_DIR / "headline_metrics.json").exists():
        _write_headline(generation_summaries, metric_summaries)

    print("[3/3] Wilcoxon RAG vs direct, BERTScore en LiNT-II", flush=True)
    wilcoxon_payload = run_wilcoxon()
    print(WILCOXON_PATH, flush=True)
    print(
        json.dumps(
            {
                "direct": {
                    summary["query_type"]: {
                        "answer_relevancy": metrics["metrics"][
                            "ragas_answer_relevancy"
                        ]["average"],
                        "bertscore_labse": metrics["metrics"][
                            "bertscore_f1_labse"
                        ]["average"],
                        "lint_ii": metrics["metrics"]["lint_ii"]["average"],
                        "latency_ms": summary["generator_latency_ms_mean"],
                        "output_tokens": summary["output_tokens_mean"],
                    }
                    for summary, metrics in zip(
                        generation_summaries, metric_summaries, strict=True
                    )
                },
                "wilcoxon": str(WILCOXON_PATH),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    del wilcoxon_payload


if __name__ == "__main__":
    main()
