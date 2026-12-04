"""Iteratie 4: Wilcoxon van one-shot en few-shot tegen zero-shot (iteratie 3)."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.stats import wilcoxon

from rag.config import ITER3_GENERATOR_DIR, ITER4_PROMPTING_DIR


EXPERIMENT_DIR = ITER4_PROMPTING_DIR
BASELINE_DIR = ITER3_GENERATOR_DIR
OUTPUT_PATH = EXPERIMENT_DIR / "wilcoxon" / "results.json"

PROMPT_VARIANTS = ("one_shot", "few_shot")
QUERY_TYPES = ("exact", "paraphrase")
METRICS = (
    "ragas_faithfulness",
    "ragas_answer_relevancy",
    "ragas_noise_sensitivity_relevant",
    "bertscore_f1_labse",
    "lint_ii",
    "generator_latency_ms",
    "output_tokens",
)
GENERATION_METRICS = {"generator_latency_ms", "output_tokens"}
ALPHA = 0.05
DIFFERENCE_DECIMALS = 12


def _load_rows(path: Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not contain a rows list")
    indexed: dict[int, dict[str, Any]] = {}
    for row in rows:
        row_index = row.get("row_index")
        if not isinstance(row_index, int):
            raise ValueError(f"Invalid row_index in {path}: {row_index!r}")
        if row_index in indexed:
            raise ValueError(f"Duplicate row_index {row_index} in {path}")
        indexed[row_index] = row
    return indexed


def _metric_value(row: dict[str, Any], metric: str) -> float | None:
    if metric in GENERATION_METRICS:
        value = row.get(metric)
        return float(value) if isinstance(value, (int, float)) else None
    outcome = row.get("metrics", {}).get(metric, {})
    value = outcome.get("score")
    if outcome.get("status") != "ok" or not isinstance(
        value,
        (int, float),
    ):
        return None
    return float(value)


def _input_path(
    prompt_variant: str,
    query_type: str,
    metric: str,
) -> Path:
    filename = "answers.json" if metric in GENERATION_METRICS else "scores.json"
    if prompt_variant == "zero_shot":
        return BASELINE_DIR / "gpt4o" / query_type / filename
    return EXPERIMENT_DIR / prompt_variant / query_type / filename


def _run_test(
    prompt_variant: str,
    query_type: str,
    metric: str,
) -> dict[str, Any]:
    treatment = _load_rows(
        _input_path(prompt_variant, query_type, metric)
    )
    baseline = _load_rows(
        _input_path("zero_shot", query_type, metric)
    )
    common_indices = sorted(set(treatment) & set(baseline))

    treatment_scores: list[float] = []
    baseline_scores: list[float] = []
    excluded: list[dict[str, Any]] = []
    for row_index in common_indices:
        treatment_row = treatment[row_index]
        baseline_row = baseline[row_index]
        treatment_source_idx = treatment_row.get("source_idx")
        baseline_source_idx = baseline_row.get("source_idx")
        if treatment_source_idx != baseline_source_idx:
            raise ValueError(
                f"source_idx mismatch for {prompt_variant}/{query_type}, "
                f"row_index={row_index}"
            )
        treatment_value = _metric_value(treatment_row, metric)
        baseline_value = _metric_value(baseline_row, metric)
        if treatment_value is None or baseline_value is None:
            excluded.append(
                {
                    "row_index": row_index,
                    "source_idx": treatment_source_idx,
                    f"{prompt_variant}_score_available": (
                        treatment_value is not None
                    ),
                    "zero_shot_score_available": (
                        baseline_value is not None
                    ),
                }
            )
            continue
        treatment_scores.append(treatment_value)
        baseline_scores.append(baseline_value)

    if not treatment_scores:
        raise ValueError(
            f"No valid pairs for {prompt_variant}/{query_type}/{metric}"
        )

    treatment_array = np.asarray(treatment_scores, dtype=float)
    baseline_array = np.asarray(baseline_scores, dtype=float)
    differences = np.around(
        treatment_array - baseline_array,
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
        f"n_available_{prompt_variant}": len(treatment),
        "n_available_zero_shot": len(baseline),
        "n_valid_pairs": len(differences),
        "n_excluded_pairs": len(excluded),
        "n_zero_differences_omitted": zero_differences,
        f"{prompt_variant}_mean": float(np.mean(treatment_array)),
        f"{prompt_variant}_median": float(np.median(treatment_array)),
        "zero_shot_mean": float(np.mean(baseline_array)),
        "zero_shot_median": float(np.median(baseline_array)),
        (
            f"mean_difference_{prompt_variant}_minus_zero_shot"
        ): float(np.mean(differences)),
        (
            f"median_difference_{prompt_variant}_minus_zero_shot"
        ): float(np.median(differences)),
        "wilcoxon_statistic_w": statistic,
        "p_value_two_sided": p_value,
        "alpha": ALPHA,
        "significant_unadjusted": p_value < ALPHA,
        "excluded_pairs": excluded,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_PATH}"
        )

    results = {
        f"{prompt_variant}_vs_zero_shot": {
            query_type: {
                metric: _run_test(
                    prompt_variant,
                    query_type,
                    metric,
                )
                for metric in METRICS
            }
            for query_type in QUERY_TYPES
        }
        for prompt_variant in PROMPT_VARIANTS
    }
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(EXPERIMENT_DIR),
        "zero_shot_baseline_dir": str(BASELINE_DIR),
        "comparisons": [
            "one_shot_vs_zero_shot",
            "few_shot_vs_zero_shot",
        ],
        "difference_definition": (
            "prompt_variant_score_minus_zero_shot_score"
        ),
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
        "metric_notes": {
            "ragas_noise_sensitivity_relevant": "lower is better",
            "generator_latency_ms": "lower is better",
            "output_tokens": "lower is fewer tokens",
            "lint_ii": (
                "target score band is [34, 46); "
                "higher is not automatically better"
            ),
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

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=False)
    with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
