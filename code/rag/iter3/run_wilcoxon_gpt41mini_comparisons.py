"""Iteratie 3: extra Wilcoxon-tests met GPT-4.1-mini."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.stats import wilcoxon

from rag.iter3.run_wilcoxon_signed_rank import (
    ALPHA,
    DIFFERENCE_DECIMALS,
    EXPERIMENT_DIR,
    GENERATION_METRICS,
    METRICS,
    metric_value,
    rows_by_index,
    sha256,
)


COMPARISONS = (
    ("gpt4o", "gpt41mini"),
    ("llama", "gpt41mini"),
)
QUERY_TYPES = ("exact", "paraphrase")
OUTPUT_PATH = EXPERIMENT_DIR / "wilcoxon" / "gpt41mini_comparisons.json"


def input_path(model: str, query_type: str, metric: str) -> Path:
    filename = (
        "answers.json" if metric in GENERATION_METRICS else "scores.json"
    )
    return EXPERIMENT_DIR / model / query_type / filename


def run_test(
    first_model: str,
    second_model: str,
    query_type: str,
    metric: str,
) -> dict[str, Any]:
    rows = {
        model: rows_by_index(input_path(model, query_type, metric))
        for model in (first_model, second_model)
    }
    common_indices = sorted(
        set(rows[first_model]) & set(rows[second_model])
    )

    first_scores: list[float] = []
    second_scores: list[float] = []
    excluded: list[dict[str, Any]] = []

    for row_index in common_indices:
        first_row = rows[first_model][row_index]
        second_row = rows[second_model][row_index]
        if first_row.get("source_idx") != second_row.get("source_idx"):
            raise ValueError(
                f"source_idx mismatch for {query_type}, row_index={row_index}"
            )

        first_value = metric_value(first_row, metric)
        second_value = metric_value(second_row, metric)
        if first_value is None or second_value is None:
            excluded.append(
                {
                    "row_index": row_index,
                    "source_idx": first_row.get("source_idx"),
                    f"{first_model}_score_available": first_value is not None,
                    f"{second_model}_score_available": (
                        second_value is not None
                    ),
                }
            )
            continue
        first_scores.append(first_value)
        second_scores.append(second_value)

    if not first_scores:
        raise ValueError(
            f"No valid pairs for "
            f"{first_model}_vs_{second_model}/{query_type}/{metric}"
        )

    first_array = np.asarray(first_scores, dtype=float)
    second_array = np.asarray(second_scores, dtype=float)
    differences = np.around(
        first_array - second_array,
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
        f"n_available_{first_model}": len(rows[first_model]),
        f"n_available_{second_model}": len(rows[second_model]),
        "n_valid_pairs": len(differences),
        "n_excluded_pairs": len(excluded),
        "n_zero_differences_omitted": zero_differences,
        f"{first_model}_mean": float(np.mean(first_array)),
        f"{first_model}_median": float(np.median(first_array)),
        f"{second_model}_mean": float(np.mean(second_array)),
        f"{second_model}_median": float(np.median(second_array)),
        (
            f"mean_difference_{first_model}_minus_{second_model}"
        ): float(np.mean(differences)),
        (
            f"median_difference_{first_model}_minus_{second_model}"
        ): float(np.median(differences)),
        "wilcoxon_statistic_w": statistic,
        "p_value_two_sided": p_value,
        "alpha": ALPHA,
        "significant_unadjusted": p_value < ALPHA,
        "excluded_pairs": excluded,
    }


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUTPUT_PATH}"
        )

    results = {
        f"{first_model}_vs_{second_model}": {
            query_type: {
                metric: run_test(
                    first_model,
                    second_model,
                    query_type,
                    metric,
                )
                for metric in METRICS
            }
            for query_type in QUERY_TYPES
        }
        for first_model, second_model in COMPARISONS
    }
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(EXPERIMENT_DIR),
        "comparisons": [
            f"{first_model}_vs_{second_model}"
            for first_model, second_model in COMPARISONS
        ],
        "difference_definition": "first_model_score_minus_second_model_score",
        "test": {
            "name": "Wilcoxon signed-rank test",
            "paired": True,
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
            "sha256": sha256(Path(__file__).resolve()),
        },
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
