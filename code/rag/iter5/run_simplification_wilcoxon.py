"""Iteratie 5: Wilcoxon van post-hoc en beide tegen in-prompt."""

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

from rag.config import ITER5_SIMPLIFICATION_DIR


EXPERIMENT_DIR = ITER5_SIMPLIFICATION_DIR
OUTPUT_PATH = EXPERIMENT_DIR / "wilcoxon" / "results.json"

COMPARISONS = (
    ("post_hoc", "in_prompt"),
    ("beide", "in_prompt"),
)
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
    if outcome.get("status") != "ok" or not isinstance(value, (int, float)):
        return None
    return float(value)


def _input_path(condition: str, query_type: str, metric: str) -> Path:
    folder = "both" if condition == "beide" else condition
    filename = "answers.json" if metric in GENERATION_METRICS else "scores.json"
    return EXPERIMENT_DIR / folder / query_type / filename


def _run_test(
    first: str,
    second: str,
    query_type: str,
    metric: str,
) -> dict[str, Any]:
    first_rows = _load_rows(_input_path(first, query_type, metric))
    second_rows = _load_rows(_input_path(second, query_type, metric))
    common = sorted(set(first_rows) & set(second_rows))

    first_scores: list[float] = []
    second_scores: list[float] = []
    excluded: list[dict[str, Any]] = []
    for row_index in common:
        first_row = first_rows[row_index]
        second_row = second_rows[row_index]
        if first_row.get("source_idx") != second_row.get("source_idx"):
            raise ValueError(
                f"source_idx mismatch for {first}_vs_{second}/{query_type}, "
                f"row_index={row_index}"
            )
        first_value = _metric_value(first_row, metric)
        second_value = _metric_value(second_row, metric)
        if first_value is None or second_value is None:
            excluded.append(
                {
                    "row_index": row_index,
                    "source_idx": first_row.get("source_idx"),
                    f"{first}_score_available": first_value is not None,
                    f"{second}_score_available": second_value is not None,
                }
            )
            continue
        first_scores.append(first_value)
        second_scores.append(second_value)

    if not first_scores:
        raise ValueError(
            f"No valid pairs for {first}_vs_{second}/{query_type}/{metric}"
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
        "paired_on": "source_idx",
        f"n_available_{first}": len(first_rows),
        f"n_available_{second}": len(second_rows),
        "n_valid_pairs": len(differences),
        "n_excluded_pairs": len(excluded),
        "n_zero_differences_omitted": zero_differences,
        f"{first}_mean": float(np.mean(first_array)),
        f"{first}_median": float(np.median(first_array)),
        f"{second}_mean": float(np.mean(second_array)),
        f"{second}_median": float(np.median(second_array)),
        f"mean_difference_{first}_minus_{second}": float(np.mean(differences)),
        f"median_difference_{first}_minus_{second}": float(
            np.median(differences)
        ),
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
        f"{first}_vs_{second}": {
            query_type: {
                metric: _run_test(first, second, query_type, metric)
                for metric in METRICS
            }
            for query_type in QUERY_TYPES
        }
        for first, second in COMPARISONS
    }
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(EXPERIMENT_DIR),
        "comparisons": [
            f"{first}_vs_{second}" for first, second in COMPARISONS
        ],
        "difference_definition": "first_condition_minus_second_condition",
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

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
