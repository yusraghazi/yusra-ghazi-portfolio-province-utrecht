"""Iteratie 3: gepaarde Wilcoxon signed-rank tests tussen de generatoren."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "code"
    / "experiments"
    / "iter3_generator"
)
OUTPUT_PATH = EXPERIMENT_DIR / "wilcoxon" / "results.json"

QUERY_TYPES = ("exact", "paraphrase")
MODELS = ("gpt4o", "llama")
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


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def rows_by_index(path: Path) -> dict[int, dict[str, Any]]:
    document = load_json(path)
    rows = document.get("rows")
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


def metric_value(row: dict[str, Any], metric: str) -> float | None:
    if metric in GENERATION_METRICS:
        value = row.get(metric)
        return float(value) if isinstance(value, (int, float)) else None

    result = row.get("metrics", {}).get(metric, {})
    value = result.get("score")
    if result.get("status") != "ok" or not isinstance(value, (int, float)):
        return None
    return float(value)


def input_paths(query_type: str, metric: str) -> dict[str, Path]:
    filename = (
        "answers.json" if metric in GENERATION_METRICS else "scores.json"
    )
    return {
        model: EXPERIMENT_DIR / model / query_type / filename
        for model in MODELS
    }


def run_test(query_type: str, metric: str) -> dict[str, Any]:
    paths = input_paths(query_type, metric)
    rows = {model: rows_by_index(path) for model, path in paths.items()}
    common_indices = sorted(set(rows["gpt4o"]) & set(rows["llama"]))

    gpt4o_scores: list[float] = []
    llama_scores: list[float] = []
    excluded: list[dict[str, Any]] = []

    for row_index in common_indices:
        gpt4o_row = rows["gpt4o"][row_index]
        llama_row = rows["llama"][row_index]
        if gpt4o_row.get("source_idx") != llama_row.get("source_idx"):
            raise ValueError(
                f"source_idx mismatch for {query_type}, row_index={row_index}"
            )

        gpt4o_value = metric_value(gpt4o_row, metric)
        llama_value = metric_value(llama_row, metric)
        if gpt4o_value is None or llama_value is None:
            excluded.append(
                {
                    "row_index": row_index,
                    "source_idx": gpt4o_row.get("source_idx"),
                    "gpt4o_score_available": gpt4o_value is not None,
                    "llama_score_available": llama_value is not None,
                }
            )
            continue
        gpt4o_scores.append(gpt4o_value)
        llama_scores.append(llama_value)

    if not gpt4o_scores:
        raise ValueError(f"No valid pairs for {query_type}/{metric}")

    gpt4o_array = np.asarray(gpt4o_scores, dtype=float)
    llama_array = np.asarray(llama_scores, dtype=float)
    differences = np.around(
        gpt4o_array - llama_array,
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
        "n_available_gpt4o": len(rows["gpt4o"]),
        "n_available_llama": len(rows["llama"]),
        "n_valid_pairs": len(differences),
        "n_excluded_pairs": len(excluded),
        "n_zero_differences_omitted": zero_differences,
        "gpt4o_mean": float(np.mean(gpt4o_array)),
        "gpt4o_median": float(np.median(gpt4o_array)),
        "llama_mean": float(np.mean(llama_array)),
        "llama_median": float(np.median(llama_array)),
        "mean_difference_gpt4o_minus_llama": float(np.mean(differences)),
        "median_difference_gpt4o_minus_llama": float(np.median(differences)),
        "wilcoxon_statistic_w": statistic,
        "p_value_two_sided": p_value,
        "alpha": ALPHA,
        "significant_unadjusted": p_value < ALPHA,
        "excluded_pairs": excluded,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_PATH}")

    source_urls = [
        "https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/signrank.htm",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html",
    ]
    results = {
        query_type: {
            metric: run_test(query_type, metric) for metric in METRICS
        }
        for query_type in QUERY_TYPES
    }
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": str(EXPERIMENT_DIR),
        "comparison": "gpt4o_vs_llama",
        "difference_definition": "gpt4o_score_minus_llama_score",
        "test": {
            "name": "Wilcoxon signed-rank test",
            "paired": True,
            "alternative": "two-sided",
            "zero_method": "wilcox",
            "method": "asymptotic",
            "continuity_correction": False,
            "tie_handling": "average ranks; asymptotic variance adjusted by SciPy",
            "difference_rounding_decimals": DIFFERENCE_DECIMALS,
            "alpha": ALPHA,
            "multiplicity_correction": None,
            "sources": source_urls,
        },
        "metric_notes": {
            "ragas_noise_sensitivity_relevant": "lower is better",
            "generator_latency_ms": "lower is better",
            "output_tokens": "lower is fewer tokens",
            "lint_ii": "target score band is [34, 46); higher is not automatically better",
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

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=False)
    with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
