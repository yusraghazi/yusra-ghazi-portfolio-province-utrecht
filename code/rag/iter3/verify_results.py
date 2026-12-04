"""Iteratie 3: controleren of alle outputs compleet zijn, daarna een manifest schrijven."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from rag.iter3.common import (
    EXPECTED_ROWS,
    LOGS_DIR,
    METRICS_DIR,
    OUTPUT_DIR,
    RUNS,
    atomic_write_json,
    load_jsonl,
    sha256_file,
    utc_now,
)


def _json_counts(path: Path) -> tuple[int, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        rows = payload["rows"]
        return len(rows), len(
            {
                int(row["row_index"])
                for row in rows
                if isinstance(row, dict) and row.get("row_index") is not None
            }
        )
    return 1, 0


def _jsonl_counts(path: Path) -> tuple[int, int]:
    rows = load_jsonl(path)
    questions = {
        int(row["row_index"])
        for row in rows
        if row.get("row_index") is not None
    }
    return len(rows), len(questions)


def _file_record(path: Path) -> dict[str, Any]:
    if path.suffix == ".jsonl":
        n_records, n_questions = _jsonl_counts(path)
    elif path.suffix == ".json":
        n_records, n_questions = _json_counts(path)
    else:
        n_records, n_questions = 0, 0
    return {
        "path": str(path.relative_to(OUTPUT_DIR)),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "n_records": n_records,
        "n_questions": n_questions,
    }


def _metric_failures() -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for run in RUNS:
        if not run.metrics_output_json.is_file():
            continue
        payload = json.loads(
            run.metrics_output_json.read_text(encoding="utf-8")
        )
        run_summary: dict[str, Any] = {}
        for metric, metric_summary in payload["summary"]["metrics"].items():
            run_summary[metric] = {
                "n_failed": metric_summary["n_failed"],
                "failure_reasons": metric_summary["failure_reasons"],
            }
        summary[run.stem] = run_summary
    return summary


def main() -> None:
    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for run in RUNS:
        run_checks: dict[str, Any] = {}
        for label, path in (
            ("generation", run.output_json),
            ("metrics", run.metrics_output_json),
        ):
            if not path.is_file():
                run_checks[label] = {
                    "exists": False,
                    "n_questions": 0,
                }
                failures.append(f"{run.stem}: {label} ontbreekt")
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            n_questions = len(payload.get("rows", []))
            run_checks[label] = {
                "exists": True,
                "n_questions": n_questions,
            }
            if n_questions != EXPECTED_ROWS:
                failures.append(
                    f"{run.stem}: {label} heeft {n_questions}, "
                    f"verwacht {EXPECTED_ROWS}"
                )
        checks[run.stem] = run_checks

    manifest_path = LOGS_DIR / "manifest.json"
    files = sorted(
        path
        for path in OUTPUT_DIR.rglob("*")
        if path.is_file()
        and path != manifest_path
        and not path.name.endswith(".tmp")
    )
    manifest = {
        "created_at": utc_now(),
        "experiment_dir": str(OUTPUT_DIR),
        "expected_questions_per_run": EXPECTED_ROWS,
        "status": "complete" if not failures else "incomplete",
        "validation_failures": failures,
        "run_checks": checks,
        "metric_failures": _metric_failures(),
        "n_files": len(files),
        "files": [_file_record(path) for path in files],
    }
    atomic_write_json(manifest_path, manifest)
    if failures:
        raise RuntimeError(
            "Resultaatcontrole mislukt:\n" + "\n".join(failures)
        )
    print(
        json.dumps(
            {
                "status": "complete",
                "n_files": len(files),
                "runs": checks,
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
