"""Iteratie 3: paden en bestands-I/O voor de generatorvergelijking."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from rag.config import ITER3_GENERATOR_DIR, ITER2_RETRIEVAL_DIR, ROOT, VALIDATION_CSV

OUTPUT_DIR = ITER3_GENERATOR_DIR
RUN_DIR = OUTPUT_DIR / "run"
METRICS_DIR = RUN_DIR
LOGS_DIR = RUN_DIR / "logs"
PROGRESS_DIR = OUTPUT_DIR

AZURE_INDEX_NAME = "windenergie-qa-index-question-only-v1"
VECTOR_FIELD = "question_vector"
TOP_K = 3
EXPECTED_ROWS = 66
TEMPERATURE = 0.0
SEED = 0

ITER2_VECTOR_DIR = ITER2_RETRIEVAL_DIR / "inputs" / "vectors"


@dataclass(frozen=True)
class Iter3Run:
    generator: str
    query_type: str

    @property
    def stem(self) -> str:
        return f"eval_{self.generator}_{self.query_type}"

    @property
    def condition_dir(self) -> Path:
        return OUTPUT_DIR / self.generator / self.query_type

    @property
    def output_json(self) -> Path:
        return self.condition_dir / "answers.json"

    @property
    def generation_progress(self) -> Path:
        return self.condition_dir / "progress" / "generation.jsonl"

    @property
    def metrics_output_json(self) -> Path:
        return self.condition_dir / "scores.json"

    @property
    def metrics_progress(self) -> Path:
        return self.condition_dir / "progress" / "scores.jsonl"

    @property
    def generation_errors(self) -> Path:
        return self.condition_dir / "logs" / "errors.jsonl"

    @property
    def metric_errors(self) -> Path:
        return self.condition_dir / "logs" / "failures.jsonl"


RUNS = tuple(
    Iter3Run(generator=generator, query_type=query_type)
    for generator in ("gpt4o", "llama")
    for query_type in ("exact", "paraphrase")
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_text(content: str) -> str:
    return sha256_bytes(content.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl_durable(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Ongeldige JSONL in {path}, regel {line_number}: {exc}"
                ) from exc
    return rows


def load_progress_by_index(path: Path) -> dict[int, dict[str, Any]]:
    rows = load_jsonl(path)
    indexed: dict[int, dict[str, Any]] = {}
    for row in rows:
        row_index = int(row["row_index"])
        if row_index in indexed:
            raise RuntimeError(
                f"Dubbele row_index={row_index} in voortgangsbestand {path}"
            )
        indexed[row_index] = row
    return indexed


def select_runs(
    *,
    generator: str | None = None,
    query_type: str | None = None,
) -> list[Iter3Run]:
    return [
        run
        for run in RUNS
        if (generator is None or run.generator == generator)
        and (query_type is None or run.query_type == query_type)
    ]


def hash_files(paths: Iterable[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in sorted(set(paths))
    }


def input_vector_path(query_type: str) -> Path:
    return ITER2_VECTOR_DIR / f"{query_type}_query_vectors.jsonl"


def base_input_paths() -> dict[str, Path]:
    return {
        "validation_csv": VALIDATION_CSV,
        "exact_query_vectors": input_vector_path("exact"),
        "paraphrase_query_vectors": input_vector_path("paraphrase"),
    }
