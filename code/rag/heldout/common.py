"""Gedeelde paden en bestands-I/O voor de bevroren holdout."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.config import HELDOUT_DIR
from rag.iter3.common import (
    append_jsonl_durable,
    atomic_write_json,
    hash_files,
    load_jsonl,
    load_progress_by_index,
    sha256_file,
    sha256_text,
    utc_now,
)

EXPERIMENT_DIR = HELDOUT_DIR / "rag"
METRICS_DIR = EXPERIMENT_DIR
LOGS_DIR = EXPERIMENT_DIR / "logs"
PROGRESS_DIR = EXPERIMENT_DIR
INPUTS_DIR = EXPERIMENT_DIR / "inputs"

AZURE_INDEX_NAME = "windenergie-qa-index-question-only-v1"
VECTOR_FIELD = "question_vector"
TOP_K = 3
EXPECTED_ROWS = 235
TEMPERATURE = 0.0
SEED = 0
QUERY_TYPES = ("exact", "paraphrase")


@dataclass(frozen=True)
class HoldoutRun:
    query_type: str
    generator: str = "gpt4o"
    prompt_variant: str = "one_shot"

    @property
    def stem(self) -> str:
        return f"eval_{self.generator}_{self.prompt_variant}_{self.query_type}"

    @property
    def condition_dir(self) -> Path:
        return EXPERIMENT_DIR / self.query_type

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
    def vector_jsonl(self) -> Path:
        return INPUTS_DIR / "vectors" / f"{self.query_type}_query_vectors.jsonl"


RUNS = tuple(HoldoutRun(query_type=query_type) for query_type in QUERY_TYPES)
