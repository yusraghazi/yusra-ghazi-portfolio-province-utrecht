"""Iteratie 2: paden, indexnamen en retrieval-strategieën (question-only)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from rag.config import EXPERIMENTS_DIR, ROOT

OUTPUT_DIR = EXPERIMENTS_DIR / "iter2_retrieval"
INPUTS_DIR = OUTPUT_DIR / "inputs"
TABLES_DIR = OUTPUT_DIR / "tables"
RUN_DIR = OUTPUT_DIR / "run"
LOGS_DIR = RUN_DIR / "logs"
OPENSEARCH_BEFORE_EF500_DIR = (
    ROOT / "archive1" / "experiments" / "iter2_opensearch_before_ef500"
)


def retrieval_output_dir(platform: str) -> Path:
    if platform == "opensearch":
        return OPENSEARCH_BEFORE_EF500_DIR / "retrieval"
    if platform == "opensearch_ef500":
        return OUTPUT_DIR / "opensearch" / "retrieval"
    return OUTPUT_DIR / platform / "retrieval"


def summary_output_dir(platform: str) -> Path:
    if platform == "opensearch":
        return OPENSEARCH_BEFORE_EF500_DIR / "summaries"
    if platform == "opensearch_ef500":
        return OUTPUT_DIR / "opensearch" / "summaries"
    return OUTPUT_DIR / platform / "summaries"

VALIDATION_CSV = ROOT / "eda" / "processed" / "windenergie_validation.csv"
HOLDOUT_CSV = ROOT / "eda" / "processed" / "windenergie_test_holdout.csv"
CLEANED_CSV = ROOT / "eda" / "processed" / "windenergie_cleaned.csv"

AZURE_INDEX_NAME = "windenergie-qa-index-question-only-v1"
OPENSEARCH_INDEX_NAME = "windenergie-azure-small-question-only-v1"
OPENSEARCH_RRF_PIPELINE = "windenergie-question-only-rrf-v1"

VECTOR_FIELD = "question_vector"
EMBEDDING_LABEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
KS = (1, 3, 5)
MAX_K = max(KS)
RRF_RANK_CONSTANT = 60
VALIDATION_N = 66
VALIDATION_SEED = 0
EMBED_BATCH_SIZE = 64
SEARCH_WORKERS = 6

BM25_FIELDS = {
    "question": ["vraag"],
    "qa": ["vraag", "antwoord"],
}

STRATEGIES = (
    "bm25_question",
    "bm25_qa",
    "dense",
    "hybrid_question",
    "hybrid_qa",
    "rewrite_hybrid_question",
    "rewrite_hybrid_qa",
)
QUERY_TYPES = ("exact", "paraphrase")
PLATFORMS = ("azure", "opensearch")


def load_experiment_env() -> None:
    """Load code/.env without replacing shell exports."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        raise FileNotFoundError(f".env ontbreekt: {env_path}")
    load_dotenv(env_path, override=False)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class EventLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        payload = {"timestamp": utc_now(), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
