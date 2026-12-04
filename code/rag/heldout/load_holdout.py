"""Laad de holdout (n=235) uit windenergie_test_holdout_eval.csv.

Elke rij heeft source_idx, de kennisbankvraag, het kennisbankantwoord
en Vraag_parafrase. Exact en parafrase horen bij dezelfde rij;
de volgorde in het bestand is geen koppelsleutel.
"""
from __future__ import annotations

import csv
import json
from typing import Any

from rag.config import HOLDOUT_EVAL_CSV
from rag.heldout.common import (
    EXPECTED_ROWS,
    INPUTS_DIR,
    atomic_write_json,
    sha256_file,
)

HOLDOUT_EVAL_JSON = INPUTS_DIR / "holdout_eval.json"


def load_holdout_eval(*, write: bool = True) -> dict[str, Any]:
    path = HOLDOUT_EVAL_CSV
    if not path.is_file():
        raise FileNotFoundError(
            "Holdout-eval-CSV ontbreekt: "
            f"{path}. Dit bestand bevat Vraag_parafrase per source_idx."
        )
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            source_idx = int(row["source_idx"])
            question = (row.get("Vraag") or "").strip()
            paraphrase = (row.get("Vraag_parafrase") or "").strip()
            answer = (row.get("Antwoord") or "").strip()
            if not question or not answer or not paraphrase:
                raise RuntimeError(
                    f"{path}: lege vraag, parafrase of antwoord "
                    f"bij row_index={row_index} source_idx={source_idx}"
                )
            rows.append(
                {
                    "row_index": row_index,
                    "source_idx": source_idx,
                    "exact_question": question,
                    "paraphrase": paraphrase,
                    "reference_answer": answer,
                }
            )
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{path}: {len(rows)} rijen; verwacht {EXPECTED_ROWS}"
        )
    source_idxs = [row["source_idx"] for row in rows]
    if len(set(source_idxs)) != EXPECTED_ROWS:
        raise RuntimeError(f"{path}: source_idx is niet uniek")
    payload = {
        "n": EXPECTED_ROWS,
        "paired_on": "source_idx",
        "n_paired": len(rows),
        "holdout_eval_csv": str(path),
        "holdout_eval_csv_sha256": sha256_file(path),
        "rows": rows,
    }
    if write:
        atomic_write_json(HOLDOUT_EVAL_JSON, payload)
    return payload


def query_text(row: dict[str, Any], query_type: str) -> str:
    if query_type == "exact":
        value = str(row["exact_question"]).strip()
    elif query_type == "paraphrase":
        value = str(row["paraphrase"]).strip()
    else:
        raise ValueError(f"Onbekend query_type: {query_type}")
    if not value:
        raise ValueError(f"Lege query voor source_idx={row['source_idx']}")
    return value


def main() -> None:
    payload = load_holdout_eval(write=True)
    print(
        json.dumps(
            {
                "n_paired": payload["n_paired"],
                "paired_on": payload["paired_on"],
                "holdout_eval_csv": payload["holdout_eval_csv"],
                "output": str(HOLDOUT_EVAL_JSON),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
