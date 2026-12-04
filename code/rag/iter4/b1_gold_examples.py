"""Iteratie 4: B1-voorbeelden van het provinciehuis (one-shot en few-shot)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rag.config import CLEANED_CSV, ROOT

B1_GOLD_CSV = ROOT / "eda" / "processed" / "b1_gold_voorbeelden.csv"

B1_GOLD_ONE_SHOT_SOURCE_IDX = 729
B1_GOLD_FEW_SHOT_SOURCE_IDXS = (19, 255, 360, 729)

# Alleen 729 zit in de B1-band [34,46).
B1_GOLD_LINT_SCORES: dict[int, float] = {
    19: 59.71,
    255: 49.52,
    360: 48.88,
    729: 43.53,
}


@dataclass(frozen=True)
class B1GoldExample:
    source_idx: int
    topic: str
    question: str
    formal_answer: str
    b1_answer: str


def _normalize_question(text: str) -> str:
    return " ".join((text or "").split()).strip().lower()


def _load_kb_by_idx() -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    with CLEANED_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = int(row["source_idx"])
            out[sid] = {
                "topic": (row.get("Onderwerp") or "").strip(),
                "question": (row.get("Vraag") or "").strip(),
                "formal_answer": (row.get("Antwoord") or "").strip(),
            }
    return out


def _resolve_source_idx(row: dict[str, str], kb: dict[int, dict[str, str]]) -> int:
    raw = (row.get("source_idx") or "").strip()
    if raw:
        return int(raw)
    q_norm = _normalize_question(row.get("Vraag") or "")
    for sid, entry in kb.items():
        if _normalize_question(entry["question"]) == q_norm:
            return sid
    raise ValueError(f"Geen source_idx voor B1-voorbeeld: {row.get('Vraag', '')[:80]}")


def _format_context_block(ex: B1GoldExample) -> str:
    return (
        f"[1] — {ex.topic} — Gebied: provincie Utrecht (algemeen)\n"
        f"Vraag: {ex.question}\n"
        f"Antwoord: {ex.formal_answer}"
    )


def _format_demo_block(ex: B1GoldExample) -> str:
    return (
        f"Bronfragmenten:\n\n{_format_context_block(ex)}\n\n"
        f"Vraag: {ex.question}\n\n"
        f"Antwoord: {ex.b1_answer}\n\n"
        "---\n\n"
    )


@lru_cache(maxsize=1)
def load_b1_gold_examples() -> tuple[B1GoldExample, ...]:
    kb = _load_kb_by_idx()
    examples: list[B1GoldExample] = []
    with B1_GOLD_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = _resolve_source_idx(row, kb)
            kb_row = kb[sid]
            examples.append(
                B1GoldExample(
                    source_idx=sid,
                    topic=kb_row["topic"],
                    question=kb_row["question"],
                    formal_answer=kb_row["formal_answer"],
                    b1_answer=(row.get("Antwoord_B1") or "").strip(),
                )
            )
    if not examples:
        raise RuntimeError(f"Geen B1-voorbeelden in {B1_GOLD_CSV}")
    return tuple(examples)


def b1_gold_example_by_idx(source_idx: int) -> B1GoldExample:
    for ex in load_b1_gold_examples():
        if ex.source_idx == source_idx:
            return ex
    raise KeyError(f"Geen B1-voorbeeld voor source_idx={source_idx}")


def b1_gold_few_shot_examples() -> list[B1GoldExample]:
    by_idx = {ex.source_idx: ex for ex in load_b1_gold_examples()}
    return [by_idx[sid] for sid in B1_GOLD_FEW_SHOT_SOURCE_IDXS]


def format_b1_gold_one_shot_prefix() -> str:
    ex = b1_gold_example_by_idx(B1_GOLD_ONE_SHOT_SOURCE_IDX)
    return (
        "Voorbeeld (volg deze stijl — B1 door provinciehuis, LiNT band [34,46)):\n\n"
        + _format_demo_block(ex)
    )


def format_b1_gold_few_shot_prefix() -> str:
    blocks = "".join(_format_demo_block(ex) for ex in b1_gold_few_shot_examples())
    return (
        "Voorbeelden (volg deze stijl — B1 door provinciehuis communicatieteam):\n\n"
        + blocks
    )
