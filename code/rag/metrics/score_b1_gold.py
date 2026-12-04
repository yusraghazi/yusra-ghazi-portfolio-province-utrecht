"""LiNT-II op de B1-voorbeelden van het provinciehuis (geen RAG)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from rag.metrics.lint_ii_score import (
    LINT_B1_FEATURE_TARGETS,
    LINT_FORMULA_FEATURES,
    diagnose_lint_b1_absolute,
    lint_evaluation_breakdown,
    lint_feature_columns,
    score_lint_ii,
)

QUESTION_ALIASES = ("Vraag", "vraag", "question", "Question")
ANSWER_ALIASES = (
    "Antwoord_B1",
    "antwoord_b1",
    "B1_antwoord",
    "b1_antwoord",
    "b1_answer",
    "Antwoord",
    "antwoord",
    "answer",
)
SOURCE_ALIASES = ("source_idx", "Source_idx", "id")


def _pick_column(fieldnames: list[str] | None, aliases: tuple[str, ...]) -> str | None:
    if not fieldnames:
        return None
    lower = {f.lower(): f for f in fieldnames}
    for alias in aliases:
        if alias in fieldnames:
            return alias
        if alias.lower() in lower:
            return lower[alias.lower()]
    return None


def _float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _feature_failures_b1(lint: dict[str, Any] | None) -> dict[str, bool]:
    margins = {
        "mean_log_word_frequency": 0.03,
        "mean_content_words_per_clause": 0.15,
        "proportion_concrete_nouns": 0.03,
        "mean_max_sdl": 0.3,
    }
    score = _float(lint.get("lint_score") if lint else None)
    level = _float(lint.get("moeilijkheidsniveau") if lint else None)
    in_b1 = score is not None and 34 <= score < 46

    fails: dict[str, bool] = {
        "faalt_b1_band": not in_b1,
        "faalt_niveau": level is not None and level > 2,
        "faalt_woordfrequentie": False,
        "faalt_inhoudswoorden": False,
        "faalt_concreet": False,
        "faalt_sdl": False,
    }
    if score is not None and (score >= 46 or score < 34):
        fails["faalt_b1_band"] = True

    key_to_fail = {
        "mean_log_word_frequency": "faalt_woordfrequentie",
        "mean_content_words_per_clause": "faalt_inhoudswoorden",
        "proportion_concrete_nouns": "faalt_concreet",
        "mean_max_sdl": "faalt_sdl",
    }
    for meta in LINT_FORMULA_FEATURES:
        key = meta["key"]
        target = LINT_B1_FEATURE_TARGETS.get(key)
        if target is None:
            continue
        gen_v = _float(lint.get(key) if lint else None)
        if gen_v is None:
            continue
        hoger = meta["richting"] == "hoger_beter"
        margin = margins[key]
        if hoger:
            fails[key_to_fail[key]] = gen_v < target - margin
        else:
            fails[key_to_fail[key]] = gen_v > target + margin

    return fails


def _wat_faalt(fails: dict[str, bool]) -> str:
    labels = {
        "faalt_b1_band": "b1_band",
        "faalt_niveau": "niveau>2",
        "faalt_woordfrequentie": "woordfrequentie",
        "faalt_inhoudswoorden": "inhoudswoorden_per_bijzin",
        "faalt_concreet": "te_weinig_concrete_znw",
        "faalt_sdl": "sdl_te_hoog",
    }
    parts = [labels[k] for k in labels if fails.get(k)]
    return "; ".join(parts) if parts else "geen_probleem"


def build_b1_gold_row(
    *,
    row_index: int,
    source_idx: int | None,
    question: str,
    b1_answer: str,
) -> dict[str, Any]:
    lint = score_lint_ii(b1_answer, active=True)
    fails = _feature_failures_b1(lint)
    issues = diagnose_lint_b1_absolute(lint)

    row: dict[str, Any] = {
        "row_index": row_index,
        "source_idx": source_idx,
        "question": question,
        "lint_geanalyseerd": "antwoord",
        "b1_answer": b1_answer,
        "lint_diagnose": "; ".join(issues),
        "in_b1_band": (
            lint is not None
            and lint.get("lint_score") is not None
            and 34 <= float(lint["lint_score"]) < 46
        ),
        "wat_faalt": _wat_faalt(fails),
        **{k: fails[k] for k in fails},
    }
    row.update(lint_feature_columns(lint, prefix="b1"))
    for meta in LINT_FORMULA_FEATURES:
        row[f"target_{meta['kolom']}"] = LINT_B1_FEATURE_TARGETS.get(meta["key"])
    return row


SUMMARY_FIELDS = [
    "row_index",
    "source_idx",
    "question",
    "lint_geanalyseerd",
    "b1_answer",
    "b1_lint_score",
    "b1_lint_niveau",
    "b1_lint_band",
    *[f"b1_{m['kolom']}" for m in LINT_FORMULA_FEATURES],
    *[f"target_{m['kolom']}" for m in LINT_FORMULA_FEATURES],
    "in_b1_band",
    "faalt_b1_band",
    "faalt_niveau",
    "faalt_woordfrequentie",
    "faalt_inhoudswoorden",
    "faalt_concreet",
    "faalt_sdl",
    "wat_faalt",
    "lint_diagnose",
]

SENTENCE_FIELDS = [
    "row_index",
    "source_idx",
    "text_kind",
    "question",
    "sentence_idx",
    "sentence_text",
    "lint_score",
    "lint_niveau",
    "sent_length",
    "max_sdl",
    "content_words_per_clause",
    "mean_log_word_frequency",
    "proportion_concrete_nouns",
    "n_subordinate_clauses",
    "least_frequent_words",
    "concrete_nouns",
    "abstract_nouns",
    "content_words",
    "passive_constructions",
]

WORD_FIELDS = [
    "row_index",
    "source_idx",
    "text_kind",
    "question",
    "sentence_idx",
    "token_idx",
    "word",
    "pos",
    "tag",
    "word_frequency",
    "dep_length",
    "noun_type",
    "is_content_word",
    "is_noun",
    "sentence_text",
]


def _docx_paragraphs(path: Path) -> list[str]:
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    paragraphs: list[str] = []
    for para in root.iter(f"{w_ns}p"):
        parts: list[str] = []
        for t in para.iter(f"{w_ns}t"):
            if t.text:
                parts.append(t.text)
            if t.tail:
                parts.append(t.tail)
        line = "".join(parts).strip()
        if line:
            paragraphs.append(line)
    return paragraphs


def parse_b1_docx(path: Path) -> list[dict[str, str]]:
    """Parse V:/A:-structuur uit provinciehuis-Wordbestand."""
    pairs: list[tuple[str, str]] = []
    current_q: str | None = None
    current_a_parts: list[str] = []

    def flush() -> None:
        nonlocal current_q, current_a_parts
        if current_q and current_a_parts:
            pairs.append((current_q, " ".join(current_a_parts)))
        current_q = None
        current_a_parts = []

    for line in _docx_paragraphs(path):
        if line.startswith("V:"):
            flush()
            current_q = line[2:].strip()
        elif line.startswith("A:"):
            current_a_parts = [line[2:].strip()]
        elif current_a_parts:
            current_a_parts.append(line)
    flush()

    if not pairs:
        raise ValueError(f"Geen V:/A:-paren gevonden in {path}")

    return [{"Vraag": q, "Antwoord_B1": a} for q, a in pairs]


def _match_source_idx(question: str, corpus_csv: Path | None) -> str:
    if not corpus_csv or not corpus_csv.is_file():
        return ""

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    nq = norm(question)
    with corpus_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        vq = norm(row.get("Vraag") or "")
        if vq == nq:
            return str(row.get("source_idx") or "")
    for row in rows:
        vq = norm(row.get("Vraag") or "")
        if nq in vq or vq in nq or nq[:50] in vq:
            return str(row.get("source_idx") or "")
    return ""


def docx_to_csv(
    docx_path: Path,
    output_csv: Path,
    *,
    corpus_csv: Path | None = None,
) -> Path:
    rows = parse_b1_docx(docx_path)
    for row in rows:
        row["source_idx"] = _match_source_idx(row["Vraag"], corpus_csv)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_idx", "Vraag", "Antwoord_B1"])
        w.writeheader()
        w.writerows(rows)
    return output_csv


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def score_b1_gold_csv(
    input_csv: Path,
    output_dir: Path | None = None,
    *,
    question_col: str | None = None,
    answer_col: str | None = None,
    source_col: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    with input_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        q_col = question_col or _pick_column(fieldnames, QUESTION_ALIASES)
        a_col = answer_col or _pick_column(fieldnames, ANSWER_ALIASES)
        s_col = source_col or _pick_column(fieldnames, SOURCE_ALIASES)
        if not q_col or not a_col:
            raise ValueError(
                f"Kon vraag/antwoord-kolom niet vinden in {input_csv}. "
                f"Kolommen: {fieldnames}. Gebruik --question-col / --answer-col."
            )

        raw_rows = list(reader)
    if limit is not None:
        raw_rows = raw_rows[:limit]

    out_dir = output_dir or input_csv.parent
    summary_path = out_dir / "lint_b1_gold_summary.csv"
    sentences_path = out_dir / "lint_b1_gold_sentences.csv"
    words_path = out_dir / "lint_b1_gold_words.csv"

    summary_rows: list[dict[str, Any]] = []
    sentence_rows: list[dict[str, Any]] = []
    word_rows: list[dict[str, Any]] = []

    for i, row in enumerate(raw_rows):
        question = (row.get(q_col) or "").strip()
        answer = (row.get(a_col) or "").strip()
        if not answer:
            continue
        src_raw = row.get(s_col) if s_col else None
        source_idx = int(src_raw) if src_raw not in (None, "") else None

        summary_rows.append(
            build_b1_gold_row(
                row_index=i,
                source_idx=source_idx,
                question=question,
                b1_answer=answer,
            )
        )
        s_rows, w_rows = lint_evaluation_breakdown(
            answer,
            text_kind="b1_gold",
            row_index=i,
            source_idx=source_idx,
            question=question,
        )
        sentence_rows.extend(s_rows)
        word_rows.extend(w_rows)

    _write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
    _write_csv(sentences_path, SENTENCE_FIELDS, sentence_rows)
    _write_csv(words_path, WORD_FIELDS, word_rows)

    n_in_band = sum(1 for r in summary_rows if r.get("in_b1_band"))
    n_total = len(summary_rows)
    summary = {
        "input_csv": str(input_csv),
        "n_scored": n_total,
        "n_in_b1_band": n_in_band,
        "pct_in_b1_band": round(100 * n_in_band / n_total, 1) if n_total else 0,
        "summary_csv": str(summary_path),
        "sentences_csv": str(sentences_path),
        "words_csv": str(words_path),
        "question_col": q_col,
        "answer_col": a_col,
    }
    summary_json = out_dir / "lint_b1_gold_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["summary_json"] = str(summary_json)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="LiNT-II op handgeschreven B1-voorbeeldantwoorden")
    p.add_argument("--input", type=Path, required=True, help="CSV of .docx (V:/A:-paren)")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Uitvoermap (default: zelfde map als input)",
    )
    p.add_argument(
        "--corpus-csv",
        type=Path,
        default=Path("eda/processed/windenergie_cleaned.csv"),
        help="Voor source_idx-koppeling bij .docx",
    )
    p.add_argument("--question-col", default=None)
    p.add_argument("--answer-col", default=None, help="Bijv. Antwoord_B1")
    p.add_argument("--source-col", default=None)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    input_path = args.input
    if input_path.suffix.lower() == ".docx":
        csv_path = (args.output or Path("eda/processed")) / "b1_gold_voorbeelden.csv"
        docx_to_csv(input_path, csv_path, corpus_csv=args.corpus_csv)
        print(f"Docx → CSV: {csv_path} ({len(parse_b1_docx(input_path))} paren)")
        input_path = csv_path

    result = score_b1_gold_csv(
        input_path,
        args.output,
        question_col=args.question_col,
        answer_col=args.answer_col,
        source_col=args.source_col,
        limit=args.limit,
    )
    print(
        f"B1 gold LiNT: {result['n_in_b1_band']}/{result['n_scored']} "
        f"in B1-band ({result['pct_in_b1_band']}%)"
    )
    print(f"  summary:   {result['summary_csv']}")
    print(f"  sentences: {result['sentences_csv']}")
    print(f"  words:     {result['words_csv']}")
    print(f"  stats:     {result['summary_json']}")


if __name__ == "__main__":
    main()
