from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

from rag.config import HELDOUT_DIR, TEST_HOLDOUT_CSV
from rag.metrics.lint_ii_score import score_lint_ii

OUT_DIR = HELDOUT_DIR / "keyword"


def _avg(vals: list[float | int | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return float(statistics.mean(clean)) if clean else None


def main() -> None:
    p = argparse.ArgumentParser(
        description="LiNT-II op holdout gold Antwoord (n=235)"
    )
    p.add_argument("--holdout-csv", type=Path, default=TEST_HOLDOUT_CSV)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    df = pd.read_csv(args.holdout_csv)
    if "Antwoord" not in df.columns:
        raise RuntimeError("Holdout-CSV heeft geen kolom Antwoord")
    n = len(df)
    if n != 235:
        raise RuntimeError(f"Verwacht 235 holdout-rijen, kreeg {n}")

    cache: dict[str, dict] = {}
    rows = []
    for i, r in df.iterrows():
        text = str(r.get("Antwoord") or "").strip()
        src = int(r["source_idx"])
        if text not in cache:
            lint = score_lint_ii(text, active=True) or {}
            cache[text] = lint
        lint = cache[text]
        rows.append(
            {
                "row_index": int(i),
                "source_idx": src,
                "lint_score": lint.get("lint_score"),
                "lint_level": lint.get("moeilijkheidsniveau"),
                "n_chars": len(text),
            }
        )

    scores = [x["lint_score"] for x in rows]
    levels = [x["lint_level"] for x in rows]
    n_scored = sum(1 for s in scores if s is not None)
    n_b1 = sum(1 for x in rows if x["lint_level"] == 2)

    summary = {
        "n": n,
        "n_scored": n_scored,
        "text": "holdout gold Antwoord (onbewerkte FAQ, zelfde 235 als eval_gpt4o_rag_*)",
        "holdout_gold_lint": {
            "lint_score_avg": _avg(scores),
            "lint_level_avg": _avg(levels),
            "n_level_2_b1": n_b1,
        },
    }

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "holdout_gold_lint.json"
    rows_path = out / "holdout_gold_lint_rows.json"
    if summary_path.exists() or rows_path.exists():
        raise RuntimeError("Output bestaat al; niet overschrijven.")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"n={n}  scored={n_scored}")
    print(
        f"Holdout gold FAQ  LiNT score {_avg(scores):.3f}  niveau {_avg(levels):.3f}"
        f"  (niveau 2: {n_b1}/{n_scored})"
    )
    print(f"nieuw: {summary_path}")
    print(f"nieuw: {rows_path}")


if __name__ == "__main__":
    main()
