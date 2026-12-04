from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from rag.config import CLEANED_CSV, HELDOUT_DIR, HOLDOUT_EVAL_CSV

WORD_RE = re.compile(r"[a-zà-öø-ÿ0-9]+", re.IGNORECASE)
STOPWORDS = frozenset(
    """
    de het een en of maar dus want omdat als er dan toen nu nog wel niet geen
    van voor naar tot met bij op in uit over onder tussen door aan om te
    is zijn was waren wordt worden heeft hebben had kan kunnen moet moeten
    zal zullen zou zouden mag mogen wil willen
    ik je jij u hij zij we wij ze
    dit dat die deze wat welke wie waar wanneer waarom hoe
    ook al alle alles iets niets veel meer meest weinig
    ja nee
    """.split()
)

OUT_DIR = HELDOUT_DIR / "keyword"


def tokenize(text: str) -> list[str]:
    words = [w.lower() for w in WORD_RE.findall(text or "")]
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


def keyword_search(query: str, corpus: list[dict]) -> tuple[int | None, int]:
    q_terms = tokenize(query)
    if not q_terms:
        return None, 0
    best_idx, best_score = None, 0
    for row in corpus:
        score = sum(1 for t in q_terms if t in row["haystack"])
        if score > best_score:
            best_score = score
            best_idx = row["source_idx"]
    if best_score <= 0:
        return None, 0
    return best_idx, best_score


def load_corpus(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        blob = f"{r.get('Vraag') or ''}\n{r.get('Antwoord') or ''}".lower()
        rows.append({"source_idx": int(r["source_idx"]), "haystack": blob})
    return rows


def load_holdout(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    if "Vraag_parafrase" not in df.columns:
        raise RuntimeError(f"{path} heeft geen kolom Vraag_parafrase")
    rows = []
    for i, r in df.iterrows():
        paraphrase = str(r.get("Vraag_parafrase") or "").strip()
        if not paraphrase:
            raise RuntimeError(
                f"{path}: lege Vraag_parafrase bij source_idx={r['source_idx']}"
            )
        rows.append(
            {
                "row_index": int(i),
                "exact_question": str(r["Vraag"] or "").strip(),
                "paraphrase": paraphrase,
                "source_idx": int(r["source_idx"]),
            }
        )
    return rows


def evaluate_keyword(pairs: list[tuple[str, int]], corpus: list[dict]) -> dict:
    hits, details = 0, []
    for q, gold in pairs:
        win, score = keyword_search(q, corpus)
        ok = win is not None and int(win) == int(gold)
        hits += int(ok)
        details.append(
            {
                "question": q,
                "gold_source_idx": gold,
                "pred_source_idx": win,
                "overlap": score,
                "hit": ok,
            }
        )
    n = len(pairs)
    return {"n": n, "hits": hits, "hr@1": hits / n if n else 0.0, "rows": details}


def main() -> None:
    p = argparse.ArgumentParser(
        description="Keyword Ctrl+F-proxy HR@1 on holdout (n=235)"
    )
    p.add_argument("--kb-csv", type=Path, default=CLEANED_CSV)
    p.add_argument("--holdout-csv", type=Path, default=HOLDOUT_EVAL_CSV)
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    holdout = load_holdout(args.holdout_csv)
    n = len(holdout)

    corpus = load_corpus(args.kb_csv)
    exact_kw = evaluate_keyword(
        [(r["exact_question"], r["source_idx"]) for r in holdout], corpus
    )
    para_kw = evaluate_keyword(
        [(r["paraphrase"], r["source_idx"]) for r in holdout],
        corpus,
    )

    print(f"n={n}")
    print(f"{'Metric':<22} {'Keyword':>10}")
    print(f"{'HR@1 Exact':<22} {exact_kw['hr@1']:>10.3f}")
    print(f"{'HR@1 Paraphrase':<22} {para_kw['hr@1']:>10.3f}")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "keyword_exact_rows.json").write_text(
        json.dumps(exact_kw["rows"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "keyword_para_rows.json").write_text(
        json.dumps(para_kw["rows"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"geschreven: {out} (RAG-eval niet aangeraakt)")


if __name__ == "__main__":
    main()
