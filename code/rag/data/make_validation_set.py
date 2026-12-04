from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import rag.config 

import pandas as pd

from rag.config import CLEANED_CSV, ROOT

HOLDOUT_CSV = ROOT / "eda" / "processed" / "windenergie_test_holdout.csv"
DEFAULT_OUT = ROOT / "eda" / "processed" / "windenergie_validation.csv"

from rag.data.paraphrase import (
    PARAPHRASE_SYSTEM,
    PARAPHRASE_USER_TMPL,
    generate_paraphrase as _generate_paraphrase,
    make_azure_paraphrase_fn as _make_azure_llm_fn,
)


def _load_corpus(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["Vraag", "Antwoord"])
    df["Vraag"] = df["Vraag"].str.strip()
    df["Antwoord"] = df["Antwoord"].str.strip()
    df = df[df["Vraag"] != ""]
    df = df[df["Antwoord"] != ""]
    return df


def _load_holdout_keys(path: Path) -> set[tuple[str, str]]:
    if not path.is_file():
        return set()
    keys: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = (row.get("Vraag") or "").strip()
            a = (row.get("Antwoord") or "").strip()
            if q and a:
                keys.add((q, a))
    return keys


def _stratified_sample(
    df: pd.DataFrame,
    holdout_keys: set[tuple[str, str]],
    n_per_topic: int,
    seed: int,
) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict] = []
    for topic, group in df.groupby("Onderwerp"):
        candidates = []
        for idx, row in group.iterrows():
            if (row["Vraag"], row["Antwoord"]) not in holdout_keys:
                candidates.append((idx, int(row["source_idx"])))
        if not candidates:
            continue
        rng.shuffle(candidates)
        selected = candidates[: n_per_topic]
        for idx, src_idx in selected:
            r = df.loc[idx]
            rows.append(
                {
                    "source_idx": src_idx,
                    "Onderwerp": r["Onderwerp"],
                    "Vraag": r["Vraag"],
                    "Antwoord": r["Antwoord"],
                    "Subcategorie": r.get("Subcategorie", ""),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Maak validatieset voor embedding-vergelijking")
    p.add_argument("--n-per-topic", type=int, default=5, help="Aantal vragen per onderwerp (standaard 5)")
    p.add_argument("--seed", type=int, default=0, help="Willekeurige seed voor sampling (standaard 0)")
    p.add_argument("--with-paraphrases", action="store_true", help="Genereer LLM-parafrases (Azure LLM vereist)")
    p.add_argument("--out-csv", type=Path, default=DEFAULT_OUT, help=f"Uitvoerpad (standaard {DEFAULT_OUT})")
    p.add_argument("--corpus-csv", type=Path, default=CLEANED_CSV)
    p.add_argument("--holdout-csv", type=Path, default=HOLDOUT_CSV)
    args = p.parse_args()

    print(f"Corpus laden: {args.corpus_csv}")
    df_corpus = _load_corpus(args.corpus_csv)
    print(f"  {len(df_corpus)} geldige Q&A-entries")

    print(f"Holdout laden: {args.holdout_csv}")
    holdout_keys = _load_holdout_keys(args.holdout_csv)
    print(f"  {len(holdout_keys)} holdout-entries uitgesloten")

    print(f"Gestratificeerde sampling: max {args.n_per_topic} per onderwerp …")
    df_val = _stratified_sample(df_corpus, holdout_keys, args.n_per_topic, args.seed)
    print(f"  {len(df_val)} validatievragen over {df_corpus['Onderwerp'].nunique()} onderwerpen")

    if args.with_paraphrases:
        print("Parafrases genereren via Azure LLM …")
        llm_fn = _make_azure_llm_fn()
        paraphrases: list[str] = []
        for i, row in df_val.iterrows():
            q = row["Vraag"]
            print(f"  [{len(paraphrases)+1}/{len(df_val)}] {q[:60]} …")
            para = _generate_paraphrase(q, llm_fn)
            paraphrases.append(para)
        df_val["Vraag_parafrase"] = paraphrases
        n_ok = sum(1 for p in paraphrases if p)
        print(f"  {n_ok}/{len(paraphrases)} parafrases succesvol")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_val.to_csv(args.out_csv, index=False, encoding="utf-8")
    print(f"\nValidatieset opgeslagen: {args.out_csv}")
    print(f"Kolommen: {list(df_val.columns)}")

    topic_counts = df_val["Onderwerp"].value_counts()
    print("\nVerdeling per onderwerp:")
    for topic, cnt in topic_counts.items():
        print(f"  {topic:<35} {cnt}")


if __name__ == "__main__":
    main()
