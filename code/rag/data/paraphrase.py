"""Parafrase-pipeline: ambtelijke KB-vragen naar informele burgervragen."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

import rag.config 

from rag.config import ROOT

PARAPHRASE_SYSTEM = (
    "Je bent een assistent die ambtelijke windenergie-vragen herformuleert als informele burgervragen "
    "in eenvoudig Nederlands (B1-niveau). Gebruik dagelijkse woorden en korte zinnen. "
    "Bewaar de inhoud volledig maar verander de formulering. Geef alleen de herformulering, zonder uitleg."
)

PARAPHRASE_USER_TMPL = "Herformuleer deze vraag als een informele burgervraag:\n\n{question}"


def make_azure_paraphrase_fn(*, temperature: float = 0.3) -> Callable[[str], str]:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import AzureChatOpenAI

    from rag.config import azure_chat_settings

    s = azure_chat_settings()
    llm = AzureChatOpenAI(
        azure_endpoint=s["endpoint"],
        api_key=s["api_key"],
        api_version=s["api_version"],
        azure_deployment=s["chat_deployment"],
        temperature=temperature,
    )

    def _call(question: str) -> str:
        resp = llm.invoke(
            [
                SystemMessage(content=PARAPHRASE_SYSTEM),
                HumanMessage(content=PARAPHRASE_USER_TMPL.format(question=question)),
            ]
        )
        return str(resp.content).strip()

    return _call


def generate_paraphrase(question: str, llm_fn: Callable[[str], str]) -> str:
    try:
        return llm_fn(question)
    except Exception as e:
        print(f"  Parafrase mislukt: {e}", file=sys.stderr)
        return ""


def add_paraphrase_column(
    df: pd.DataFrame,
    *,
    llm_fn: Callable[[str], str] | None = None,
    skip_existing: bool = False,
    question_col: str = "Vraag",
    output_col: str = "Vraag_parafrase",
) -> pd.DataFrame:
    out = df.copy()
    if output_col not in out.columns:
        out[output_col] = ""

    if llm_fn is None:
        llm_fn = make_azure_paraphrase_fn()

    need_mask = out[output_col].astype(str).str.strip() == ""
    if skip_existing:
        to_fill = out.index[need_mask]
    else:
        to_fill = out.index

    n = len(to_fill)
    print(f"Parafrases genereren ({n} vragen)…", flush=True)
    for i, idx in enumerate(to_fill, start=1):
        q = str(out.at[idx, question_col]).strip()
        print(f"  [{i}/{n}] {q[:70]}…", flush=True)
        out.at[idx, output_col] = generate_paraphrase(q, llm_fn)

    n_ok = (out[output_col].astype(str).str.strip() != "").sum()
    print(f"  {n_ok}/{len(out)} parafrases klaar.", flush=True)
    return out


def load_qa_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["Vraag", "Antwoord"])
    df["Vraag"] = df["Vraag"].astype(str).str.strip()
    df["Antwoord"] = df["Antwoord"].astype(str).str.strip()
    return df[(df["Vraag"] != "") & (df["Antwoord"] != "")].copy()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Parafrases toevoegen (zelfde prompts als de validatieset)",
    )
    p.add_argument(
        "--input-csv",
        type=Path,
        default=ROOT / "eda" / "processed" / "windenergie_test_holdout.csv",
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "eda" / "processed" / "windenergie_test_holdout_eval.csv",
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Vul alleen lege Vraag_parafrase aan (hervatten na onderbreking)",
    )
    args = p.parse_args()

    if not args.input_csv.is_file():
        print(f"FOUT: {args.input_csv} niet gevonden", file=sys.stderr)
        sys.exit(1)

    df = load_qa_csv(args.input_csv)
    if args.limit:
        df = df.head(args.limit)

    if args.skip_existing and args.output_csv.is_file():
        prev = load_qa_csv(args.output_csv)
        if "Vraag_parafrase" in prev.columns:
            df = df.merge(
                prev[["Vraag", "Antwoord", "Vraag_parafrase"]],
                on=["Vraag", "Antwoord"],
                how="left",
            )

    df = add_paraphrase_column(df, skip_existing=args.skip_existing)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False, encoding="utf-8")
    print(f"Opgeslagen: {args.output_csv}")


if __name__ == "__main__":
    main()
