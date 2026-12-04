"""Iteratie 4: geen neutrale prompt, geen leesplank."""
from __future__ import annotations

import os
import sys

from rag.config import rag_neutral_prompt


def assert_no_leesplank_pipeline(*, strict: bool = True) -> list[str]:
    errors: list[str] = []
    warnings: list[str] = []

    if rag_neutral_prompt():
        errors.append(
            "RAG_NEUTRAL_PROMPT=1 is actief. "
            "Dat is voor iteratie 3 (leesplank-baseline). Iteratie 4 moet dit UIT hebben."
        )

    for var in ("LEESPLANK_MODEL", "LEESPLANK_DEVICE"):
        if os.environ.get(var, "").strip():
            warnings.append(f"{var} is gezet in de omgeving (alleen nodig voor postprocess_results).")

    if errors:
        msg = "ITERATIE 4 CONFIG FOUT:\n" + "\n".join(f"  • {e}" for e in errors)
        if strict:
            raise RuntimeError(msg)
        print(msg, file=sys.stderr)

    if warnings:
        print(
            "ITERATIE 4 waarschuwingen:\n" + "\n".join(f"  • {w}" for w in warnings),
            file=sys.stderr,
        )

    return errors + warnings
