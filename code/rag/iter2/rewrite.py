"""Iteratie 2: burgervraag herschrijven naar provinciaal taalgebruik, vóór retrieval."""
from __future__ import annotations

import rag.config  

from rag.core.llm import chat_complete

_SYSTEM = (
    "Je krijgt een informele burgervraag over windenergie in de provincie Utrecht. "
    "Herschrijf deze vraag naar formeel bestuurlijk Nederlands zoals de provincie die zou formuleren. "
    "Gebruik beleids- en vakjargon waar van toepassing (bijv. 'windturbine' i.p.v. 'molen', "
    "'tiphoogte', 'geluidsbelasting', 'participatie', 'planMER', 'projectgebied'). "
    "Geef alleen de herschreven vraag terug, zonder uitleg of inleiding."
)


def rewrite_query(question: str, *, temperature: float = 0.0) -> str:
    result = chat_complete(
        [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": question},
        ],
        temperature=temperature,
    )
    return (result or question).strip()
