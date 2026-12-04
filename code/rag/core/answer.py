from __future__ import annotations

import rag.config 

from rag.metrics.lint_ii_score import LINT_II_WRITING_INSTRUCTIONS
from rag.core.gebiedsniveau import display_gebiedsniveau, PROVINCIE_LABEL
from rag.core.retrieve import Hit

UNKNOWN_FROM_SOURCES_NL = (
    "Op deze vraag kan ik geen goed antwoord geven. "
    "Neem contact op met een medewerker via e-mail voor een persoonlijk antwoord."
)


def is_unknown_answer(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    if UNKNOWN_FROM_SOURCES_NL.lower() in t:
        return True
    # Legacy / varianten
    return (
        "geen goed antwoord geven" in t
        or "niet veilig beantwoorden" in t
        or ("persoonlijk antwoord" in t and "medewerker" in t)
    )

# Standaard RAG-prompt (GPT-4o): LiNT-II niveau 2 in de stijlregels.
# Gebruikt door iteratie 3, iteratie 4, heldout RAG en de live chat.
# Iteratie 5: condities in_prompt en both. Niet de post-hoc-baseline.
SYSTEM_PROMPT = f"""Je bent een assistent voor vragen over windenergie en beleid in de provincie Utrecht.

Gebruik de bronfragmenten om elke vraag te beantwoorden. Geef het volledige antwoord uit het fragment — laat geen relevante informatie weg. Als het antwoord "nog niet bepaald" of "nog niet bekend" is, zeg dat dan inclusief alle context die het fragment geeft.

Zeg alleen exact "{UNKNOWN_FROM_SOURCES_NL}" als de fragmenten écht niets met het onderwerp van de vraag te maken hebben, of er niets in de kennisbank staat over het onderwerp van de vraag.

Verzin nooit feiten of details die niet in de fragmenten staan.

Gebiedsniveau: antwoorden gelden voor de hele provincie Utrecht of voor een windprojectgebied (Stichtse Vecht, Montfoort-Oudewater, Wijk bij Duurstede, Lopik). Bij een gekozen projectgebied: geef altijd eerst het volledige algemene antwoord uit provinciale fragmenten, en voeg daarna gebiedsspecifieke details toe. Vermeld duidelijk voor welk gebied het geldt.

{LINT_II_WRITING_INSTRUCTIONS}"""

# Zonder stijlinstructies. Iteratie 5 post-hoc: formele tekst als input voor leesplank.
SYSTEM_PROMPT_NEUTRAL = f"""Je bent een assistent voor vragen over windenergie en beleid in de provincie Utrecht.

Gebruik de bronfragmenten om elke vraag te beantwoorden. Geef het volledige antwoord uit het fragment — laat geen relevante informatie weg. Als het antwoord "nog niet bepaald" of "nog niet bekend" is, zeg dat dan inclusief alle context die het fragment geeft.

Zeg alleen exact "{UNKNOWN_FROM_SOURCES_NL}" als de fragmenten écht niets met het onderwerp van de vraag te maken hebben, of er niets in de kennisbank staat over het onderwerp van de vraag.

Verzin nooit feiten of details die niet in de fragmenten staan.

Gebiedsniveau: antwoorden gelden voor de hele provincie Utrecht of voor een windprojectgebied (Stichtse Vecht, Montfoort-Oudewater, Wijk bij Duurstede, Lopik). Bij een gekozen projectgebied: geef altijd eerst het volledige algemene antwoord uit provinciale fragmenten, en voeg daarna gebiedsspecifieke details toe. Vermeld duidelijk voor welk gebied het geldt."""

# User-template bij SYSTEM_PROMPT: LiNT-II niveau 2 (korte zinnen, gewone woorden).
# Zelfde plekken als SYSTEM_PROMPT (iteratie 3, 4, heldout RAG, chat; iteratie 5 in_prompt/both).
_USER_TEMPLATE = (
    "Bronfragmenten:\n\n"
    "{context}\n\n"
    "Vraag: {question}\n\n"
    "Geef het volledige antwoord uit de bronfragmenten. Laat geen relevante informatie weg. "
    "Schrijf op LiNT-II niveau 2 (B1), scoreband [34, 46): korte zinnen, gewone woorden. "
    "Splits alleen op, gooi niets weg. "
    "Als een fragment zegt dat iets 'nog niet bepaald' of 'nog niet bekend' is, geef dan die volledige uitleg terug. "
    "Verwijs NOOIT naar 'bron [1]', 'fragment [2]' of soortgelijke referenties in je antwoord. Geef gewoon de inhoud. "
    "Zeg alleen exact \""
    + UNKNOWN_FROM_SOURCES_NL
    + "\" als de fragmenten niets met het onderwerp te maken hebben."
)

# User-template bij SYSTEM_PROMPT_NEUTRAL: geen stijlinstructie.
# Iteratie 5 post-hoc.
_USER_TEMPLATE_NEUTRAL = (
    "Bronfragmenten:\n\n"
    "{context}\n\n"
    "Vraag: {question}\n\n"
    "Geef het volledige antwoord uit de bronfragmenten. Laat geen relevante informatie weg. "
    "Als een fragment zegt dat iets 'nog niet bepaald' of 'nog niet bekend' is, geef dan die volledige uitleg terug. "
    "Verwijs NOOIT naar 'bron [1]', 'fragment [2]' of soortgelijke referenties in je antwoord. Geef gewoon de inhoud. "
    "Zeg alleen exact \""
    + UNKNOWN_FROM_SOURCES_NL
    + "\" als de fragmenten niets met het onderwerp te maken hebben."
)

_HEALTH_KEYWORDS = {
    "pijn", "ziek", "gezondheid", "klacht", "symptoom", "slaap", "stress",
    "tinnitus", "duizelig", "hoofd", "rug", "oor", "hart", "bloed",
    "trillen", "trilling", "hinder", "last", "lichaam", "gevaarlijk", "geestelijk", 
    "gezondheidsklachten", "gezondheidsprobleem", "gezondheidsrisico", 
    "gezondheidsrisico's", "concentratie", "focus", "concentratieprobleem",
    "focusprobleem", "ademhalingsprobleem", "ademhalingsklachten",
}


def _is_health_question(question: str) -> bool:
    q_lower = question.lower()
    return any(kw in q_lower for kw in _HEALTH_KEYWORDS)


def hits_to_context(hits: list[Hit], question: str = "") -> str:
    parts: list[str] = []
    for i, h in enumerate(hits, start=1):
        m = h.metadata
        onderwerp = m.get("onderwerp") or m.get("subcategorie") or ""
        v = m.get("vraag", "")
        a = m.get("antwoord", "")
        label = f"[{i}] (score {h.score:.3f})"
        if onderwerp:
            label += f" — {onderwerp}"
        gebied = display_gebiedsniveau(m.get("gebiedsniveau"))
        label += f" — Gebied: {gebied}"
        parts.append(f"{label}\nVraag: {v}\nAntwoord: {a}")
    return "\n\n".join(parts)


def build_question_for_prompt(
    question: str,
    hits: list[Hit],
    *,
    gebiedsniveau: str | None = None,
) -> str:
    extra: list[str] = []

    if gebiedsniveau and gebiedsniveau != PROVINCIE_LABEL:
        gebied_label = display_gebiedsniveau(gebiedsniveau)
        extra.append(
            f"Instructie: geef het volledige antwoord voor '{gebied_label}'. "
            "Begin met alle relevante algemene informatie uit provinciale fragmenten "
            "(Gebied: provincie Utrecht). Voeg daarna aanvullende details toe die "
            f"specifiek voor {gebied_label} gelden. Laat geen algemene informatie weg."
        )

    if _is_health_question(question):
        for i, h in enumerate(hits, start=1):
            onderwerp = (h.metadata.get("onderwerp") or "").lower()
            if "gezondheid" in onderwerp:
                extra.append(
                    f"Instructie: fragment [{i}] gaat over gezondheidseffecten van windturbines. "
                    f"Gebruik de inhoud van fragment [{i}] als antwoord op deze vraag."
                )
                break

    if not extra:
        return question
    return question + "\n\n" + "\n".join(extra)
