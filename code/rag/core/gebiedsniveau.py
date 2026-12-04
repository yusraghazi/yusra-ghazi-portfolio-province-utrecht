from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

# Canonieke namen zoals in de kennisbank (Montfoort-Oudewater → één spelling).
CANONICAL_GEBIEDEN: tuple[str, ...] = (
    "Stichtse Vecht",
    "Montfoort Oudewater",
    "Wijk bij Duurstede",
    "Lopik",
)

PROVINCIE_LABEL = "provincie"

_GEBIED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Stichtse Vecht", re.compile(r"stichtse\s*vecht", re.I)),
    ("Montfoort Oudewater", re.compile(r"montfoort[\s\-/]*oudewater|montfoort\s+en\s+oudewater", re.I)),
    ("Wijk bij Duurstede", re.compile(r"wijk\s+bij\s+duurstede", re.I)),
    ("Lopik", re.compile(r"\blopik\b", re.I)),
)

_PROVINCIE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"hele\s+provincie", re.I),
    re.compile(r"provincie\s+utrecht", re.I),
    re.compile(r"provinciaal", re.I),
    re.compile(r"\bprovincie\b", re.I),
)

# Default: eerste N RRF-ranks voor conflictcheck (api kan override meegeven).
_DECISION_TOP_N = 6
# Letterlijke gelijkenis tussen twee kennisbank-vragen.
_CROSS_VRAAG_SIM = 0.60
# Gebruikersvraag lijkt sterk op kennisbank-vraag.
_HIGH_VRAAG_SIM = 0.82
# Gebruikersvraag lijkt redelijk op kennisbank-vraag (zelfde onderwerp, andere formulering).
_MODERATE_VRAAG_SIM = 0.55
# Antwoorden verschillen inhoudelijk.
_ANSWER_DIFF_SIM = 0.72

_STOPWORDS = frozenset({
    "wie", "wat", "hoe", "waar", "wanneer", "welke", "welk", "zijn", "is", "er",
    "de", "het", "een", "van", "voor", "bij", "ook", "al", "dat", "dit", "kan",
    "wordt", "worden", "moet", "nog", "niet", "met", "aan", "op", "in", "en",
    "of", "als", "dan", "om", "te", "naar", "over", "uit", "door", "word",
})

CLARIFICATION_MESSAGE = (
    "Uw vraag kan per windprojectgebied verschillen. "
    "Over welk gebied gaat het?"
)


@dataclass(frozen=True)
class GebiedsniveauDecision:
    needs_clarification: bool
    clarify_gebieden: tuple[str, ...] = ()
    include_provincie_option: bool = False


def _text_similarity(a: str, b: str) -> float:
    a_n = " ".join(a.lower().split())
    b_n = " ".join(b.lower().split())
    if not a_n or not b_n:
        return 0.0
    return SequenceMatcher(None, a_n, b_n).ratio()


def _hit_vraag(hit) -> str:
    return str(hit.metadata.get("vraag") or "")


def _hit_antwoord(hit) -> str:
    return str(hit.metadata.get("antwoord") or "")


def _answers_differ(hit_a, hit_b) -> bool:
    return _text_similarity(_hit_antwoord(hit_a), _hit_antwoord(hit_b)) < _ANSWER_DIFF_SIM


def _content_words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-zà-ÿ]+", text.lower())
        if len(w) > 3 and w not in _STOPWORDS
    }


def _topic_roots(words: set[str]) -> set[str]:
    """Grofweg zelfde stam (initiatiefnemer ≈ initiatiefnemers)."""
    return {w.rstrip("s") for w in words if len(w) > 4}


def _hit_relevant_to_user(question: str, hit) -> bool:
    vraag = _hit_vraag(hit)
    sim = _text_similarity(question, vraag)
    if sim >= _MODERATE_VRAAG_SIM:
        return True
    shared = _topic_roots(_content_words(question)) & _topic_roots(_content_words(vraag))
    return bool(shared) and sim >= 0.42


def _same_topic(question: str, vraag_a: str, vraag_b: str) -> bool:
    if _text_similarity(vraag_a, vraag_b) >= _CROSS_VRAAG_SIM:
        return True
    sim_a = _text_similarity(question, vraag_a)
    sim_b = _text_similarity(question, vraag_b)
    if sim_a >= _HIGH_VRAAG_SIM and sim_b >= _HIGH_VRAAG_SIM:
        return True
    roots_a = _topic_roots(_content_words(vraag_a))
    roots_b = _topic_roots(_content_words(vraag_b))
    roots_q = _topic_roots(_content_words(question))
    if roots_a & roots_b & roots_q:
        if sim_a >= _MODERATE_VRAAG_SIM and sim_b >= _MODERATE_VRAAG_SIM:
            return True
    if roots_a & roots_b and min(sim_a, sim_b) >= _MODERATE_VRAAG_SIM:
        return True
    return False


def assess_gebied_conflict(
    question: str,
    hits,
    known_gebied: str | None,
    *,
    top_n: int | None = None,
) -> GebiedsniveauDecision:
    """Vraag om gebied alleen bij echt antwoord-conflict tussen projecten in RRF-top."""
    if known_gebied:
        return GebiedsniveauDecision(False)

    limit = top_n if top_n is not None else _DECISION_TOP_N
    top = hits[: min(limit, len(hits))]
    regional = [h for h in top if hit_gebiedsniveau(h.metadata)]
    if not regional:
        return GebiedsniveauDecision(False)

    best_per_region: dict[str, object] = {}
    for h in regional:
        gebied = hit_gebiedsniveau(h.metadata)
        if not _hit_relevant_to_user(question, h):
            continue
        prev = best_per_region.get(gebied)
        if prev is None or h.score > prev.score:
            best_per_region[gebied] = h

    if len(best_per_region) < 2:
        return GebiedsniveauDecision(False)

    conflicted: set[str] = set()
    regions = list(best_per_region.keys())
    for i, g1 in enumerate(regions):
        h1 = best_per_region[g1]
        v1 = _hit_vraag(h1)
        for g2 in regions[i + 1 :]:
            h2 = best_per_region[g2]
            if _same_topic(question, v1, _hit_vraag(h2)) and _answers_differ(h1, h2):
                conflicted.add(g1)
                conflicted.add(g2)

    if len(conflicted) < 2:
        return GebiedsniveauDecision(False)

    include_provincie = False
    provincial = [h for h in top if not hit_gebiedsniveau(h.metadata)]
    if provincial:
        best_prov = max(provincial, key=lambda h: h.score)
        prov_vraag = _hit_vraag(best_prov)
        prov_matches_question = _text_similarity(question, prov_vraag) >= _HIGH_VRAAG_SIM
        for g in conflicted:
            reg_vraag = _hit_vraag(best_per_region[g])
            same_question = (
                prov_matches_question
                or _text_similarity(prov_vraag, reg_vraag) >= _HIGH_VRAAG_SIM
            )
            if same_question and _answers_differ(best_prov, best_per_region[g]):
                include_provincie = True
                break

    return GebiedsniveauDecision(
        True,
        clarify_gebieden=tuple(sorted(conflicted)),
        include_provincie_option=include_provincie,
    )


def clarification_options(
    *,
    clarify_gebieden: tuple[str, ...],
    include_provincie: bool = False,
) -> list[dict[str, str]]:
    options: list[dict[str, str]] = [
        {"value": g, "label": display_gebiedsniveau(g)}
        for g in clarify_gebieden
    ]
    if include_provincie:
        options.append({
            "value": PROVINCIE_LABEL,
            "label": "Hele provincie Utrecht",
        })
    return options


def normalize_gebiedsniveau(raw: str | None) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "algemeen", "provincie", "provinciaal"}:
        return ""
    for canonical, pattern in _GEBIED_PATTERNS:
        if pattern.search(s):
            return canonical
    return s


def display_gebiedsniveau(raw: str | None) -> str:
    g = normalize_gebiedsniveau(raw)
    if not g:
        return "provincie Utrecht (algemeen)"
    if g == "Montfoort Oudewater":
        return "Montfoort-Oudewater"
    return g


def extract_gebiedsniveau(text: str) -> str | None:
    if not text.strip():
        return None
    for canonical, pattern in _GEBIED_PATTERNS:
        if pattern.search(text):
            return canonical
    for pattern in _PROVINCIE_PATTERNS:
        if pattern.search(text):
            return PROVINCIE_LABEL
    return None


def resolve_gebiedsniveau(
    question: str,
    chat_history: list[list[str]],
    explicit: str | None = None,
) -> str | None:
    if explicit:
        norm = normalize_gebiedsniveau(explicit)
        return PROVINCIE_LABEL if not norm else norm

    found = extract_gebiedsniveau(question)
    if found:
        return found

    for turn in reversed(chat_history):
        if len(turn) != 2:
            continue
        for part in turn:
            found = extract_gebiedsniveau(part)
            if found:
                return found
    return None


def hit_gebiedsniveau(metadata: dict) -> str:
    return normalize_gebiedsniveau(metadata.get("gebiedsniveau"))


def hits_gebiedsniveaus(hits) -> set[str]:
    return {g for g in (hit_gebiedsniveau(h.metadata) for h in hits) if g}


def filter_hits_for_gebied(hits, gebied: str | None, *, k: int | None = None):
    if not gebied or gebied == PROVINCIE_LABEL:
        return hits[:k] if k else hits

    target = normalize_gebiedsniveau(gebied)
    limit = k if k is not None else len(hits)
    result = []
    for h in hits:
        g = hit_gebiedsniveau(h.metadata)
        if not g or g == target:
            result.append(h)
        if len(result) >= limit:
            break
    return result
