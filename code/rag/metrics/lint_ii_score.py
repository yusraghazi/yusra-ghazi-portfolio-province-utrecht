from __future__ import annotations

from typing import Any

LINT_II_REPO = "https://github.com/vanboefer/lint_ii"
UU_NIVEAU_URL = "https://lint.hum.uu.nl/uitleg/moeilijkheidsniveaus"

NIVEAU_NAAR_SCOREBAND: dict[int, str] = {
    1: "[0, 34)",
    2: "[34, 46)",
    3: "[46, 58)",
    4: "[58, 100]",
}

# Doel voor chat en generator-evals (iter3–5, holdout): B1 ≈ LiNT-II niveau 2.
LINT_II_TARGET_NIVEAU = 2
LINT_II_TARGET_SCOREBAND = NIVEAU_NAAR_SCOREBAND[LINT_II_TARGET_NIVEAU]

LINT_II_WRITING_INSTRUCTIONS = f"""Taalniveau — LiNT-II moeilijkheidsniveau {LINT_II_TARGET_NIVEAU} (B1):
Schrijf begrijpelijk Nederlands op B1-niveau, passend bij LiNT-II niveau {LINT_II_TARGET_NIVEAU}.
Streef naar een LiNT-II-score in de officiële scoreband voor niveau {LINT_II_TARGET_NIVEAU}: {LINT_II_TARGET_SCOREBAND}.
- Gebruik gewone, alledaagse woorden; vermijd vakjargon en ambtelijk taalgebruik.
- Korte zinnen (maximaal 15 woorden), één gedachte per zin.
- Schrijf actief waar mogelijk.
- Leg afkortingen uit als u ze gebruikt.
Splits lange zinnen op, maar laat geen relevante informatie weg."""


def _opt_float(x: float | None) -> float | None:
    if x is None:
        return None
    return float(x)


def _run_lint_ii(tekst: str) -> dict[str, Any]:
    try:
        from lint_ii import ReadabilityAnalysis
    except ImportError as e:
        raise RuntimeError(
            "Pakket lint_ii ontbreekt. Installeer (Python 3.11.x): "
            f"pip install lint_ii && python -m spacy download nl_core_news_lg — zie {LINT_II_REPO}"
        ) from e

    analysis = ReadabilityAnalysis.from_text(tekst)
    raw_level = analysis.lint.level
    raw_score = analysis.lint.score
    # lint_ii geeft None terug voor teksten die te kort zijn voor analyse
    if raw_level is None or raw_score is None:
        return {
            "bron": "lint_ii",
            "repository": LINT_II_REPO,
            "uu_moeilijkheidsniveaus": UU_NIVEAU_URL,
            "lint_score": None,
            "moeilijkheidsniveau": None,
            "scoreband": None,
            "is_moeilijkheidsniveau_2": False,
            "mean_log_word_frequency": None,
            "mean_max_sdl": None,
            "mean_content_words_per_clause": None,
            "proportion_concrete_nouns": None,
            "opmerking": "Tekst te kort of geen zinnen gevonden; geen LiNT-II-analyse mogelijk.",
        }
    level = int(raw_level)
    score = float(raw_score)
    return {
        "bron": "lint_ii",
        "repository": LINT_II_REPO,
        "uu_moeilijkheidsniveaus": UU_NIVEAU_URL,
        "lint_score": score,
        "moeilijkheidsniveau": level,
        "scoreband": NIVEAU_NAAR_SCOREBAND.get(level),
        "is_moeilijkheidsniveau_2": level == 2,
        # Vier invoeren van de LiNT-II-formule (zie ReadabilityAnalysis in lint_ii)
        "mean_log_word_frequency": _opt_float(analysis.mean_log_word_frequency),
        "mean_max_sdl": _opt_float(analysis.mean_max_sdl),
        "mean_content_words_per_clause": _opt_float(analysis.mean_content_words_per_clause),
        "proportion_concrete_nouns": _opt_float(analysis.proportion_of_concrete_nouns),
    }


def score_lint_ii(tekst: str, *, active: bool = True) -> dict[str, Any] | None:
    if not active:
        return None

    trimmed = (tekst or "").strip()
    if not trimmed:
        return {
            "bron": "lint_ii",
            "repository": LINT_II_REPO,
            "uu_moeilijkheidsniveaus": UU_NIVEAU_URL,
            "lint_score": None,
            "moeilijkheidsniveau": None,
            "scoreband": None,
            "is_moeilijkheidsniveau_2": False,
            "mean_log_word_frequency": None,
            "mean_max_sdl": None,
            "mean_content_words_per_clause": None,
            "proportion_concrete_nouns": None,
            "opmerking": "Leeg antwoord; geen analyse.",
        }

    return _run_lint_ii(trimmed)


# Vier formulekenmerken (UU LiNT-II uitleg); richting voor B1-toegankelijkheid.
LINT_FORMULA_FEATURES: tuple[dict[str, str], ...] = (
    {
        "key": "mean_log_word_frequency",
        "kolom": "woordfrequentie_log",
        "label_nl": "Woordfrequentie (log)",
        "uitleg": "Hoe bekender de woorden, hoe beter.",
        "richting": "hoger_beter",
    },
    {
        "key": "mean_content_words_per_clause",
        "kolom": "inhoudswoorden_per_bijzin",
        "label_nl": "Inhoudswoorden per bijzin",
        "uitleg": "Hoge informatiedichtheid maakt de tekst lastiger.",
        "richting": "lager_beter",
    },
    {
        "key": "proportion_concrete_nouns",
        "kolom": "concrete_zelfstandige_naamwoorden",
        "label_nl": "Concrete zelfstandige naamwoorden",
        "uitleg": "Hoe meer concrete znw, hoe beter.",
        "richting": "hoger_beter",
    },
    {
        "key": "mean_max_sdl",
        "kolom": "sdl",
        "label_nl": "SDL (afstand gerelateerde woorden)",
        "uitleg": "Kortere afstand tussen samenhangende woorden is beter.",
        "richting": "lager_beter",
    },
)

LINT_CSV_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"gen_{meta['kolom']}" for meta in LINT_FORMULA_FEATURES
) + tuple(
    f"ref_{meta['kolom']}" for meta in LINT_FORMULA_FEATURES
)

# Richtwaarden voor B1 (geen gelabelde B1-corpus; empirisch uit B1-band in iter3-eval).
LINT_B1_FEATURE_TARGETS: dict[str, float] = {
    "mean_log_word_frequency": 4.2,
    "mean_content_words_per_clause": 4.75,
    "proportion_concrete_nouns": 0.45,
    "mean_max_sdl": 5.0,
}

LINT_COMPILE_FEATURE_HINTS = """LiNT-II formule — stuur hier expliciet op bij het herschrijven:
- Woordfrequentie: gebruik bekende, alledaagse woorden; vermijd ambtelijk jargon.
- Inhoudswoorden per bijzin: weinig informatie per zin; korte zinnen (max. ~15 woorden).
- Concrete zelfstandige naamwoorden: kies concrete woorden boven abstracte begrippen.
- SDL: houd samenhangende woorden bij elkaar; splits lange, ingewikkelde zinnen op.

De bronfragmenten zijn formeel geschreven. Jouw antwoord moet dezelfde inhoud geven in begrijpelijk B1-Nederlands."""


def lint_feature_columns(lint: dict[str, Any] | None, *, prefix: str) -> dict[str, float | int | str | None]:
    out: dict[str, float | int | str | None] = {
        f"{prefix}_lint_score": None,
        f"{prefix}_lint_niveau": None,
        f"{prefix}_lint_band": None,
    }
    for meta in LINT_FORMULA_FEATURES:
        out[f"{prefix}_{meta['kolom']}"] = None

    if not lint:
        return out

    out[f"{prefix}_lint_score"] = _opt_float(lint.get("lint_score"))
    out[f"{prefix}_lint_niveau"] = lint.get("moeilijkheidsniveau")
    out[f"{prefix}_lint_band"] = lint.get("scoreband")
    for meta in LINT_FORMULA_FEATURES:
        val = lint.get(meta["key"])
        out[f"{prefix}_{meta['kolom']}"] = _opt_float(val) if val is not None else None
    return out


def _feature_worse_than(
    gen_val: float | None,
    ref_val: float | None,
    *,
    hoger_beter: bool,
    margin: float,
) -> bool:
    if gen_val is None or ref_val is None:
        return False
    if hoger_beter:
        return gen_val < ref_val - margin
    return gen_val > ref_val + margin


def diagnose_lint_b1_absolute(gen: dict[str, Any] | None) -> list[str]:
    if not gen or gen.get("lint_score") is None:
        return ["Geen LiNT-II-analyse (tekst te kort of leeg)."]

    issues: list[str] = []
    score = gen.get("lint_score")
    level = gen.get("moeilijkheidsniveau")

    if score is not None:
        if float(score) > 46:
            issues.append("LiNT-score boven B1-band [34,46) — tekst te moeilijk")
        elif float(score) < 34:
            issues.append("LiNT-score onder B1-band — zeer eenvoudige formulering")

    if level is not None and int(level) > LINT_II_TARGET_NIVEAU:
        issues.append(
            f"Moeilijkheidsniveau {level} (streef B1 = niveau {LINT_II_TARGET_NIVEAU})"
        )

    margins = {
        "mean_log_word_frequency": 0.03,
        "mean_content_words_per_clause": 0.15,
        "proportion_concrete_nouns": 0.03,
        "mean_max_sdl": 0.3,
    }
    for meta in LINT_FORMULA_FEATURES:
        key = meta["key"]
        target = LINT_B1_FEATURE_TARGETS.get(key)
        if target is None:
            continue
        hoger = meta["richting"] == "hoger_beter"
        gen_v = _opt_float(gen.get(key))
        if _feature_worse_than(
            gen_v, target, hoger_beter=hoger, margin=margins[key]
        ):
            if hoger:
                issues.append(
                    f"{meta['label_nl']}: te laag voor B1 — {meta['uitleg']}"
                )
            else:
                issues.append(
                    f"{meta['label_nl']}: te hoog voor B1 — {meta['uitleg']}"
                )

    if not issues:
        issues.append("Geen duidelijke LiNT-problemen t.o.v. B1-band en kenmerk-richtwaarden.")
    return issues


def diagnose_lint_readability(
    gen: dict[str, Any] | None,
    ref: dict[str, Any] | None = None,
) -> list[str]:
    if not gen or gen.get("lint_score") is None:
        return ["Geen LiNT-II-analyse (tekst te kort of leeg)."]

    issues: list[str] = []
    score = gen.get("lint_score")
    level = gen.get("moeilijkheidsniveau")

    if score is not None:
        if float(score) > 46:
            issues.append("LiNT-score boven B1-band [34,46) — tekst te moeilijk")
        elif float(score) < 34:
            issues.append("LiNT-score onder B1-band — zeer eenvoudige formulering")

    if level is not None and int(level) > LINT_II_TARGET_NIVEAU:
        issues.append(f"Moeilijkheidsniveau {level} (streef B1 = niveau {LINT_II_TARGET_NIVEAU})")

    compare_ref = ref if ref and ref.get("lint_score") is not None else None
    margins = {
        "mean_log_word_frequency": 0.03,
        "mean_content_words_per_clause": 0.15,
        "proportion_concrete_nouns": 0.03,
        "mean_max_sdl": 0.3,
    }
    for meta in LINT_FORMULA_FEATURES:
        key = meta["key"]
        hoger = meta["richting"] == "hoger_beter"
        gen_v = _opt_float(gen.get(key))
        ref_v = _opt_float(compare_ref.get(key)) if compare_ref else None
        if compare_ref and _feature_worse_than(
            gen_v, ref_v, hoger_beter=hoger, margin=margins[key]
        ):
            if hoger:
                issues.append(f"{meta['label_nl']}: lager dan KB-referentie — {meta['uitleg']}")
            else:
                issues.append(f"{meta['label_nl']}: hoger dan KB-referentie — {meta['uitleg']}")

    if not issues:
        issues.append("Geen duidelijke LiNT-problemen t.o.v. B1-band en referentie.")
    return issues


def build_lint_diagnostics_row(
    *,
    row_index: int,
    source_idx: int | None,
    question: str,
    generated_answer: str,
    reference_answer: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gen_lint = score_lint_ii(generated_answer, active=True)
    ref_lint = score_lint_ii(reference_answer, active=True) if reference_answer.strip() else None
    issues = diagnose_lint_readability(gen_lint, ref_lint)

    row: dict[str, Any] = {
        "row_index": row_index,
        "source_idx": source_idx,
        "question": question,
        "lint_diagnose": "; ".join(issues),
        "gen_in_b1_band": (
            gen_lint is not None
            and gen_lint.get("lint_score") is not None
            and 34 <= float(gen_lint["lint_score"]) < 46
        ),
    }
    row.update(lint_feature_columns(gen_lint, prefix="gen"))
    row.update(lint_feature_columns(ref_lint, prefix="ref"))
    if extra:
        row.update(extra)
    return row


def _join_word_freq_pairs(pairs: list[tuple[str, float]], *, max_items: int = 10) -> str:
    parts: list[str] = []
    for word, freq in pairs[:max_items]:
        parts.append(f"{word} ({freq:.2f})")
    return "; ".join(parts)


def _join_words(words: list[str], *, max_items: int = 20) -> str:
    return "; ".join(words[:max_items])


def lint_evaluation_breakdown(
    text: str,
    *,
    text_kind: str,
    row_index: int,
    source_idx: int | None,
    question: str,
    least_frequent_n: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    trimmed = (text or "").strip()
    if not trimmed:
        return [], []

    try:
        from lint_ii import ReadabilityAnalysis
    except ImportError as e:
        raise RuntimeError(
            "Pakket lint_ii ontbreekt. Installeer (Python 3.11.x): "
            f"pip install lint_ii && python -m spacy download nl_core_news_lg — zie {LINT_II_REPO}"
        ) from e

    analysis = ReadabilityAnalysis.from_text(trimmed)
    sentence_rows: list[dict[str, Any]] = []
    word_rows: list[dict[str, Any]] = []

    for sentence_idx, sent in enumerate(analysis.sentences):
        detail = sent.get_detailed_analysis(n=least_frequent_n)
        least = detail.get("top_n_least_freq_words") or []
        sentence_rows.append({
            "row_index": row_index,
            "source_idx": source_idx,
            "text_kind": text_kind,
            "question": question,
            "sentence_idx": sentence_idx,
            "sentence_text": detail.get("text") or sent.text,
            "lint_score": _opt_float(detail.get("score")),
            "lint_niveau": detail.get("level"),
            "sent_length": detail.get("sent_length"),
            "max_sdl": detail.get("max_sdl"),
            "content_words_per_clause": _opt_float(detail.get("content_words_per_clause")),
            "mean_log_word_frequency": _opt_float(detail.get("mean_log_word_frequency")),
            "proportion_concrete_nouns": _opt_float(detail.get("proportion_concrete_nouns")),
            "n_subordinate_clauses": detail.get("n_subordinate_clauses"),
            "least_frequent_words": _join_word_freq_pairs(least),
            "concrete_nouns": _join_words(detail.get("concrete_nouns") or []),
            "abstract_nouns": _join_words(detail.get("abstract_nouns") or []),
            "content_words": _join_words(detail.get("content_words") or []),
            "passive_constructions": _join_words(detail.get("passives") or [], max_items=5),
        })

        for token_idx, wf in enumerate(sent.word_features):
            if wf.is_punctuation:
                continue
            sem = wf.super_sem_type.value if wf.super_sem_type is not None else ""
            word_rows.append({
                "row_index": row_index,
                "source_idx": source_idx,
                "text_kind": text_kind,
                "question": question,
                "sentence_idx": sentence_idx,
                "token_idx": token_idx,
                "word": wf.text,
                "pos": wf.token.pos_,
                "tag": wf.token.tag_,
                "word_frequency": _opt_float(wf.word_frequency),
                "dep_length": wf.dep_length if wf.dep_length > 0 else None,
                "noun_type": sem,
                "is_content_word": wf.is_content_word,
                "is_noun": wf.is_noun,
                "sentence_text": sent.text,
            })

    return sentence_rows, word_rows


def format_lint_ii_block(lint: dict[str, Any] | None) -> str:
    if lint is None:
        return ""
    score = lint.get("lint_score")
    level = lint.get("moeilijkheidsniveau")
    if score is not None and level is not None:
        parts = [
            f"\n\n--- LiNT-II (lint_ii) ---",
            f"Score: {score:.2f} | Moeilijkheidsniveau: {level} | band: {lint.get('scoreband', '?')}",
        ]
        mlf = lint.get("mean_log_word_frequency")
        sdl = lint.get("mean_max_sdl")
        cw = lint.get("mean_content_words_per_clause")
        pc = lint.get("proportion_concrete_nouns")
        if any(x is not None for x in (mlf, sdl, cw, pc)):
            fk = []
            if mlf is not None:
                fk.append(f"log-freq {mlf:.2f}")
            if sdl is not None:
                fk.append(f"SDL {sdl:.2f}")
            if cw is not None:
                fk.append(f"inh.woorden/bijzin {cw:.2f}")
            if pc is not None:
                fk.append(f"concr.znw {pc:.2f}")
            parts.append("Formulekenmerken: " + ", ".join(fk))
        return "\n".join(parts)
    return f"\n\n--- LiNT-II ---\n{lint.get('opmerking', 'Geen score.')}\n"
