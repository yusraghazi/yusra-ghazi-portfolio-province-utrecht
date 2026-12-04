"""RAGAS-judge: Qwen 2.5 32B, apart van de generator (geen same-LLM-bias)."""
from __future__ import annotations

import asyncio
import math
import os
import re
import sys
import threading
import traceback
from typing import Any

import numpy as np

_JUDGE_LLM: Any = None
_JUDGE_EMBEDDINGS: Any = None
_JUDGE_LOCK = threading.Lock()
_RAGAS_STUBBED = False


def _ensure_ragas_imports() -> None:
    global _RAGAS_STUBBED
    if _RAGAS_STUBBED:
        return
    if "langchain_community.chat_models.vertexai" not in sys.modules:
        from types import ModuleType as _M

        _stub = _M("langchain_community.chat_models.vertexai")
        _stub.ChatVertexAI = type("ChatVertexAI", (), {})  
        sys.modules["langchain_community.chat_models.vertexai"] = _stub
    _RAGAS_STUBBED = True


def judge_model_name() -> str:
    return os.environ.get("RAGAS_JUDGE_MODEL", "qwen2.5:32b").strip()


def judge_base_url() -> str:
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def judge_embedding_model() -> str:
    return os.environ.get(
        "RAGAS_JUDGE_EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ).strip()


def judge_max_tokens() -> int:
    raw = os.environ.get("RAGAS_JUDGE_MAX_TOKENS", "8192").strip()
    try:
        return max(1024, int(raw))
    except ValueError:
        return 8192


def get_judge_llm() -> Any:
    global _JUDGE_LLM
    with _JUDGE_LOCK:
        if _JUDGE_LLM is not None:
            return _JUDGE_LLM
        _ensure_ragas_imports()
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory

        model = judge_model_name()
        client = AsyncOpenAI(
            base_url=judge_base_url(),
            api_key=os.environ.get("OLLAMA_API_KEY", "ollama"),
        )
        print(
            f"[RAGAS judge] LLM laden: {model} @ {judge_base_url()}",
            file=sys.stderr,
            flush=True,
        )
        max_tokens = judge_max_tokens()
        _JUDGE_LLM = llm_factory(
            model,
            client=client,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        print(
            f"[RAGAS judge] max_tokens={max_tokens}",
            file=sys.stderr,
            flush=True,
        )
        return _JUDGE_LLM


def get_judge_embeddings() -> Any:
    global _JUDGE_EMBEDDINGS
    with _JUDGE_LOCK:
        if _JUDGE_EMBEDDINGS is not None:
            return _JUDGE_EMBEDDINGS
        _ensure_ragas_imports()
        from ragas.embeddings import HuggingFaceEmbeddings

        device = os.environ.get("RAGAS_JUDGE_EMBEDDING_DEVICE", "cpu").strip()
        model = judge_embedding_model()
        print(
            f"[RAGAS judge] Embeddings laden: {model} ({device})",
            file=sys.stderr,
            flush=True,
        )
        _JUDGE_EMBEDDINGS = HuggingFaceEmbeddings(model=model, device=device)
        return _JUDGE_EMBEDDINGS


def compute_ragas_metrics(
    *,
    question: str,
    answer: str,
    contexts: list[str],
    verbose: bool = False,
) -> dict[str, float | None]:
    detailed = compute_ragas_metrics_detailed(
        question=question,
        answer=answer,
        contexts=contexts,
        reference="",
        include_noise_sensitivity=False,
        verbose=verbose,
    )
    return {
        name: outcome.get("score") if outcome.get("status") == "ok" else None
        for name, outcome in detailed.items()
    }


_NL_WORDS = {
    "aan", "als", "bij", "dan", "dat", "de", "die", "dit", "een", "en",
    "er", "het", "hoe", "in", "is", "kan", "met", "naar", "niet", "of",
    "om", "op", "te", "van", "voor", "waar", "wat", "welke", "wordt",
}
_EN_WORDS = {
    "a", "and", "are", "as", "at", "can", "does", "for", "from", "how",
    "in", "is", "of", "on", "the", "to", "what", "when", "where", "which",
    "who", "why", "with",
}


def _question_language(text: str) -> str:
    words = re.findall(r"[A-Za-zÀ-ÿ]+", text.lower())
    nl = sum(word in _NL_WORDS for word in words)
    en = sum(word in _EN_WORDS for word in words)
    if nl == en == 0:
        return "unknown"
    if nl > en:
        return "nl"
    if en > nl:
        return "en"
    return "mixed_or_unknown"


def _metric_value_or_raise(result: Any) -> float:
    if result is None:
        raise ValueError("RAGAS returned no result")
    raw = getattr(result, "value", None)
    if raw is None:
        raise ValueError("RAGAS result.value is missing")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"RAGAS returned non-finite score: {value}")
    return value


def _failure(exc: Exception) -> dict[str, Any]:
    return {
        "status": "error",
        "score": None,
        "details": None,
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        },
    }


def _success(score: float, details: dict[str, Any] | None = None) -> dict[str, Any]:
    if not math.isfinite(float(score)):
        raise ValueError(f"Metric returned non-finite score: {score}")
    return {
        "status": "ok",
        "score": float(score),
        "details": details or {},
        "error": None,
    }


async def _answer_relevancy_detailed(
    *,
    question: str,
    answer: str,
    llm: Any,
    embeddings: Any,
) -> dict[str, Any]:
    from ragas.metrics.collections.answer_relevancy.metric import AnswerRelevancy
    from ragas.metrics.collections.answer_relevancy.util import (
        AnswerRelevanceInput,
        AnswerRelevanceOutput,
    )

    metric = AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=3)
    generated: list[dict[str, Any]] = []
    questions: list[str] = []
    flags: list[int] = []
    for generation_index in range(metric.strictness):
        prompt = metric.prompt.to_string(AnswerRelevanceInput(response=answer))
        result = await llm.agenerate(prompt, AnswerRelevanceOutput)
        generated_question = (result.question or "").strip()
        if not generated_question:
            raise ValueError(
                f"Answer Relevancy generated an empty question at "
                f"index {generation_index}"
            )
        noncommittal = int(result.noncommittal)
        questions.append(generated_question)
        flags.append(noncommittal)
        generated.append(
            {
                "generation_index": generation_index,
                "question": generated_question,
                "language": _question_language(generated_question),
                "language_detector": "stopword_heuristic_v1",
                "noncommittal": noncommittal,
            }
        )

    question_vec = np.asarray(
        await embeddings.aembed_text(question), dtype=np.float64
    ).reshape(1, -1)
    generated_vecs = np.asarray(
        await embeddings.aembed_texts(questions), dtype=np.float64
    ).reshape(len(questions), -1)
    denominator = np.linalg.norm(generated_vecs, axis=1) * np.linalg.norm(
        question_vec, axis=1
    )
    if np.any(denominator == 0):
        raise ValueError("Answer Relevancy encountered a zero-norm embedding")
    similarities = (
        np.dot(generated_vecs, question_vec.T).reshape(-1) / denominator
    )
    all_noncommittal = bool(np.all(flags))
    score = float(similarities.mean() * int(not all_noncommittal))
    for item, similarity in zip(generated, similarities, strict=True):
        item["cosine_similarity"] = float(similarity)
    return _success(
        score,
        {
            "generated_questions": generated,
            "all_noncommittal": all_noncommittal,
            "forced_zero_by_noncommittal": all_noncommittal,
            "strictness": metric.strictness,
        },
    )


async def _noise_sensitivity_detailed(
    *,
    question: str,
    answer: str,
    reference: str,
    contexts: list[str],
    llm: Any,
) -> dict[str, Any]:
    from ragas.metrics.collections import NoiseSensitivity

    metric = NoiseSensitivity(llm=llm, mode="relevant")
    reference_claims = await metric._decompose_answer_into_statements(  # noqa: SLF001
        reference, question
    )
    answer_claims = await metric._decompose_answer_into_statements(  # noqa: SLF001
        answer, question
    )
    if not reference_claims:
        raise ValueError("Noise Sensitivity produced no reference claims")
    if not answer_claims:
        raise ValueError("Noise Sensitivity produced no answer claims")

    reference_by_context: list[list[int]] = []
    answer_by_context: list[list[int]] = []
    for context in contexts:
        reference_by_context.append(
            await metric._evaluate_statement_faithfulness(  # noqa: SLF001
                reference_claims, context
            )
        )
        answer_by_context.append(
            await metric._evaluate_statement_faithfulness(  # noqa: SLF001
                answer_claims, context
            )
        )
    answer_against_reference = (
        await metric._evaluate_statement_faithfulness(  # noqa: SLF001
            answer_claims, reference
        )
    )

    reference_matrix = np.asarray(reference_by_context, dtype=bool).T
    answer_matrix = np.asarray(answer_by_context, dtype=bool).T
    correct = np.asarray(answer_against_reference, dtype=bool)
    context_is_relevant = np.max(reference_matrix, axis=0)
    supported_by_relevant_context = np.max(
        context_is_relevant.reshape(1, -1) & answer_matrix,
        axis=1,
    )
    contributes = supported_by_relevant_context & ~correct
    score = float(np.mean(contributes))

    claim_details = []
    for index, claim in enumerate(answer_claims):
        claim_details.append(
            {
                "claim_index": index,
                "claim": claim,
                "correct": bool(correct[index]),
                "judgment": "juist" if correct[index] else "onjuist",
                "supported_by_context": [
                    bool(value) for value in answer_matrix[index].tolist()
                ],
                "supported_by_relevant_context": bool(
                    supported_by_relevant_context[index]
                ),
                "contributes_to_noise_score": bool(contributes[index]),
            }
        )
    reference_details = [
        {
            "claim_index": index,
            "claim": claim,
            "supported_by_context": [
                bool(value) for value in reference_matrix[index].tolist()
            ],
        }
        for index, claim in enumerate(reference_claims)
    ]
    return _success(
        score,
        {
            "mode": "relevant",
            "answer_claims": claim_details,
            "reference_claims": reference_details,
            "context_is_relevant": [
                bool(value) for value in context_is_relevant.tolist()
            ],
        },
    )


async def _compute_ragas_metrics_detailed_async(
    *,
    question: str,
    answer: str,
    contexts: list[str],
    reference: str,
    include_noise_sensitivity: bool,
    verbose: bool,
) -> dict[str, dict[str, Any]]:
    _ensure_ragas_imports()
    from ragas.metrics.collections import ContextRelevance, Faithfulness

    llm = get_judge_llm()
    out: dict[str, dict[str, Any]] = {}

    async def run_metric(name: str, coroutine: Any) -> None:
        if verbose:
            print(f"    [RAGAS] {name}…", file=sys.stderr, flush=True)
        try:
            result = await coroutine
            if isinstance(result, dict) and "status" in result:
                out[name] = result
            else:
                out[name] = _success(_metric_value_or_raise(result))
        except Exception as exc:
            out[name] = _failure(exc)
        if verbose:
            print(
                f"    [RAGAS] {name}={out[name].get('score')} "
                f"status={out[name]['status']}",
                file=sys.stderr,
                flush=True,
            )

    await run_metric(
        "ragas_faithfulness",
        Faithfulness(llm=llm).ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        ),
    )
    await run_metric(
        "ragas_context_relevance",
        ContextRelevance(llm=llm).ascore(
            user_input=question,
            retrieved_contexts=contexts,
        ),
    )
    await run_metric(
        "ragas_answer_relevancy",
        _answer_relevancy_detailed(
            question=question,
            answer=answer,
            llm=llm,
            embeddings=get_judge_embeddings(),
        ),
    )
    if include_noise_sensitivity:
        await run_metric(
            "ragas_noise_sensitivity_relevant",
            _noise_sensitivity_detailed(
                question=question,
                answer=answer,
                reference=reference,
                contexts=contexts,
                llm=llm,
            ),
        )
    return out


def compute_ragas_metrics_detailed(
    *,
    question: str,
    answer: str,
    contexts: list[str],
    reference: str,
    include_noise_sensitivity: bool = True,
    verbose: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return per-metric scores, details, and explicit failures.

    This function intentionally does not silently convert exceptions or NaN
    values to ``None``. Each metric receives its own outcome so one failure
    never prevents the remaining metrics from being evaluated.
    """
    required = {
        "question": question,
        "answer": answer,
        "contexts": contexts,
    }
    if include_noise_sensitivity:
        required["reference"] = reference
    missing = [name for name, value in required.items() if not value]
    if missing:
        error = ValueError(
            f"Missing required RAGAS input(s): {', '.join(missing)}"
        )
        names = [
            "ragas_faithfulness",
            "ragas_context_relevance",
            "ragas_answer_relevancy",
        ]
        if include_noise_sensitivity:
            names.append("ragas_noise_sensitivity_relevant")
        return {name: _failure(error) for name in names}
    return asyncio.run(
        _compute_ragas_metrics_detailed_async(
            question=question,
            answer=answer,
            contexts=contexts,
            reference=reference,
            include_noise_sensitivity=include_noise_sensitivity,
            verbose=verbose,
        )
    )
