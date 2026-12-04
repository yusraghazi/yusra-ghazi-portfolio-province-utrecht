from __future__ import annotations

import rag.config 

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from rag.core.answer import (
    SYSTEM_PROMPT,
    UNKNOWN_FROM_SOURCES_NL,
    _USER_TEMPLATE,
    build_question_for_prompt,
    hits_to_context,
    is_unknown_answer,
)
from rag.core.gebiedsniveau import (
    CLARIFICATION_MESSAGE,
    assess_gebied_conflict,
    clarification_options,
    display_gebiedsniveau,
    resolve_gebiedsniveau,
    PROVINCIE_LABEL,
)
from rag.chat.source_links import links_from_metadata, merge_reference_links
from rag.metrics.evaluate import (
    _safe_float,
    _summac_conv_grounding,
)
import os

from rag.metrics.lint_ii_score import score_lint_ii


def _ragas_context_precision_only(question: str, answer: str, contexts: list[str]) -> float | None:
    try:
        import warnings
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        from ragas.llms import llm_factory
        from ragas.metrics.collections import ContextPrecision
        from openai import AsyncAzureOpenAI
    except Exception:
        return None
    try:
        client = AsyncAzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        )
        llm = llm_factory(os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"], client=client)
        result = ContextPrecision(llm=llm).score(
            user_input=question, reference=answer, retrieved_contexts=contexts
        )
        return _safe_float(result.value)
    except Exception:
        return None


def _ragas_faithfulness_only(question: str, answer: str, contexts: list[str]) -> float | None:
    try:
        import warnings
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness
        from openai import AsyncAzureOpenAI
    except Exception:
        return None
    try:
        client = AsyncAzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        )
        llm = llm_factory(os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"], client=client)
        result = Faithfulness(llm=llm).score(
            user_input=question, response=answer, retrieved_contexts=contexts
        )
        return _safe_float(result.value)
    except Exception:
        return None
from rag.core.llm import chat_complete, get_langchain_llm
from rag.iter2.question_only_retrieval.build_indices import EmbeddingSession
from rag.iter3.run_generation import DenseRetriever
from rag.iter4.b1_gold_examples import format_b1_gold_one_shot_prefix

_embedder: EmbeddingSession | None = None
_retriever: DenseRetriever | None = None

CONDENSE_FOLLOWUPS = False  # True: vervolgvraag herschrijven tot zelfstandige zoekvraag

app = FastAPI(title="Windenergie RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)

_CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Je krijgt een gesprekgeschiedenis en een vervolgvraag. "
     "Herschrijf de vervolgvraag als een zelfstandige, volledige zoekvraag in het Nederlands "
     "zodat de context van het gesprek erin verwerkt is. "
     "Geef alleen de herschreven vraag terug, niets anders."),
    ("human",
     "Gesprekgeschiedenis:\n{history}\n\nVervolgvraag: {question}\n\nZelfstandige zoekvraag:"),
])


def _holdout_clients() -> tuple[EmbeddingSession, DenseRetriever]:
    global _embedder, _retriever
    if _embedder is None or _retriever is None:
        embedder = EmbeddingSession()
        if "text-embedding-3-small" not in str(embedder.deployment):
            raise RuntimeError(
                "Chat vereist text-embedding-3-small; "
                f"actief: {embedder.deployment}"
            )
        _embedder = embedder
        _retriever = DenseRetriever()
    return _embedder, _retriever


def _retrieve_holdout(question: str):
    embedder, retriever = _holdout_clients()
    vector = embedder.embed([question])[0]
    hits, _records = retriever.retrieve([float(value) for value in vector.tolist()])
    return hits


def _answer_holdout(context: str, question: str) -> str:
    user_prompt = format_b1_gold_one_shot_prefix() + _USER_TEMPLATE.format(
        context=context,
        question=question,
    )
    return chat_complete(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        seed=0,
    )


def _condense_question(question: str, chat_history: list[list[str]]) -> str:
    if not chat_history:
        return question
    history_text = "\n".join(
        f"Gebruiker: {h[0]}\nAssistent: {h[1]}" for h in chat_history if len(h) == 2
    )
    chain = _CONDENSE_PROMPT | get_langchain_llm(temperature=0) | StrOutputParser()
    return chain.invoke({"history": history_text, "question": question}).strip()


class ChatRequest(BaseModel):
    question: str
    chat_history: list[list[str]] = []
    gebiedsniveau: str | None = None


class SourceDocument(BaseModel):
    page_content: str
    metadata: dict


class GebiedOption(BaseModel):
    value: str
    label: str


class ChatResponse(BaseModel):
    answer: str
    source_documents: list[SourceDocument]
    reference_links: list[str] = []
    can_answer: bool
    standalone_question: str = ""
    needs_gebiedsniveau: bool = False
    gebied_options: list[GebiedOption] = []
    pending_question: str = ""


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Lege vraag.")

    standalone = (
        _condense_question(question, req.chat_history)
        if CONDENSE_FOLLOWUPS
        else question
    )
    active_gebied = resolve_gebiedsniveau(
        question,
        req.chat_history,
        explicit=req.gebiedsniveau,
    )

    hits = _retrieve_holdout(standalone)
    gebied_decision = assess_gebied_conflict(
        standalone, hits, active_gebied,
    )
    if gebied_decision.needs_clarification:
        return ChatResponse(
            answer=CLARIFICATION_MESSAGE,
            source_documents=[],
            can_answer=True,
            standalone_question=standalone,
            needs_gebiedsniveau=True,
            gebied_options=[
                GebiedOption(**opt)
                for opt in clarification_options(
                    clarify_gebieden=gebied_decision.clarify_gebieden,
                    include_provincie=gebied_decision.include_provincie_option,
                )
            ],
            pending_question=standalone,
        )

    if not hits:
        return ChatResponse(
            answer=UNKNOWN_FROM_SOURCES_NL,
            source_documents=[],
            can_answer=False,
            standalone_question=standalone,
        )

    context = hits_to_context(hits, question=standalone)
    prompt_question = build_question_for_prompt(
        standalone,
        hits,
        gebiedsniveau=active_gebied,
    )
    answer = _answer_holdout(context, prompt_question).strip()

    per_hit_links: list[list[str]] = []
    source_documents = []
    for i, h in enumerate(hits):
        links = links_from_metadata(h.metadata)
        per_hit_links.append(links)
        source_documents.append(SourceDocument(
            page_content=h.metadata.get("antwoord", ""),
            metadata={
                "source": h.metadata.get("onderwerp") or h.metadata.get("subcategorie") or f"Bron {i+1}",
                "links": links,
                "score": round(h.score, 3),
            },
        ))

    reference_links = merge_reference_links(*per_hit_links)

    can_answer = not is_unknown_answer(answer)
    if not can_answer:
        answer = UNKNOWN_FROM_SOURCES_NL
        source_documents = []
        reference_links = []

    return ChatResponse(
        answer=answer,
        source_documents=source_documents,
        reference_links=reference_links,
        can_answer=can_answer,
        standalone_question=standalone,
    )


class ScoreRequest(BaseModel):
    question: str
    answer: str
    contexts: list[str]


class ScoreResponse(BaseModel):
    lint_score: float | None = None
    lint_level: int | None = None
    lint_is_niveau2: bool | None = None
    lint_band: str | None = None
    lint_log_word_freq: float | None = None
    lint_sdl: float | None = None
    lint_content_words_per_clause: float | None = None
    lint_concrete_nouns: float | None = None
    summac: float | None = None
    ragas_faithfulness: float | None = None
    ragas_context_precision: float | None = None


@app.post("/scores", response_model=ScoreResponse)
def compute_scores(req: ScoreRequest) -> ScoreResponse:
    answer = req.answer.strip()
    if is_unknown_answer(answer):
        return ScoreResponse()

    lint = score_lint_ii(answer)
    lint_score = _safe_float(lint.get("lint_score")) if lint else None
    lint_level = lint.get("moeilijkheidsniveau") if lint else None
    lint_band = lint.get("scoreband") if lint else None
    lint_is_niveau2 = bool(lint.get("is_moeilijkheidsniveau_2")) if lint else None

    summac = _summac_conv_grounding(answer, req.contexts)

    faith = _ragas_faithfulness_only(req.question, answer, req.contexts)

    ctx_prec = _ragas_context_precision_only(req.question, answer, req.contexts)

    return ScoreResponse(
        lint_score=lint_score,
        lint_level=lint_level,
        lint_is_niveau2=lint_is_niveau2,
        lint_band=lint_band,
        lint_log_word_freq=_safe_float(lint.get("mean_log_word_frequency")) if lint else None,
        lint_sdl=_safe_float(lint.get("mean_max_sdl")) if lint else None,
        lint_content_words_per_clause=_safe_float(lint.get("mean_content_words_per_clause")) if lint else None,
        lint_concrete_nouns=_safe_float(lint.get("proportion_concrete_nouns")) if lint else None,
        summac=summac,
        ragas_faithfulness=faith,
        ragas_context_precision=ctx_prec,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
