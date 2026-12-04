"""Iteratie 3: antwoorden genereren op de question-only dense-index (n=66)."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import time
import traceback
from pathlib import Path
from typing import Any

import rag.config  
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import AzureOpenAI, OpenAI

from rag.config import (
    ROOT,
    VALIDATION_CSV,
    azure_chat_settings,
    azure_openai_classic_resource_url,
    azure_openai_force_v1_inference,
    azure_openai_inference_v1_base_url,
    azure_openai_uses_inference_v1_url,
    azure_search_settings,
    hf_llm_device,
    hf_llm_max_new_tokens,
    hf_llm_model,
    hf_llm_token,
)
from rag.core.answer import (
    SYSTEM_PROMPT,
    _USER_TEMPLATE,
    build_question_for_prompt,
    hits_to_context,
    is_unknown_answer,
)
from rag.core.retrieve import Hit
from rag.iter3.common import (
    AZURE_INDEX_NAME,
    EXPECTED_ROWS,
    LOGS_DIR,
    OUTPUT_DIR,
    PROGRESS_DIR,
    RUN_DIR,
    SEED,
    TEMPERATURE,
    TOP_K,
    VECTOR_FIELD,
    Iter3Run,
    append_jsonl_durable,
    atomic_write_json,
    base_input_paths,
    hash_files,
    input_vector_path,
    load_jsonl,
    load_progress_by_index,
    select_runs,
    sha256_file,
    sha256_text,
    utc_now,
)

SELECT_FIELDS = [
    "id",
    "source_idx",
    "vraag",
    "antwoord",
    "content",
    "onderwerp",
    "subcategorie",
    "jaartal",
    "gebiedsniveau",
    "link_1",
    "link_2",
    "link_3",
]


def _load_validation() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with VALIDATION_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(dict(row))
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Validatieset heeft {len(rows)} rijen; verwacht {EXPECTED_ROWS}"
        )
    return rows


def _load_vectors(query_type: str) -> list[dict[str, Any]]:
    path = input_vector_path(query_type)
    rows = load_jsonl(path)
    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{path} heeft {len(rows)} vectoren; verwacht {EXPECTED_ROWS}"
        )
    return rows


def _query_text(validation_row: dict[str, Any], query_type: str) -> str:
    column = "Vraag" if query_type == "exact" else "Vraag_parafrase"
    value = (validation_row.get(column) or "").strip()
    if not value:
        raise ValueError(f"Lege query in kolom {column}")
    return value


class DenseRetriever:
    def __init__(self) -> None:
        settings = azure_search_settings()
        self.client = SearchClient(
            endpoint=settings["endpoint"],
            index_name=AZURE_INDEX_NAME,
            credential=AzureKeyCredential(settings["api_key"]),
        )
        if self.client.get_document_count() <= 0:
            raise RuntimeError(f"Azure-index is leeg: {AZURE_INDEX_NAME}")

    def retrieve(self, vector: list[float]) -> tuple[list[Hit], list[dict]]:
        if len(vector) != 1536:
            raise ValueError(
                f"Queryvector heeft dimensie {len(vector)}; verwacht 1536"
            )
        query = VectorizedQuery(
            vector=vector,
            k_nearest_neighbors=TOP_K,
            fields=VECTOR_FIELD,
        )
        raw = [
            dict(result)
            for result in self.client.search(
                search_text=None,
                vector_queries=[query],
                top=TOP_K,
                select=SELECT_FIELDS,
            )
        ]
        hits: list[Hit] = []
        records: list[dict] = []
        for result in raw:
            source_idx = int(result["source_idx"])
            score = float(result.get("@search.score") or 0.0)
            metadata = {
                "source_idx": source_idx,
                "vraag": result.get("vraag", ""),
                "antwoord": result.get("antwoord", ""),
                "onderwerp": result.get("onderwerp", ""),
                "subcategorie": result.get("subcategorie", ""),
                "jaartal": result.get("jaartal", ""),
                "gebiedsniveau": result.get("gebiedsniveau", ""),
                "link_1": result.get("link_1", ""),
                "link_2": result.get("link_2", ""),
                "link_3": result.get("link_3", ""),
            }
            hits.append(Hit(id=source_idx, score=score, metadata=metadata))
            records.append(
                {
                    "id": str(result.get("id", "")),
                    "source_idx": source_idx,
                    "score": score,
                    "vraag": result.get("vraag", ""),
                    "antwoord": result.get("antwoord", ""),
                }
            )
        return hits, records


class GPT4oGenerator:
    generator_name = "gpt4o"

    def __init__(self) -> None:
        settings = azure_chat_settings()
        self.settings = settings
        self.deployment = settings["chat_deployment"]
        uses_v1 = (
            azure_openai_uses_inference_v1_url(settings["endpoint"])
            or azure_openai_force_v1_inference()
        )
        if uses_v1:
            host = azure_openai_classic_resource_url(settings["endpoint"])
            self.client: AzureOpenAI | OpenAI = OpenAI(
                api_key=settings["api_key"],
                base_url=azure_openai_inference_v1_base_url(host),
            )
        else:
            self.client = AzureOpenAI(
                azure_endpoint=azure_openai_classic_resource_url(
                    settings["endpoint"]
                ),
                api_key=settings["api_key"],
                api_version=settings["api_version"],
            )
        self.observed_models: set[str] = set()
        self.system_fingerprints: set[str] = set()

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages, 
            temperature=TEMPERATURE,
            seed=SEED,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise ValueError("GPT-4o returned an empty answer")
        usage = response.usage
        if usage is None:
            raise ValueError("GPT-4o response has no token usage metadata")
        if usage.prompt_tokens is None or usage.completion_tokens is None:
            raise ValueError("GPT-4o token usage is incomplete")
        if response.model:
            self.observed_models.add(response.model)
        if response.system_fingerprint:
            self.system_fingerprints.add(response.system_fingerprint)
        return {
            "answer": answer,
            "generator_latency_ms": latency_ms,
            "input_tokens": int(usage.prompt_tokens),
            "output_tokens": int(usage.completion_tokens),
            "model_reported": response.model,
            "system_fingerprint": response.system_fingerprint,
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": "azure_openai",
            "deployment": self.deployment,
            "api_version": self.settings["api_version"],
            "observed_models": sorted(self.observed_models),
            "system_fingerprints": sorted(self.system_fingerprints),
            "runs_at": "Azure OpenAI remote API",
        }


class LlamaGenerator:
    generator_name = "llama"

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_id = hf_llm_model()
        self.device_map = hf_llm_device()
        self.max_new_tokens = hf_llm_max_new_tokens()
        token = hf_llm_token() or None
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            token=token,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            device_map=self.device_map,
            token=token,
        )
        self.model.eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def _input_device(self) -> Any:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return "cuda"

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        torch = self.torch
        random.seed(SEED)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self._input_device())
        if hasattr(encoded, "keys") and "input_ids" in encoded:
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
        else:
            input_ids = encoded
            attention_mask = torch.ones_like(input_ids)
        input_tokens = int(input_ids.shape[-1])
        started = time.perf_counter()
        with torch.no_grad():
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        latency_ms = int((time.perf_counter() - started) * 1000)
        new_tokens = generated[0, input_tokens:]
        output_tokens = int(new_tokens.shape[-1])
        answer = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()
        if not answer:
            raise ValueError("Llama returned an empty answer")
        return {
            "answer": answer,
            "generator_latency_ms": latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model_reported": self.model_id,
            "system_fingerprint": None,
        }

    def render_prompt(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "provider": "huggingface_transformers",
            "model": self.model_id,
            "revision": self.revision,
            "device_map": self.device_map,
            "max_new_tokens": self.max_new_tokens,
            "runs_at": "evaluation server GPU via transformers",
        }

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def _render_generic_prompt(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f"### {message['role'].upper()}\n{message['content']}"
        for message in messages
    )


def _prompt_payload(
    *,
    question: str,
    hits: list[Hit],
    generator: GPT4oGenerator | LlamaGenerator,
) -> tuple[list[dict[str, str]], dict[str, Any], list[str]]:
    context = hits_to_context(hits, question=question)
    prompt_question = build_question_for_prompt(question, hits)
    user_prompt = _USER_TEMPLATE.format(
        context=context,
        question=prompt_question,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    rendered = (
        generator.render_prompt(messages)
        if isinstance(generator, LlamaGenerator)
        else _render_generic_prompt(messages)
    )
    contexts = [
        (
            f"Vraag: {hit.metadata.get('vraag', '')}\n"
            f"Antwoord: {hit.metadata.get('antwoord', '')}"
        )
        for hit in hits
    ]
    return (
        messages,
        {
            "messages": messages,
            "rendered_text": rendered,
            "prompt_question": prompt_question,
        },
        contexts,
    )


def _code_paths() -> list[Path]:
    candidates = [
        Path(__file__),
        ROOT / "rag" / "iter3" / "common.py",
        ROOT / "rag" / "iter3" / "run_metrics.py",
        ROOT / "rag" / "iter3" / "verify_results.py",
        ROOT / "rag" / "metrics" / "metrics_judge.py",
        ROOT / "rag" / "metrics" / "evaluate.py",
        ROOT / "rag" / "metrics" / "lint_ii_score.py",
        ROOT / "rag" / "core" / "answer.py",
        ROOT / "rag" / "core" / "retrieve.py",
        ROOT / "rag" / "core" / "gebiedsniveau.py",
        ROOT / "rag" / "config.py",
    ]
    return [path for path in candidates if path.is_file()]


def _write_experiment_config(
    *,
    generator_metadata: dict[str, dict[str, Any]] | None = None,
) -> None:
    config_path = RUN_DIR / "experiment_config.json"
    existing: dict[str, Any] = {}
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
    existing_models = (
        existing.get("generation", {}).get("models", {})
        if isinstance(existing.get("generation"), dict)
        else {}
    )
    merged_models = {
        **existing_models,
        **(generator_metadata or {}),
    }
    prompt_templates = {
        "system": SYSTEM_PROMPT,
        "user_template": _USER_TEMPLATE,
    }
    input_paths = base_input_paths()
    config = {
        "experiment": "iter3_generator",
        "created_or_updated_at": utc_now(),
        "output_dir": str(OUTPUT_DIR),
        "validation_n": EXPECTED_ROWS,
        "validation_seed": 0,
        "retrieval": {
            "platform": "azure_ai_search",
            "index_name": AZURE_INDEX_NAME,
            "vector_field": VECTOR_FIELD,
            "strategy": "dense_only",
            "top_k": TOP_K,
            "query_rewriting": False,
            "query_vectors_reused_from_iter2": True,
        },
        "generation": {
            "prompt_variant": "zero_shot",
            "temperature": TEMPERATURE,
            "seed": SEED,
            "run_order": [
                "gpt4o_exact",
                "gpt4o_paraphrase",
                "llama_exact",
                "llama_paraphrase",
            ],
            "models": merged_models,
        },
        "judge": {
            "model": os.environ.get(
                "RAGAS_JUDGE_MODEL", "qwen2.5:32b"
            ),
            "runs_at": "evaluation server via Ollama",
            "base_url": os.environ.get(
                "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
            ),
            "temperature": 0.0,
        },
        "input_sha256": {
            name: sha256_file(path) for name, path in input_paths.items()
        },
        "code_sha256": hash_files(_code_paths()),
        "prompt": {
            "sha256": sha256_text(
                json.dumps(
                    prompt_templates,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            "templates": prompt_templates,
        },
        "durability": {
            "checkpoint_after_every_question": True,
            "resume_by_row_index": True,
            "question_errors_do_not_abort_run": True,
        },
    }
    if "metrics" in existing:
        config["metrics"] = existing["metrics"]
    atomic_write_json(config_path, config)


def _materialize_run(run: Iter3Run, progress: dict[int, dict]) -> dict:
    if len(progress) != EXPECTED_ROWS:
        raise RuntimeError(
            f"{run.stem}: {len(progress)}/{EXPECTED_ROWS} voortgangsrijen"
        )
    rows = [progress[index] for index in range(EXPECTED_ROWS)]
    n_errors = sum(row["status"] == "error" for row in rows)
    successful = [row for row in rows if row["status"] == "ok"]
    summary = {
        "run_id": run.stem,
        "generator": run.generator,
        "query_type": run.query_type,
        "n_questions": len(rows),
        "n_success": len(successful),
        "n_errors": n_errors,
        "retrieval": {
            "index_name": AZURE_INDEX_NAME,
            "strategy": "dense_only",
            "top_k": TOP_K,
            "query_rewriting": False,
        },
        "prompt_variant": "zero_shot",
        "temperature": TEMPERATURE,
        "seed": SEED,
        "hit_rate_at_1": (
            sum(int(row["hit_at_1"]) for row in successful) / len(successful)
            if successful
            else None
        ),
        "hit_rate_at_3": (
            sum(int(row["hit_at_3"]) for row in successful) / len(successful)
            if successful
            else None
        ),
        "fallback_rate": (
            sum(int(row["fallback"]) for row in successful) / len(successful)
            if successful
            else None
        ),
    }
    payload = {
        "summary": summary,
        "rows": rows,
        "notes": {
            "checkpoint_jsonl": str(run.generation_progress),
            "error_log": str(run.generation_errors),
        },
    }
    atomic_write_json(run.output_json, payload)
    return summary


def _run_one(
    *,
    run: Iter3Run,
    validation: list[dict[str, Any]],
    vectors: list[dict[str, Any]],
    retriever: DenseRetriever,
    generator: GPT4oGenerator | LlamaGenerator,
) -> dict:
    if run.output_json.is_file():
        existing = json.loads(run.output_json.read_text(encoding="utf-8"))
        if len(existing.get("rows", [])) != EXPECTED_ROWS:
            raise RuntimeError(
                f"Bestaande finale output is onvolledig: {run.output_json}"
            )
        return dict(existing["summary"])

    progress = load_progress_by_index(run.generation_progress)
    for row_index, (validation_row, vector_row) in enumerate(
        zip(validation, vectors, strict=True)
    ):
        if row_index in progress:
            continue
        started_at = utc_now()
        question = ""
        try:
            question = _query_text(validation_row, run.query_type)
            source_idx = int(validation_row["source_idx"])
            if int(vector_row["row_index"]) != row_index:
                raise ValueError("Vector row_index komt niet overeen")
            if int(vector_row["source_idx"]) != source_idx:
                raise ValueError("Vector source_idx komt niet overeen")
            if vector_row["original_text"].strip() != question:
                raise ValueError("Vectortekst komt niet overeen met query")

            hits, retrieved = retriever.retrieve(
                vector_row["original_vector"]
            )
            if len(hits) != TOP_K:
                raise ValueError(
                    f"Retrieval gaf {len(hits)} hits; verwacht {TOP_K}"
                )
            messages, full_prompt, contexts = _prompt_payload(
                question=question,
                hits=hits,
                generator=generator,
            )
            generated = generator.generate(messages)
            answer = generated.pop("answer")
            retrieved_source_idxs = [
                int(hit["source_idx"]) for hit in retrieved
            ]
            row_payload = {
                "status": "ok",
                "run_id": run.stem,
                "row_index": row_index,
                "query_type": run.query_type,
                "generator": run.generator,
                "question": question,
                "reference_answer": (
                    validation_row.get("Antwoord") or ""
                ).strip(),
                "source_idx": source_idx,
                "retrieved_records": retrieved,
                "retrieved_ids": [hit["id"] for hit in retrieved],
                "retrieved_source_idxs": retrieved_source_idxs,
                "contexts": contexts,
                "hit_at_1": source_idx in retrieved_source_idxs[:1],
                "hit_at_3": source_idx in retrieved_source_idxs[:3],
                "full_prompt": full_prompt,
                "generated_answer": answer,
                **generated,
                "temperature": TEMPERATURE,
                "seed": SEED,
                "fallback": is_unknown_answer(answer),
                "started_at": started_at,
                "completed_at": utc_now(),
                "error": None,
            }
        except Exception as exc:
            row_payload = {
                "status": "error",
                "run_id": run.stem,
                "row_index": row_index,
                "query_type": run.query_type,
                "generator": run.generator,
                "question": question,
                "source_idx": (
                    int(validation_row["source_idx"])
                    if validation_row.get("source_idx")
                    else None
                ),
                "started_at": started_at,
                "completed_at": utc_now(),
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
            append_jsonl_durable(
                run.generation_errors,
                row_payload,
            )
        append_jsonl_durable(run.generation_progress, row_payload)
        progress[row_index] = row_payload
        print(
            f"[{run.stem}] {len(progress)}/{EXPECTED_ROWS} "
            f"row={row_index} status={row_payload['status']}",
            flush=True,
        )
    return _materialize_run(run, progress)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nieuwe iter3-generatie: question-only dense k=3"
    )
    parser.add_argument(
        "--generator",
        choices=("gpt4o", "llama"),
        default=None,
    )
    parser.add_argument(
        "--query-type",
        choices=("exact", "paraphrase"),
        default=None,
    )
    args = parser.parse_args()

    random.seed(SEED)
    validation = _load_validation()
    selected = select_runs(
        generator=args.generator,
        query_type=args.query_type,
    )
    if not selected:
        raise SystemExit("Geen runs geselecteerd")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    _write_experiment_config()

    retriever = DenseRetriever()
    summaries: list[dict] = []
    generator_metadata: dict[str, dict[str, Any]] = {}
    active_generator: GPT4oGenerator | LlamaGenerator | None = None
    active_name: str | None = None
    try:
        for run in selected:
            if active_name != run.generator:
                if isinstance(active_generator, LlamaGenerator):
                    active_generator.close()
                active_generator = (
                    GPT4oGenerator()
                    if run.generator == "gpt4o"
                    else LlamaGenerator()
                )
                active_name = run.generator
            vectors = _load_vectors(run.query_type)
            summaries.append(
                _run_one(
                    run=run,
                    validation=validation,
                    vectors=vectors,
                    retriever=retriever,
                    generator=active_generator,
                )
            )
            generator_metadata[run.generator] = active_generator.metadata()
            _write_experiment_config(
                generator_metadata=generator_metadata
            )
    finally:
        if isinstance(active_generator, LlamaGenerator):
            active_generator.close()

    atomic_write_json(
        RUN_DIR / "generation_summary.json",
        {
            "completed_at": utc_now(),
            "runs": summaries,
            "n_runs": len(summaries),
            "n_questions_with_errors": sum(
                int(summary["n_errors"]) for summary in summaries
            ),
        },
    )


if __name__ == "__main__":
    main()
