from __future__ import annotations

import sys
import threading

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from rag.config import (
    azure_chat_settings,
    azure_openai_classic_resource_url,
    azure_openai_force_v1_inference,
    azure_openai_inference_v1_base_url,
    azure_openai_uses_inference_v1_url,
    chat_provider,
    hf_llm_device,
    hf_llm_max_new_tokens,
    hf_llm_model,
    hf_llm_token,
    ollama_base_url,
    ollama_chat_model,
)

_hf_llm_cache: dict = {}
_hf_llm_load_lock = threading.Lock()


def _get_hf_load_lock() -> threading.Lock:
    return _hf_llm_load_lock


def _get_hf_llm_pipeline(temperature: float) -> "BaseChatModel":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

    model_id = hf_llm_model()
    cache_key = model_id

    if cache_key not in _hf_llm_cache:
        with _get_hf_load_lock():
            if cache_key not in _hf_llm_cache:
                token = hf_llm_token() or None
                device_arg = hf_llm_device()
                max_new = hf_llm_max_new_tokens()

                print(
                    f"HuggingFace: model laden '{model_id}' op device='{device_arg}' …",
                    file=sys.stderr,
                    flush=True,
                )

                tok = AutoTokenizer.from_pretrained(model_id, token=token)
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token

                dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    device_map=device_arg,
                    token=token,
                )
                model.eval()

                pipe = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tok,
                    max_new_tokens=max_new,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=0.9 if temperature > 0 else None,
                    return_full_text=False,
                )
                pipe_llm = HuggingFacePipeline(pipeline=pipe)
                _hf_llm_cache[cache_key] = pipe_llm
                print("HuggingFace: model geladen. ✓", file=sys.stderr, flush=True)

    pipe_llm = _hf_llm_cache[cache_key]

    return ChatHuggingFace(llm=pipe_llm)


def get_langchain_llm(
    *,
    temperature: float = 0.0,
    seed: int | None = 0,
) -> BaseChatModel:
    prov = chat_provider()

    if prov == "huggingface":
        return _get_hf_llm_pipeline(temperature)

    if prov == "ollama":
        from langchain_ollama import ChatOllama
        model = ollama_chat_model()
        base_url = ollama_base_url()
        print(
            f"Ollama chat: {base_url}; model={model!r}",
            file=sys.stderr,
            flush=True,
        )
        # keep_alive=-1: model blijft permanent in RAM (voorkomt evictie na 5 min)
        return ChatOllama(model=model, base_url=base_url, temperature=temperature, keep_alive=-1)

    if prov == "azure":
        s = azure_chat_settings()
        uses_v1 = (
            azure_openai_uses_inference_v1_url(s["endpoint"])
            or azure_openai_force_v1_inference()
        )
        azure_seed: dict[str, int] = {} if seed is None else {"seed": seed}
        if uses_v1:
            host_only = azure_openai_classic_resource_url(s["endpoint"])
            base_url = azure_openai_inference_v1_base_url(host_only)
            print(
                f"Azure chat (v1-inference): {base_url}; deployment={s['chat_deployment']!r}",
                file=sys.stderr,
                flush=True,
            )
            return ChatOpenAI(
                api_key=s["api_key"],
                base_url=base_url,
                model=s["chat_deployment"],
                temperature=temperature,
                **azure_seed,
            )
        else:
            base_url = azure_openai_classic_resource_url(s["endpoint"])
            print(
                f"Azure chat (klassiek): {base_url}; deployment={s['chat_deployment']!r}",
                file=sys.stderr,
                flush=True,
            )
            return AzureChatOpenAI(
                azure_endpoint=base_url,
                api_key=s["api_key"],
                api_version=s["api_version"],
                azure_deployment=s["chat_deployment"],
                temperature=temperature,
                **azure_seed,
            )

    raise ValueError(
        f"chat_provider={prov!r} heeft geen LangChain BaseChatModel."
    )


def _dicts_to_lc_messages(messages: list[dict[str, str]]) -> list:
    role_map = {
        "system": SystemMessage,
        "user": HumanMessage,
        "assistant": AIMessage,
    }
    return [
        role_map.get(m.get("role", "user"), HumanMessage)(content=m.get("content", ""))
        for m in messages
    ]


def chat_complete(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    seed: int | None = 0,
    max_new_tokens: int | None = None,
    response_format: dict | None = None,
) -> str:
    llm: BaseChatModel = get_langchain_llm(temperature=temperature, seed=seed)
    if response_format is not None:
        llm = llm.bind(response_format=response_format)  

    lc_messages = _dicts_to_lc_messages(messages)
    result = llm.invoke(lc_messages)
    return (result.content or "").strip() 
