"""Iteratie 5: UWV-leesplank aanroepen"""
from __future__ import annotations

import time
from typing import Any

from rag.config import hf_llm_token, leesplank_model


_PIPE: Any = None


def load_leesplank() -> Any:
    global _PIPE
    if _PIPE is not None:
        return _PIPE

    from transformers import pipeline

    token = hf_llm_token() or None
    model_id = leesplank_model()
    print(f"[Leesplank] laden: {model_id}", flush=True)
    _PIPE = pipeline(
        "text-generation",
        model=model_id,
        torch_dtype="auto",
        device_map="auto",
        token=token,
        trust_remote_code=False,
    )
    print("[Leesplank] klaar", flush=True)
    return _PIPE


def _input_token_count(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
    )
    if hasattr(encoded, "keys") and "input_ids" in encoded:
        return int(encoded["input_ids"].shape[-1])
    return int(encoded.shape[-1])


def simplify_official(text: str) -> dict[str, Any]:
    source = (text or "").strip()
    if not source:
        raise ValueError("Leesplank kreeg een leeg antwoord")

    pipe = load_leesplank()
    tokenizer = pipe.tokenizer
    messages = [{"role": "user", "content": f"Vereenvoudig: {source}"}]
    input_tokens = _input_token_count(tokenizer, messages)
    started = time.perf_counter()
    output = pipe(
        messages,
        max_new_tokens=256,
        return_full_text=False,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    generated = output[0].get("generated_text", "")
    if isinstance(generated, list):
        answer = ""
        for message in reversed(generated):
            if isinstance(message, dict) and message.get("role") == "assistant":
                answer = str(message.get("content") or "").strip()
                break
    else:
        answer = str(generated or "").strip()
    if not answer:
        raise ValueError("Leesplank gaf een leeg antwoord")
    output_tokens = int(
        len(tokenizer.encode(answer, add_special_tokens=False))
    )
    return {
        "answer": answer,
        "leesplank_latency_ms": latency_ms,
        "leesplank_input_tokens": input_tokens,
        "leesplank_output_tokens": output_tokens,
        "leesplank_model": leesplank_model(),
        "leesplank_instruction": "Vereenvoudig: {text}",
        "leesplank_system_prompt": None,
        "leesplank_do_sample": False,
        "leesplank_max_new_tokens": 256,
    }
