from __future__ import annotations

import re
import statistics
import sys
import threading
from typing import Any

LABSE_MODEL = "sentence-transformers/LaBSE"
LABSE_NUM_LAYERS = 12
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

_NLI_PIPELINE: Any = None
_LABSE_BERT_CACHE: dict = {}
_LABSE_LOCK = threading.Lock()


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _get_nli_pipeline() -> Any:
    global _NLI_PIPELINE
    if _NLI_PIPELINE is None:
        try:
            import torch
            from transformers import pipeline
            _NLI_PIPELINE = pipeline(
                "text-classification",
                model=NLI_MODEL,
                truncation=True,
                device=-1,
                torch_dtype=torch.float32, 
            )
        except Exception as e:
            print(f"[FOUT] NLI-pipeline laden mislukt: {e}", file=sys.stderr, flush=True)
    return _NLI_PIPELINE


def _summac_conv_grounding(answer: str, contexts: list[str]) -> float | None:
    clf = _get_nli_pipeline()
    if clf is None:
        return None

    source_sents: list[str] = []
    for ctx in contexts:
        source_sents.extend(_sentences(ctx))

    answer_sents = _sentences(answer)

    if not source_sents or not answer_sents:
        return None

    source_sents = source_sents[:30]

    pairs = [
        {"text": src, "text_pair": hyp}
        for hyp in answer_sents
        for src in source_sents
    ]

    try:
        preds = clf(pairs, top_k=None, batch_size=32)
    except Exception:
        return None

    n_src = len(source_sents)
    scores: list[float] = []
    for hyp_idx in range(len(answer_sents)):
        max_entail = 0.0
        for src_idx in range(n_src):
            pred = preds[hyp_idx * n_src + src_idx]
            for p in pred:
                if "entail" in p["label"].lower():
                    max_entail = max(max_entail, float(p["score"]))
        scores.append(max_entail)

    return statistics.mean(scores) if scores else None


def _get_labse_bert() -> tuple[Any, Any] | tuple[None, None]:
    global _LABSE_BERT_CACHE
    with _LABSE_LOCK:
        if "tokenizer" not in _LABSE_BERT_CACHE:
            try:
                import torch
                from transformers import AutoTokenizer, AutoModel
                print("LaBSE (transformers) laden op CPU…", file=sys.stderr, flush=True)
                tok = AutoTokenizer.from_pretrained(LABSE_MODEL, use_fast=True)
                mdl = AutoModel.from_pretrained(
                    LABSE_MODEL,
                    device_map="cpu",
                    torch_dtype=torch.float32,
                )
                mdl.eval()
                _LABSE_BERT_CACHE["tokenizer"] = tok
                _LABSE_BERT_CACHE["model"] = mdl
                print("LaBSE geladen. ✓", file=sys.stderr, flush=True)
            except Exception as e:
                print(f"[FOUT] LaBSE laden mislukt: {e}", file=sys.stderr, flush=True)
    return _LABSE_BERT_CACHE.get("tokenizer"), _LABSE_BERT_CACHE.get("model")


def _bertscore_f1(generated: str, reference: str) -> float | None:
    try:
        import torch
        tok, mdl = _get_labse_bert()
        if tok is None or mdl is None:
            return None
        with torch.no_grad():
            gen_enc = tok(
                generated, return_tensors="pt",
                truncation=True, max_length=512, padding=False,
            )
            ref_enc = tok(
                reference, return_tensors="pt",
                truncation=True, max_length=512, padding=False,
            )
            gen_out = mdl(**gen_enc, output_hidden_states=True)
            ref_out = mdl(**ref_enc, output_hidden_states=True)
            gen_emb = gen_out.hidden_states[LABSE_NUM_LAYERS][0] 
            ref_emb = ref_out.hidden_states[LABSE_NUM_LAYERS][0]  
            gen_emb = gen_emb[1:-1]  
            ref_emb = ref_emb[1:-1] 
            if gen_emb.shape[0] == 0 or ref_emb.shape[0] == 0:
                return None
            gen_emb = gen_emb / (gen_emb.norm(dim=-1, keepdim=True) + 1e-9)
            ref_emb = ref_emb / (ref_emb.norm(dim=-1, keepdim=True) + 1e-9)
            sim = torch.mm(gen_emb, ref_emb.T)  
            precision = sim.max(dim=1).values.mean().item()
            recall    = sim.max(dim=0).values.mean().item()
            denom = precision + recall
            f1 = (2 * precision * recall / denom) if denom > 0 else 0.0
        return float(f1)
    except Exception as e:
        print(f"[FOUT] BERTScore mislukt: {e}", file=sys.stderr, flush=True)
        return None
