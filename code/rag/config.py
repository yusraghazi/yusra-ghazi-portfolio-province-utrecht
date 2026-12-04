from __future__ import annotations


def _bootstrap_stdlib_ssl() -> None:
    try:
        import urllib3.contrib.pyopenssl as po

        po.extract_from_urllib3()
    except Exception:
        pass


_bootstrap_stdlib_ssl()

import os
import warnings
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=False)

warnings.filterwarnings(
    "ignore",
    message="`resume_download` is deprecated",
    category=FutureWarning,
)

# vóór numpy/torch: voorkomt OpenMP-segfault op conda/macOS
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CLEANED_CSV = ROOT / "eda" / "processed" / "windenergie_cleaned.csv"
VALIDATION_CSV = ROOT / "eda" / "processed" / "windenergie_validation.csv"
TEST_HOLDOUT_CSV = ROOT / "eda" / "processed" / "windenergie_test_holdout.csv"
HOLDOUT_EVAL_CSV = ROOT / "eda" / "processed" / "windenergie_test_holdout_eval.csv"

EXPERIMENTS_DIR = ROOT / "experiments"
ITER1_EMBEDDINGS_DIR = EXPERIMENTS_DIR / "iter1_embeddings"
ITER2_RETRIEVAL_DIR = EXPERIMENTS_DIR / "iter2_retrieval"
ITER3_GENERATOR_DIR = EXPERIMENTS_DIR / "iter3_generator"
ITER4_PROMPTING_DIR = EXPERIMENTS_DIR / "iter4_prompting"
ITER5_SIMPLIFICATION_DIR = EXPERIMENTS_DIR / "iter5_simplification"
HELDOUT_DIR = EXPERIMENTS_DIR / "heldout"


def chat_provider() -> str:
    p = os.environ.get("RAG_CHAT_PROVIDER", "azure").strip().lower()
    if p not in ("azure", "ollama", "huggingface"):
        raise RuntimeError(
            "RAG_CHAT_PROVIDER moet 'azure', 'ollama' of 'huggingface' zijn (standaard: azure)."
        )
    return p


def ollama_chat_model() -> str:
    return os.environ.get("OLLAMA_CHAT_MODEL", "llama3.1:8b").strip()


def ollama_base_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip()


def hf_llm_model() -> str:
    return os.environ.get(
        "HF_MODEL",
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
    ).strip()


def hf_llm_token() -> str:
    return os.environ.get("HF_TOKEN", "").strip()


def hf_llm_max_new_tokens() -> int:
    return int(os.environ.get("HF_MAX_NEW_TOKENS", "512"))


def hf_llm_device() -> str:
    return os.environ.get("HF_DEVICE", "auto").strip()


def _env_on(name: str, default: str = "0") -> bool:
    v = os.environ.get(name, default).strip().lower()
    return v in ("1", "true", "yes", "on")


def rag_neutral_prompt() -> bool:
    return _env_on("RAG_NEUTRAL_PROMPT")


def leesplank_model() -> str:
    return os.environ.get(
        "LEESPLANK_MODEL",
        "UWV/leesplank-noot-eurollm-1.7b",
    ).strip()


def azure_openai_uses_inference_v1_url(endpoint: str) -> bool:
    """Azure v1-URL: geen api-version in de query"""
    e = (endpoint or "").strip().lower()
    return "/openai/v1" in e


def azure_openai_inference_v1_base_url(endpoint: str) -> str:
    e = (endpoint or "").strip().rstrip("/")
    if not e.lower().endswith("/openai/v1"):
        e = f"{e}/openai/v1"
    return e + "/"


def azure_openai_classic_resource_url(endpoint: str) -> str:
    e = (endpoint or "").strip().rstrip("/")
    if e.lower().endswith("/openai/v1"):
        e = e[: -len("/openai/v1")].rstrip("/")
    return e


def _strip_env_value(raw: str) -> str:
    """strip quotes uit .env-waarden"""
    s = (raw or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


def azure_openai_force_v1_inference() -> bool:
    """fallback als classic Azure 404 geeft"""
    v = os.environ.get("AZURE_OPENAI_USE_V1_INFERENCE", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def azure_chat_endpoint_wrong_kind_message(endpoint: str) -> str | None:
    e = (endpoint or "").strip().lower()
    if "/api/projects" in e:
        return "AZURE_OPENAI_ENDPOINT lijkt een Foundry-project- of management-URL te zijn (bevat /api/projects)."
    return None


def _azure_base() -> dict:
    endpoint = _strip_env_value(os.environ.get("AZURE_OPENAI_ENDPOINT", "")).rstrip("/")
    key = _strip_env_value(os.environ.get("AZURE_OPENAI_API_KEY", ""))
    api_version = _strip_env_value(
        os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
    )
    if not endpoint or not key:
        raise RuntimeError(
            "Voor Azure: zet AZURE_OPENAI_ENDPOINT en AZURE_OPENAI_API_KEY in .env."
        )
    bad = azure_chat_endpoint_wrong_kind_message(endpoint)
    if bad:
        raise RuntimeError(bad)
    return {
        "endpoint": endpoint,
        "api_key": key,
        "api_version": api_version,
    }


def azure_chat_settings() -> dict:
    """Azure chat"""
    b = _azure_base()
    chat_deployment = _strip_env_value(os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", ""))
    if not chat_deployment:
        raise RuntimeError(
            "Voor RAG_CHAT_PROVIDER=azure: zet AZURE_OPENAI_CHAT_DEPLOYMENT in .env."
        )
    return {**b, "chat_deployment": chat_deployment}


def azure_openai_settings() -> dict:
    """Azure embeddings"""
    b = _azure_base()
    embedding_deployment = _strip_env_value(
        os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "")
    )
    chat_deployment = _strip_env_value(os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", ""))
    if not embedding_deployment:
        raise RuntimeError(
            "Voor RAG_EMBEDDING_MODE=azure: zet AZURE_OPENAI_EMBEDDING_DEPLOYMENT in .env."
        )
    return {
        **b,
        "embedding_deployment": embedding_deployment,
        "chat_deployment": chat_deployment,
    }


def azure_search_settings() -> dict:
    endpoint = _strip_env_value(os.environ.get("AZURE_SEARCH_ENDPOINT", "")).rstrip("/")
    key = _strip_env_value(os.environ.get("AZURE_SEARCH_API_KEY", ""))
    index_name = _strip_env_value(
        os.environ.get("AZURE_SEARCH_INDEX_NAME", "windenergie-qa-index-question-only-v1")
    )
    if not endpoint or not key:
        raise RuntimeError(
            "Voor Azure retrieval: zet AZURE_SEARCH_ENDPOINT en AZURE_SEARCH_API_KEY in .env."
        )
    if not index_name:
        raise RuntimeError("AZURE_SEARCH_INDEX_NAME mag niet leeg zijn.")
    return {
        "endpoint": endpoint,
        "api_key": key,
        "index_name": index_name,
    }
