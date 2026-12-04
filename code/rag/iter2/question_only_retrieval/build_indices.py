"""Iteratie 2: question-only-indexen in Azure en OpenSearch. Eerst preflight, niks overschrijven."""
from __future__ import annotations

import time
from typing import Sequence

import rag.config  

import numpy as np
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SearchableField,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery
from openai import AzureOpenAI, OpenAI
from opensearchpy import NotFoundError, OpenSearch, helpers

from rag.config import (
    azure_openai_classic_resource_url,
    azure_openai_inference_v1_base_url,
    azure_openai_settings,
    azure_openai_uses_inference_v1_url,
    azure_search_settings,
)
from rag.iter2.question_only_retrieval.config import (
    AZURE_INDEX_NAME,
    BM25_FIELDS,
    EMBED_BATCH_SIZE,
    OPENSEARCH_INDEX_NAME,
    OPENSEARCH_RRF_PIPELINE,
    RRF_RANK_CONSTANT,
    VECTOR_FIELD,
)

AZURE_VECTOR_PROFILE = "question-vector-profile"
AZURE_VECTOR_ALGORITHM = "question-hnsw"

RETURN_FIELDS = [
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


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


class EmbeddingSession:
    """One Azure OpenAI embedding client reused for the full experiment."""

    def __init__(self) -> None:
        settings = azure_openai_settings()
        self.settings = settings
        self.deployment = settings["embedding_deployment"]
        if azure_openai_uses_inference_v1_url(settings["endpoint"]):
            self.client: AzureOpenAI | OpenAI = OpenAI(
                api_key=settings["api_key"],
                base_url=azure_openai_inference_v1_base_url(
                    settings["endpoint"]
                ),
            )
        else:
            self.client = AzureOpenAI(
                azure_endpoint=azure_openai_classic_resource_url(
                    settings["endpoint"]
                ),
                api_key=settings["api_key"],
                api_version=settings["api_version"],
            )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, EMBED_BATCH_SIZE):
            batch = list(texts[start : start + EMBED_BATCH_SIZE])
            response = self.client.embeddings.create(
                input=batch,
                model=self.deployment,
            )
            vectors.extend(
                item.embedding
                for item in sorted(response.data, key=lambda item: item.index)
            )
            time.sleep(0.1)
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))

    def public_metadata(self) -> dict:
        return {
            "deployment": self.deployment,
            "dimension": None,
            "api_version": self.settings.get("api_version"),
            "endpoint_host": self.settings["endpoint"].split("/")[2],
        }


class AzureQuestionOnlyBackend:
    def __init__(self) -> None:
        settings = azure_search_settings()
        credential = AzureKeyCredential(settings["api_key"])
        self.endpoint = settings["endpoint"]
        self.index_client = SearchIndexClient(
            endpoint=self.endpoint,
            credential=credential,
        )
        self.search_client = SearchClient(
            endpoint=self.endpoint,
            index_name=AZURE_INDEX_NAME,
            credential=credential,
        )

    def preflight(self) -> None:
        names = set(self.index_client.list_index_names())
        if AZURE_INDEX_NAME in names:
            raise RuntimeError(
                f"Azure-index bestaat al; niets wordt overschreven: "
                f"{AZURE_INDEX_NAME}"
            )

    def create(self, dimension: int) -> None:
        fields = [
            SimpleField(
                name="id",
                type=SearchFieldDataType.String,
                key=True,
            ),
            SimpleField(
                name="source_idx",
                type=SearchFieldDataType.Int32,
                filterable=True,
            ),
            SearchableField(name="vraag", type=SearchFieldDataType.String),
            SearchableField(name="antwoord", type=SearchFieldDataType.String),
            SimpleField(name="content", type=SearchFieldDataType.String),
            SimpleField(
                name="onderwerp",
                type=SearchFieldDataType.String,
                filterable=True,
            ),
            SimpleField(
                name="subcategorie",
                type=SearchFieldDataType.String,
                filterable=True,
            ),
            SimpleField(
                name="jaartal",
                type=SearchFieldDataType.String,
                filterable=True,
            ),
            SimpleField(
                name="gebiedsniveau",
                type=SearchFieldDataType.String,
                filterable=True,
            ),
            SimpleField(name="link_1", type=SearchFieldDataType.String),
            SimpleField(name="link_2", type=SearchFieldDataType.String),
            SimpleField(name="link_3", type=SearchFieldDataType.String),
            SearchField(
                name=VECTOR_FIELD,
                type=SearchFieldDataType.Collection(
                    SearchFieldDataType.Single
                ),
                searchable=True,
                vector_search_dimensions=dimension,
                vector_search_profile_name=AZURE_VECTOR_PROFILE,
            ),
        ]
        vector_search = VectorSearch(
            profiles=[
                VectorSearchProfile(
                    name=AZURE_VECTOR_PROFILE,
                    algorithm_configuration_name=AZURE_VECTOR_ALGORITHM,
                )
            ],
            algorithms=[
                HnswAlgorithmConfiguration(name=AZURE_VECTOR_ALGORITHM)
            ],
        )
        self.index_client.create_index(
            SearchIndex(
                name=AZURE_INDEX_NAME,
                fields=fields,
                vector_search=vector_search,
            )
        )

    def upload(self, documents: list[dict]) -> None:
        batch_size = 200
        for start in range(0, len(documents), batch_size):
            results = self.search_client.upload_documents(
                documents=documents[start : start + batch_size]
            )
            failed = [result for result in results if not result.succeeded]
            if failed:
                raise RuntimeError(
                    f"Azure upload: {len(failed)} documenten mislukt"
                )
        expected = len(documents)
        actual = self.search_client.get_document_count()
        if actual != expected:
            raise RuntimeError(
                f"Azure document count {actual}, verwacht {expected}"
            )

    def bm25(self, query: str, fields_key: str, k: int) -> list[dict]:
        results = self.search_client.search(
            search_text=query,
            search_fields=BM25_FIELDS[fields_key],
            top=k,
            select=RETURN_FIELDS,
        )
        return [dict(result) for result in results]

    def dense(self, vector: list[float], k: int) -> list[dict]:
        vector_query = VectorizedQuery(
            vector=vector,
            k_nearest_neighbors=max(k, 5),
            fields=VECTOR_FIELD,
        )
        results = self.search_client.search(
            search_text=None,
            vector_queries=[vector_query],
            top=k,
            select=RETURN_FIELDS,
        )
        return [dict(result) for result in results]

    def hybrid(
        self,
        query: str,
        vector: list[float],
        fields_key: str,
        k: int,
    ) -> list[dict]:
        vector_query = VectorizedQuery(
            vector=vector,
            k_nearest_neighbors=max(k, 5),
            fields=VECTOR_FIELD,
        )
        results = self.search_client.search(
            search_text=query,
            search_fields=BM25_FIELDS[fields_key],
            vector_queries=[vector_query],
            top=k,
            select=RETURN_FIELDS,
        )
        return [dict(result) for result in results]

    @staticmethod
    def metadata(dimension: int, n_documents: int) -> dict:
        return {
            "platform": "azure",
            "index_name": AZURE_INDEX_NAME,
            "n_documents": n_documents,
            "vector_field": VECTOR_FIELD,
            "vector_dimension": dimension,
            "vector_source": "Vraag only",
            "stored_record": "full Vraag + Antwoord",
            "bm25_question_fields": BM25_FIELDS["question"],
            "bm25_qa_fields": BM25_FIELDS["qa"],
            "content_searchable": False,
            "hybrid_fusion": "Azure AI Search built-in RRF",
            "rrf_rank_constant": 60,
        }


class OpenSearchQuestionOnlyBackend:
    def __init__(self) -> None:
        from rag.iter2.question_only_retrieval.config import (
            load_experiment_env,
        )

        load_experiment_env()
        import os

        host = os.environ.get(
            "OPENSEARCH_HOST", "http://localhost:9200"
        ).strip()
        user = os.environ.get("OPENSEARCH_USER", "admin").strip()
        password = os.environ.get(
            "OPENSEARCH_PASSWORD", "OpenSearch123!"
        ).strip()
        verify = os.environ.get(
            "OPENSEARCH_VERIFY_CERTS", "0"
        ).strip().lower() in ("1", "true", "yes")
        self.client = OpenSearch(
            hosts=[host.rstrip("/")],
            http_auth=(user, password),
            use_ssl=host.startswith("https"),
            verify_certs=verify,
            ssl_show_warn=False,
        )

    def preflight(self) -> None:
        if not self.client.ping():
            raise RuntimeError("OpenSearch is niet bereikbaar")
        if self.client.indices.exists(index=OPENSEARCH_INDEX_NAME):
            raise RuntimeError(
                f"OpenSearch-index bestaat al; niets wordt overschreven: "
                f"{OPENSEARCH_INDEX_NAME}"
            )
        try:
            self.client.transport.perform_request(
                "GET",
                f"/_search/pipeline/{OPENSEARCH_RRF_PIPELINE}",
            )
        except NotFoundError:
            return
        raise RuntimeError(
            f"OpenSearch RRF-pipeline bestaat al; niets wordt overschreven: "
            f"{OPENSEARCH_RRF_PIPELINE}"
        )

    def create(self, dimension: int) -> None:
        pipeline_body = {
            "description": (
                "Question-only iter2 RRF, rank_constant=60"
            ),
            "phase_results_processors": [
                {
                    "score-ranker-processor": {
                        "combination": {
                            "technique": "rrf",
                            "rank_constant": RRF_RANK_CONSTANT,
                        }
                    }
                }
            ],
        }
        self.client.transport.perform_request(
            "PUT",
            f"/_search/pipeline/{OPENSEARCH_RRF_PIPELINE}",
            body=pipeline_body,
        )
        mapping = {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "id": {"type": "keyword"},
                    "source_idx": {"type": "integer"},
                    "vraag": {"type": "text"},
                    "antwoord": {"type": "text"},
                    "content": {"type": "text"},
                    "onderwerp": {"type": "keyword"},
                    "subcategorie": {"type": "keyword"},
                    "jaartal": {"type": "keyword"},
                    "gebiedsniveau": {"type": "keyword"},
                    "link_1": {"type": "keyword"},
                    "link_2": {"type": "keyword"},
                    "link_3": {"type": "keyword"},
                    VECTOR_FIELD: {
                        "type": "knn_vector",
                        "dimension": dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                            "parameters": {
                                "ef_construction": 128,
                                "m": 16,
                            },
                        },
                    },
                }
            },
        }
        self.client.indices.create(
            index=OPENSEARCH_INDEX_NAME,
            body=mapping,
        )

    def upload(self, documents: list[dict]) -> None:
        actions = [
            {
                "_index": OPENSEARCH_INDEX_NAME,
                "_id": str(document["id"]),
                "_source": document,
            }
            for document in documents
        ]
        helpers.bulk(
            self.client,
            actions,
            chunk_size=200,
            request_timeout=120,
        )
        self.client.indices.refresh(index=OPENSEARCH_INDEX_NAME)
        count = self.client.count(index=OPENSEARCH_INDEX_NAME)["count"]
        if int(count) != len(documents):
            raise RuntimeError(
                f"OpenSearch document count {count}, verwacht {len(documents)}"
            )

    @staticmethod
    def _parse(response: dict) -> list[dict]:
        rows: list[dict] = []
        for hit in response.get("hits", {}).get("hits", []):
            row = dict(hit.get("_source", {}))
            row["id"] = str(hit.get("_id", row.get("id", "")))
            row["@search.score"] = float(hit.get("_score") or 0.0)
            rows.append(row)
        return rows

    def bm25(self, query: str, fields_key: str, k: int) -> list[dict]:
        if fields_key == "question":
            lexical = {"match": {"vraag": query}}
        else:
            lexical = {
                "multi_match": {
                    "query": query,
                    "fields": BM25_FIELDS["qa"],
                }
            }
        response = self.client.search(
            index=OPENSEARCH_INDEX_NAME,
            body={
                "size": k,
                "_source": RETURN_FIELDS,
                "query": lexical,
            },
        )
        return self._parse(response)

    def dense(self, vector: list[float], k: int) -> list[dict]:
        response = self.client.search(
            index=OPENSEARCH_INDEX_NAME,
            body={
                "size": k,
                "_source": RETURN_FIELDS,
                "query": {
                    "knn": {
                        VECTOR_FIELD: {
                            "vector": vector,
                            "k": max(k, 5),
                        }
                    }
                },
            },
        )
        return self._parse(response)

    def hybrid(
        self,
        query: str,
        vector: list[float],
        fields_key: str,
        k: int,
    ) -> list[dict]:
        if fields_key == "question":
            lexical = {"match": {"vraag": query}}
        else:
            lexical = {
                "multi_match": {
                    "query": query,
                    "fields": BM25_FIELDS["qa"],
                }
            }
        response = self.client.search(
            index=OPENSEARCH_INDEX_NAME,
            params={"search_pipeline": OPENSEARCH_RRF_PIPELINE},
            body={
                "size": k,
                "_source": RETURN_FIELDS,
                "query": {
                    "hybrid": {
                        "queries": [
                            lexical,
                            {
                                "knn": {
                                    VECTOR_FIELD: {
                                        "vector": vector,
                                        "k": max(k, 5),
                                    }
                                }
                            },
                        ]
                    }
                },
            },
        )
        return self._parse(response)

    @staticmethod
    def metadata(dimension: int, n_documents: int) -> dict:
        return {
            "platform": "opensearch",
            "index_name": OPENSEARCH_INDEX_NAME,
            "n_documents": n_documents,
            "vector_field": VECTOR_FIELD,
            "vector_dimension": dimension,
            "vector_source": "Vraag only",
            "stored_record": "full Vraag + Antwoord",
            "bm25_question_fields": BM25_FIELDS["question"],
            "bm25_qa_fields": BM25_FIELDS["qa"],
            "content_searchable": True,
            "content_used_by_new_queries": False,
            "hybrid_fusion": "OpenSearch search pipeline RRF",
            "rrf_pipeline": OPENSEARCH_RRF_PIPELINE,
            "rrf_rank_constant": RRF_RANK_CONSTANT,
        }
