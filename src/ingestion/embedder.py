from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Iterable, List

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError
from langchain_community.vectorstores import Qdrant
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

try:
    from src.ingestion.loader import load_and_chunk_pdfs
except ModuleNotFoundError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.ingestion.loader import load_and_chunk_pdfs


EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
VECTOR_SIZE = 1024
# Smaller batch size reduces provider timeouts and transient failures.
BATCH_SIZE = 10
EMBED_TIMEOUT_SECONDS = 60.0
EMBED_MAX_RETRIES = 5
BATCH_MAX_RETRIES = 5
BACKOFF_BASE_SECONDS = 2.0
BACKOFF_MAX_SECONDS = 30.0
# Lightweight pacing between successful batches to reduce burst pressure.
INTER_BATCH_SLEEP_SECONDS = 0.75


class HuggingFaceRouterEmbeddings(Embeddings):
    """Router-compatible HuggingFace embeddings client for LangChain."""

    def __init__(self, api_key: str, model_name: str) -> None:
        self.model_name = model_name
        self.client = InferenceClient(token=api_key, timeout=EMBED_TIMEOUT_SECONDS)

    def _embed(self, text: str) -> List[float]:
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                # Feature extraction returns one embedding vector for the input text.
                vector = self.client.feature_extraction(text=text, model=self.model_name)
                as_list = vector.tolist()  # numpy array -> Python list
                if as_list and isinstance(as_list[0], list):
                    # Safety for token-level outputs: mean-pool to one vector.
                    dim = len(as_list[0])
                    pooled = [0.0] * dim
                    for token_vec in as_list:
                        for i, v in enumerate(token_vec):
                            pooled[i] += float(v)
                    return [v / len(as_list) for v in pooled]
                return [float(v) for v in as_list]
            except (HfHubHTTPError, TimeoutError, OSError) as exc:
                if attempt == EMBED_MAX_RETRIES:
                    raise
                # Exponential backoff + jitter for transient upstream errors.
                backoff = min(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), BACKOFF_MAX_SECONDS)
                sleep_for = backoff + random.uniform(0.0, 0.75)
                print(
                    f"Embedding retry {attempt}/{EMBED_MAX_RETRIES - 1} after error: {exc}. "
                    f"Sleeping {sleep_for:.1f}s."
                )
                time.sleep(sleep_for)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def _batched(items: List[Document], batch_size: int) -> Iterable[List[Document]]:
    # Yield fixed-size slices to keep API requests predictable.
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _required_env(name: str) -> str:
    # Centralized config validation for clearer startup failures.
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def run_ingestion(papers_path: str | Path = "./papers") -> int:
    """
    Load PDF chunks from papers_path, embed them, and upsert into Qdrant Cloud.

    Returns:
        Number of chunks processed/upserted.
    """
    load_dotenv()

    qdrant_url = _required_env("QDRANT_URL")
    qdrant_api_key = _required_env("QDRANT_API_KEY")
    collection_name = _required_env("COLLECTION_NAME")
    hf_api_key = _required_env("HF_API_KEY")

    print("Loading and chunking PDFs...")
    documents = load_and_chunk_pdfs(papers_path)
    if not documents:
        print("No PDF chunks found. Nothing to ingest.")
        return 0

    print(f"Preparing Qdrant collection '{collection_name}'...")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

    if not client.collection_exists(collection_name):
        # Create collection once with expected embedding dimension + similarity metric.
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print("Collection created.")
    else:
        print("Collection already exists.")

    embeddings = HuggingFaceRouterEmbeddings(
        api_key=hf_api_key,
        model_name=EMBEDDING_MODEL,
    )
    vectorstore = Qdrant(
        client=client,
        collection_name=collection_name,
        embeddings=embeddings,
    )

    total = len(documents)
    # Resume from existing point count to avoid reprocessing already ingested chunks.
    existing_count = client.count(collection_name, exact=True).count
    resume_index = min(existing_count, total)

    if resume_index > 0:
        print(f"Resuming from existing {resume_index}/{total} points in Qdrant.")
    else:
        print("Starting fresh ingestion.")

    pending_documents = documents[resume_index:]
    if not pending_documents:
        print("All chunks are already ingested.")
        return total

    print(f"Upserting remaining {len(pending_documents)} chunks in batches of {BATCH_SIZE}...")
    for idx, batch in enumerate(_batched(pending_documents, BATCH_SIZE), start=1):
        for attempt in range(1, BATCH_MAX_RETRIES + 1):
            try:
                # LangChain Qdrant wrapper handles embedding + upsert in one call.
                vectorstore.add_documents(batch)
                break
            except Exception as exc:
                if attempt == BATCH_MAX_RETRIES:
                    raise
                backoff = min(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), BACKOFF_MAX_SECONDS)
                sleep_for = backoff + random.uniform(0.0, 0.75)
                print(
                    f"Batch retry {attempt}/{BATCH_MAX_RETRIES - 1} failed: {exc}. "
                    f"Sleeping {sleep_for:.1f}s."
                )
                time.sleep(sleep_for)
        completed = min(resume_index + (idx * BATCH_SIZE), total)
        print(f"Upserted {completed}/{total}")
        time.sleep(INTER_BATCH_SLEEP_SECONDS)

    print("Ingestion complete.")
    return total


if __name__ == "__main__":
    ingested = run_ingestion("./papers")
    print(f"Total ingested chunks: {ingested}")
