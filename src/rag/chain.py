from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from dotenv import load_dotenv
from langchain_community.vectorstores import Qdrant
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient

try:
    from src.ingestion.embedder import EMBEDDING_MODEL, HuggingFaceRouterEmbeddings
except ModuleNotFoundError:
    import sys

    # Support direct execution contexts where project root is not on sys.path.
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.ingestion.embedder import EMBEDDING_MODEL, HuggingFaceRouterEmbeddings


SYSTEM_PROMPT = """You are a research assistant answering questions from provided paper excerpts.

Rules:
1) Answer from the provided context.
2) Always cite source filename and page inline like [paper.pdf, p.4].

"""


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _extract_sources(docs: List[Document]) -> List[Dict[str, Any]]:
    # Build unique source/page pairs for response metadata.
    unique: Set[Tuple[str, int]] = set()
    sources: List[Dict[str, Any]] = []

    for doc in docs:
        metadata = doc.metadata or {}
        filename = metadata.get("source")
        page = metadata.get("page")
        if filename is None or page is None:
            continue
        key = (str(filename), int(page))
        if key in unique:
            continue
        unique.add(key)
        sources.append({"filename": key[0], "page": key[1]})

    return sources


def _format_context(docs: List[Document]) -> str:
    # Flatten retrieved docs into a readable prompt context block.
    blocks: List[str] = []
    for idx, doc in enumerate(docs, start=1):
        metadata = doc.metadata or {}
        filename = metadata.get("source", "unknown")
        page = metadata.get("page", "unknown")
        blocks.append(
            f"[Doc {idx}] Source: {filename}, Page: {page}\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(blocks)


def answer_question(question: str) -> Dict[str, Any]:
    load_dotenv()

    qdrant_url = _required_env("QDRANT_URL")
    qdrant_api_key = _required_env("QDRANT_API_KEY")
    collection_name = _required_env("COLLECTION_NAME")
    hf_api_key = _required_env("HF_API_KEY")
    groq_api_key = _required_env("GROQ_API_KEY")

    embeddings = HuggingFaceRouterEmbeddings(
        api_key=hf_api_key,
        model_name=EMBEDDING_MODEL,
    )
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    vectorstore = Qdrant(
        client=client,
        collection_name=collection_name,
        embeddings=embeddings,
    )

    retriever = vectorstore.as_retriever(
        # MMR reduces redundant chunks while preserving relevance.
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20},
    )
    docs = retriever.invoke(question)
    sources = _extract_sources(docs)
    context = _format_context(docs)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            (
                "human",
                "Question:\n{question}\n\nContext:\n{context}\n\n"
                "Return a concise answer with inline citations.",
            ),
        ]
    )

    llm = ChatGroq(
        api_key=groq_api_key,
        model="llama-3.3-70b-versatile",
        temperature=0.1,
    )

    # LCEL composition: prompt template -> chat model.
    chain = prompt | llm
    response = chain.invoke({"question": question, "context": context})

    return {
        "answer": response.content,
        "sources": sources,
    }
