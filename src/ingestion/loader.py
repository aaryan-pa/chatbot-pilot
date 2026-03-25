from __future__ import annotations

from pathlib import Path
from typing import List
import warnings

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document


def load_and_chunk_pdfs(folder_path: str | Path = "./papers") -> List[Document]:
    """
    Load PDFs from a folder and return chunked LangChain Documents.

    Behavior:
    - Loads each PDF with PyMuPDFLoader
    - Preserves per-page metadata: source (filename), page
    - Splits with RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
    - Adds chunk_index metadata per page
    - Skips corrupted/unreadable PDFs with a warning
    """
    root = Path(folder_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Invalid folder path: {root}")

    pdf_files = sorted(root.glob("*.pdf"))
    if not pdf_files:
        return []

    splitter = RecursiveCharacterTextSplitter(
        # Character splitter approximates token budgets for model context windows.
        chunk_size=512,
        chunk_overlap=50,
    )

    all_chunks: List[Document] = []

    for pdf_path in pdf_files:
        try:
            # Load all pages as LangChain Document objects.
            loader = PyMuPDFLoader(str(pdf_path))
            page_docs = loader.load()
        except Exception as exc:
            warnings.warn(
                f"Skipping unreadable PDF '{pdf_path.name}': {exc}",
                stacklevel=2,
            )
            continue

        for page_doc in page_docs:
            page_meta = dict(page_doc.metadata or {})
            page_number = page_meta.get("page")
            if page_number is None:
                page_number = page_meta.get("page_number")
            if page_number is None:
                page_number = -1

            normalized_meta = {
                # "source" acts as paper identifier throughout retrieval and citations.
                "source": pdf_path.name,
                "page": page_number,
            }

            page_chunks = splitter.split_documents(
                [
                    Document(
                        page_content=page_doc.page_content,
                        metadata=normalized_meta,
                    )
                ]
            )

            for idx, chunk in enumerate(page_chunks):
                # Keep deterministic chunk_index per page for traceability/debugging.
                chunk.metadata = {
                    **chunk.metadata,
                    "source": pdf_path.name,
                    "page": page_number,
                    "chunk_index": idx,
                }
                all_chunks.append(chunk)

    return all_chunks


if __name__ == "__main__":
    papers_dir = Path("./papers")
    chunks = load_and_chunk_pdfs()

    print(f"Loaded {len(chunks)} chunks from '{papers_dir.resolve()}'.")
    print("-" * 80)

    for i, chunk in enumerate(chunks[:3], start=1):
        preview = chunk.page_content.replace("\n", " ").strip()
        if len(preview) > 220:
            preview = preview[:220] + "..."
        print(f"Chunk {i}")
        print(f"Metadata: {chunk.metadata}")
        print(f"Text: {preview}")
        print("-" * 80)
