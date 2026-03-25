from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from langsmith import Client


def _ensure_src_on_path() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.append(str(root))


# Canonical expected fallback for out-of-context questions.
INSUFFICIENT_INFO_ANSWER = "I don't have enough information in the provided papers"


def _build_examples(
    chunks: List[Any],
    max_examples: int,
    negatives_every: int,
) -> List[Dict[str, Any]]:
    # Synthesize a mix of positive and negative RAG testcases from chunk metadata.
    examples: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        metadata = chunk.metadata or {}
        source = str(metadata.get("source", "unknown.pdf"))
        page = int(metadata.get("page", -1))
        text = chunk.page_content.strip()
        if not text:
            continue

        snippet = " ".join(text.split())
        snippet = snippet[:280] + ("..." if len(snippet) > 280 else "")

        question_direct = (
            f"What does {source} say on page {page} about this excerpt: "
            f"\"{snippet}\"?"
        )
        question_citation = (
            f"From {source}, page {page}, answer with one citation: what does this claim mean? "
            f"\"{snippet}\""
        )
        answer = f"{snippet}\n\n[{source}, p.{page}]"

        # Positive testcase: straightforward grounded retrieval prompt.
        examples.append(
            {
                "inputs": {"question": question_direct},
                "outputs": {"answer": answer},
                "metadata": {
                    "source": source,
                    "page": page,
                    "type": "paper_chunk_grounded_direct",
                },
                "split": ["test"],
            }
        )
        if len(examples) >= max_examples:
            break

        # Positive testcase: prompts model to produce compact cited answer.
        examples.append(
            {
                "inputs": {"question": question_citation},
                "outputs": {"answer": answer},
                "metadata": {
                    "source": source,
                    "page": page,
                    "type": "paper_chunk_grounded_citation_style",
                },
                "split": ["test"],
            }
        )
        if len(examples) >= max_examples:
            break

        if negatives_every > 0 and idx % negatives_every == 0:
            # Negative testcase: intentionally unrelated topic should trigger fallback answer.
            question_negative = (
                f"What does {source} page {page} say about quantum teleportation in this excerpt? "
                f"\"{snippet}\""
            )
            examples.append(
                {
                    "inputs": {"question": question_negative},
                    "outputs": {"answer": INSUFFICIENT_INFO_ANSWER},
                    "metadata": {
                        "source": source,
                        "page": page,
                        "type": "paper_chunk_negative_insufficient_info",
                    },
                    "split": ["test"],
                }
            )
            if len(examples) >= max_examples:
                break

    return examples[:max_examples]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate LangSmith testcases from ./papers via chunk loader."
    )
    parser.add_argument(
        "--papers-dir",
        default="./papers",
        help="Folder containing PDF research papers.",
    )
    parser.add_argument(
        "--dataset-name",
        default="research-papers-rag-testcases",
        help="LangSmith dataset name.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=500,
        help="Max number of examples to upload.",
    )
    parser.add_argument(
        "--negatives-every",
        type=int,
        default=4,
        help="Add one insufficient-info testcase every N chunks (0 to disable).",
    )
    args = parser.parse_args()

    load_dotenv()
    if not os.getenv("LANGSMITH_API_KEY"):
        raise RuntimeError(
            "Missing LANGSMITH_API_KEY. Add it to your environment or .env before running."
        )

    _ensure_src_on_path()
    from src.ingestion.loader import load_and_chunk_pdfs  # noqa: WPS433

    papers_dir = Path(args.papers_dir)
    chunks = load_and_chunk_pdfs(papers_dir)
    if not chunks:
        print("No chunks found. Ensure there are PDFs in the papers directory.")
        return

    examples = _build_examples(
        chunks,
        max_examples=args.max_examples,
        negatives_every=args.negatives_every,
    )
    if not examples:
        print("No examples generated from chunks.")
        return

    client = Client()
    try:
        # Reuse existing dataset to allow incremental testcase expansion.
        dataset = client.read_dataset(dataset_name=args.dataset_name)
        print(f"Using existing dataset: {dataset.name} ({dataset.id})")
    except Exception:
        dataset = client.create_dataset(
            dataset_name=args.dataset_name,
            description="RAG grounded testcases generated from local papers directory.",
            data_type="kv",
        )
        print(f"Created dataset: {dataset.name} ({dataset.id})")

    client.create_examples(dataset_id=dataset.id, examples=examples, max_concurrency=3)
    print(f"Uploaded {len(examples)} examples from {papers_dir.resolve()}.")


if __name__ == "__main__":
    main()
