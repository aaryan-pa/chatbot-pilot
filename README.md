# Research Papers RAG Scaffold

This repository is scaffolded for a production-oriented RAG pipeline using:
- Groq (`llama-3.3-70b-versatile`)
- HuggingFace Inference API (`BAAI/bge-large-en-v1.5`)
- Qdrant Cloud (managed vector database)
- FastAPI (API layer)
- PyMuPDF + LangChain document loaders (PDF parsing)

No business logic is implemented yet; this is structure and setup only.

## Project Structure

```
app/
  api/
    routes/
  core/
  models/
  services/
  prompts/
  db/
  utils/
tests/
scripts/
requirements.txt
.env.example
README.md
```

## 1) Create and activate a virtual environment

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### macOS/Linux (bash/zsh)
```bash
python -m venv .venv
source .venv/bin/activate
```

## 2) Install dependencies

```bash
pip install -r requirements.txt
```

## 3) Configure environment variables

1. Copy `.env.example` to `.env`
2. Fill in real keys/URL values

```bash
cp .env.example .env
```

On Windows PowerShell:
```powershell
Copy-Item .env.example .env
```

---

## Cloud Service Setup

## Groq (LLM API)

1. Sign up (free tier): [https://console.groq.com](https://console.groq.com)
2. Open API keys page and create a key
3. Put the key in `.env` as `GROQ_API_KEY`
4. Model to use in this project: `llama-3.3-70b-versatile`

## HuggingFace Inference API (Embeddings)

1. Sign up (free account): [https://huggingface.co/join](https://huggingface.co/join)
2. Create an access token: [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Put token in `.env` as `HF_API_KEY`
4. Embedding model: `BAAI/bge-large-en-v1.5`

## Qdrant Cloud (Vector DB)

1. Sign up / create cloud cluster (free tier): [https://cloud.qdrant.io](https://cloud.qdrant.io)
2. Create a cluster and copy:
   - Cluster URL -> `QDRANT_URL`
   - API key -> `QDRANT_API_KEY`
3. Set `COLLECTION_NAME` (example: `research-papers`)

Notes:
- This scaffold targets Qdrant Cloud only (no local Qdrant instance).
- Use REST-compatible cluster URL (usually includes `:6333`).

---

## Next Step

After setup, the next implementation phase is to add ingestion, chunking, retrieval (top-k + MMR), and citation-aware answer generation logic.
