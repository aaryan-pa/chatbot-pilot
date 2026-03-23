from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    from src.ingestion.embedder import run_ingestion
    from src.rag.chain import answer_question
except ModuleNotFoundError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.ingestion.embedder import run_ingestion
    from src.rag.chain import answer_question


REQUIRED_ENV_VARS = [
    "GROQ_API_KEY",
    "HF_API_KEY",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "COLLECTION_NAME",
]

app = FastAPI(title="Research Papers RAG API")
STATIC_DIR = Path(__file__).resolve().parent / "static"
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
CURSOR_ASSETS_DIR = (
    Path.home()
    / ".cursor"
    / "projects"
    / "c-Users-pasup-Documents-Projects-chatbot-pilot"
    / "assets"
)
LOCKED_HERO_IMAGE = (
    CURSOR_ASSETS_DIR
    / "c__Users_pasup_AppData_Roaming_Cursor_User_workspaceStorage_53593d188ef8f829f3f28378011f3a23_images_1000_F_273958063_Oj6nLYYX7UgTHVxgXioXPxs6uQ5PIQCW-90552958-62e2-41a1-9332-2c899b6a18bf.png"
)


class AskRequest(BaseModel):
    question: str


def _validate_required_env() -> None:
    missing = [key for key in REQUIRED_ENV_VARS if not os.getenv(key)]
    if missing:
        missing_str = ", ".join(missing)
        raise RuntimeError(f"Missing required environment variables: {missing_str}")


@app.on_event("startup")
def startup_validate_env() -> None:
    load_dotenv()
    _validate_required_env()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/hero-image")
def hero_image() -> FileResponse:
    if LOCKED_HERO_IMAGE.exists():
        return FileResponse(LOCKED_HERO_IMAGE)

    image_files = [*sorted(ASSETS_DIR.glob("*.png")), *sorted(CURSOR_ASSETS_DIR.glob("*.png"))]
    if not image_files:
        raise HTTPException(status_code=404, detail="Hero image not found")
    preferred = [p for p in image_files if "1000_F_273958063" in p.name]
    selected = preferred[0] if preferred else image_files[0]
    return FileResponse(selected)


@app.post("/ingest")
def ingest() -> Dict[str, Any]:
    try:
        chunks_added = run_ingestion("./papers")
        return {"status": "ok", "chunks_added": chunks_added}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask")
def ask(payload: AskRequest) -> Dict[str, Any]:
    try:
        result = answer_question(payload.question)
        return {"answer": result["answer"], "sources": result["sources"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
