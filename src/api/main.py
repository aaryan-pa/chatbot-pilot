from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

try:
    from src.ingestion.embedder import run_ingestion
    from src.rag.chain import answer_question
except ModuleNotFoundError:
    import sys

    # Allow running this module directly (python src/api/main.py)
    # by ensuring the project root is importable as "src".
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.ingestion.embedder import run_ingestion
    from src.rag.chain import answer_question


# Required runtime configuration for this API service.
REQUIRED_ENV_VARS = [
    "GROQ_API_KEY",
    "HF_API_KEY",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "COLLECTION_NAME",
]

STATIC_DIR = Path(__file__).resolve().parent / "static"
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
PAPERS_DIR = Path(__file__).resolve().parents[2] / "papers"
# Cursor stores user-uploaded images in workspace-scoped assets.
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
CHAT_HERO_IMAGE = STATIC_DIR / "hero-chat.png"

# In-app credentials (replace with env/DB in production).
AUTH_EMAIL = "aaryanpasupuleti@ufl.edu"
AUTH_PASSWORD = "Qwer123*"

# Signed cookie sessions; set SESSION_SECRET in production.
SESSION_SECRET = os.getenv(
    "SESSION_SECRET",
    "dev-session-secret-min-32-chars-please-change-in-prod",
)

app = FastAPI(title="Research Papers RAG API")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET)


class AskRequest(BaseModel):
    question: str


def _require_login(request: Request) -> None:
    if not request.session.get("logged_in"):
        raise HTTPException(status_code=401, detail="Not authenticated")


def _validate_required_env() -> None:
    # Fail fast at startup instead of surfacing key errors during requests.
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
def root(request: Request):
    # Logged-in users go to chat; others see the login page.
    if request.session.get("logged_in"):
        return RedirectResponse(url="/chat", status_code=302)
    return RedirectResponse(url="/login", status_code=302)


@app.get("/login")
def login_page(request: Request):
    if request.session.get("logged_in"):
        return RedirectResponse(url="/chat", status_code=302)
    return FileResponse(STATIC_DIR / "login.html")


@app.post("/login")
def login_submit(request: Request, email: str = Form(...), password: str = Form(...)):
    if email.strip() == AUTH_EMAIL and password == AUTH_PASSWORD:
        request.session["logged_in"] = True
        request.session["email"] = email.strip()
        # Fresh chat transcript for this login session.
        request.session["chat_history"] = []
        return RedirectResponse(url="/chat", status_code=303)
    return RedirectResponse(url="/login?error=1", status_code=303)


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=302)


@app.get("/chat")
def chat_page(request: Request):
    if not request.session.get("logged_in"):
        return RedirectResponse(url="/login", status_code=302)
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/chat-history")
def chat_history(request: Request) -> Dict[str, Any]:
    """Return the current session's chat transcript (JSON-serializable)."""
    _require_login(request)
    messages: List[Dict[str, Any]] = list(request.session.get("chat_history", []))
    return {"messages": messages}


@app.get("/uf-logo")
def uf_logo():
    """Serve the UF logo used by login/chat headers."""
    logo_path = STATIC_DIR / "uf-logo.png"
    if not logo_path.exists():
        raise HTTPException(status_code=404, detail="UF logo not found")
    return FileResponse(logo_path)


@app.get("/favicon")
def favicon():
    """Serve favicon used by app pages."""
    favicon_path = STATIC_DIR / "favicon.png"
    if not favicon_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found")
    return FileResponse(favicon_path)


@app.get("/hero-image")
def hero_image(request: Request):
    _require_login(request)
    # Prefer project-local hero image for deterministic chat page rendering.
    if CHAT_HERO_IMAGE.exists():
        return FileResponse(CHAT_HERO_IMAGE)

    # Pin to a known hero image when available for consistent UI rendering.
    if LOCKED_HERO_IMAGE.exists():
        return FileResponse(LOCKED_HERO_IMAGE)

    # Fallback to any PNG found in local or Cursor-managed asset directories.
    image_files = [*sorted(ASSETS_DIR.glob("*.png")), *sorted(CURSOR_ASSETS_DIR.glob("*.png"))]
    if not image_files:
        raise HTTPException(status_code=404, detail="Hero image not found")
    preferred = [p for p in image_files if "1000_F_273958063" in p.name]
    selected = preferred[0] if preferred else image_files[0]
    return FileResponse(selected)


@app.post("/ingest")
def ingest(request: Request) -> Dict[str, Any]:
    _require_login(request)
    try:
        # Ingest and return the current processed chunk count.
        chunks_added = run_ingestion("./papers")
        return {"status": "ok", "chunks_added": chunks_added}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/upload-paper")
async def upload_paper(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload a PDF into ./papers for later ingestion."""
    _require_login(request)
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    destination = PAPERS_DIR / safe_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    destination.write_bytes(content)
    return {"status": "ok", "filename": safe_name, "saved_to": str(destination)}


@app.post("/ask")
def ask(request: Request, payload: AskRequest) -> Dict[str, Any]:
    _require_login(request)
    try:
        # Run retrieval + generation pipeline and return model output with sources.
        result = answer_question(payload.question)
        history = list(request.session.get("chat_history", []))
        history.append({"role": "user", "question": payload.question})
        history.append(
            {
                "role": "assistant",
                "answer": result["answer"],
                "sources": result["sources"],
            }
        )
        request.session["chat_history"] = history
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "messages": history,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
