"""FastAPI wrapper around answer(), plus the single-page UI.

Phase 4 asks for a rate limit and a question-length cap before this goes
public — both are here, because "add it later" never happens.
"""

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import shutil
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from groq import APIStatusError, RateLimitError
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ytrag import config
from ytrag import documents
from ytrag.answer import answer as answer_question
from ytrag.answer import search_only
from ytrag.index import stats as index_stats

STATIC_DIR = Path(__file__).resolve().parent / "static"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the embedding model before accepting traffic.

    Without this the model loads lazily on the first question, so the first
    student to use it waits ~14 seconds staring at a spinner while every
    subsequent search takes one. Better to spend that time at startup, in the
    terminal, where a wait is expected and explained.
    """
    from ytrag.embed import get_embedder

    print("Loading embedding model (first run downloads it)...", flush=True)
    embedder = get_embedder()
    print(f"Ready: {embedder.name} ({embedder.dim}-dim)", flush=True)
    yield


app = FastAPI(title="YT Lecture RAG", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)


# A dict of deques is enough for one process on a free tier. Behind more than
# one worker this becomes per-worker, so move it to Redis before it matters.
_HITS: dict[str, deque] = defaultdict(deque)


def _rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _HITS[client]

    while window and now - window[0] > config.RATE_LIMIT_WINDOW_SECONDS:
        window.popleft()

    if len(window) >= config.RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=f"Slow down — max {config.RATE_LIMIT_REQUESTS} questions per "
            f"{config.RATE_LIMIT_WINDOW_SECONDS}s.",
        )
    window.append(now)


@app.get("/health")
def health():
    return {"status": "ok", "model": config.LLM_MODEL, "embed_model": config.EMBED_MODEL}


@app.get("/stats")
def stats():
    info = index_stats()
    info.pop("videos", None)
    return info


@app.post("/search")
def search(payload: AskRequest, request: Request):
    """The main endpoint. No LLM, so no quota, no latency, no hallucination.

    Rate limiting is deliberately not applied here — this costs nothing beyond
    one embedding and one vector query, so there is no reason to ration it.
    """
    return search_only(payload.question, top_k=payload.top_k)


@app.post("/ask")
def ask(payload: AskRequest, request: Request):
    _rate_limit(request)
    try:
        return answer_question(payload.question, top_k=payload.top_k)
    except RateLimitError as exc:
        # The LLM provider's own quota, not ours. Surfacing this as a 500 tells
        # the student nothing; they need to know it is temporary and whose
        # limit it is.
        raise HTTPException(
            status_code=429,
            detail="The language model's usage quota is exhausted. "
            "This is a provider limit, not a problem with your question — try again later.",
        )
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Language model error: {exc.status_code}")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/meta")
def meta():
    """Numbers the front page shows. Cheap: no embedding, no LLM."""
    from ytrag.transcribe import cached_video_ids, load_transcript

    ids = cached_video_ids()
    seconds = 0.0
    for vid in ids:
        data = load_transcript(vid)
        if data and data.get("segments"):
            seconds += data["segments"][-1]["end"]
    return {"lectures": len(ids), "hours": round(seconds / 3600, 1)}


class DocSearchRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=config.MAX_QUESTION_CHARS)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)
    filename: str | None = None


@app.post("/api/docs/upload")
async def upload_doc(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    import re
    from ytrag.config import DOCS_DIR
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", file.filename)
    dest = DOCS_DIR / safe_name
    try:
        with dest.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    try:
        pages = documents.index_pdf(safe_name)
        return {"filename": safe_name, "pages": pages, "status": "success"}
    except Exception as e:
        if dest.exists():
            dest.unlink()
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")


@app.post("/api/docs/search")
def search_docs(payload: DocSearchRequest):
    try:
        results = documents.search_documents(
            payload.question, top_k=payload.top_k, filename=payload.filename
        )
        return {"results": results, "query": payload.question}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/docs/ask")
def ask_docs(payload: DocSearchRequest):
    try:
        res = documents.answer_documents(payload.question, top_k=payload.top_k)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/docs/list")
def list_docs():
    try:
        return documents.list_documents()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/docs/{filename}")
def delete_doc(filename: str):
    try:
        documents.delete_document(filename)
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/docs/file/{filename}")
def get_doc_file(filename: str):
    import re
    from ytrag.config import DOCS_DIR
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", filename)
    path = DOCS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="application/pdf")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
