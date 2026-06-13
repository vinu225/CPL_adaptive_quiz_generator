"""
FastAPI application entry-point.

Single-endpoint design: upload a PDF → full RAG pipeline → quiz returned.
Also exposes adaptive feedback endpoints for difficulty scaling.
Serves a static frontend for interactive quiz taking.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.schemas.quiz import (
    AdaptiveState,
    AskRequest,
    AskResponse,
    Difficulty,
    PerformanceSubmission,
    QuizResponse,
)
from app.services.adaptive_engine import AdaptiveEngine
from app.services.chunker import chunk_pages, chunk_text
from app.services.llm_service import LLMService
from app.services.parser import extract_text, extract_text_with_pages
from app.services.retriever import HybridRetriever
from app.services.vector_store import VectorStore

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-28s | %(levelname)-5s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Service singletons (populated during lifespan) ───────────────────────────
vector_store: VectorStore | None = None
retriever: HybridRetriever | None = None
llm_service: LLMService | None = None
adaptive_engine: AdaptiveEngine | None = None

# ── In-memory session store (session_id → metadata) ─────────────────────────
session_store: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise heavy services once on startup, tear down on shutdown."""
    global vector_store, retriever, llm_service, adaptive_engine  # noqa: PLW0603

    logger.info("Starting up - initialising services ...")
    settings = get_settings()

    vector_store = VectorStore()
    retriever = HybridRetriever(vector_store)
    llm_service = LLMService()
    adaptive_engine = AdaptiveEngine()

    logger.info("All services ready (model=%s)", settings.GEMINI_MODEL)
    yield
    logger.info("Shutting down.")


# ── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Adaptive Quiz Generator - RAG Backend",
    description=(
        "Upload a PDF or text file and get an AI-generated quiz back instantly. "
        "Powered by hybrid search (Dense + BM25 + MMR) and Gemini."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS (wide-open for hackathon / local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files ─────────────────────────────────────────────────────────────
STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Global Exception Handler ────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    logger.exception("Unhandled exception on %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "type": type(exc).__name__},
    )


# ── Serve Frontend ──────────────────────────────────────────────────────────
from fastapi.responses import RedirectResponse

@app.get("/", tags=["system"])
async def root_redirect():
    """Redirect root to Swagger documentation."""
    return RedirectResponse(url="/docs")


# ── Health ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
async def health_check():
    """Liveness probe."""
    return {"status": "healthy"}


# ── Upload & Generate Quiz (single endpoint) ────────────────────────────────

@app.post("/upload", response_model=QuizResponse, tags=["quiz"])
async def upload_and_generate(
    file: UploadFile = File(..., description="PDF or text file to quiz on"),
    difficulty: Difficulty = Form(
        default=Difficulty.MEDIUM,
        description="Quiz difficulty: Easy, Medium, or Hard",
    ),
    num_questions: int = Form(
        default=5,
        ge=1,
        le=20,
        description="Number of questions to generate (1-20)",
    ),
    topic: Optional[str] = Form(
        default=None,
        description="Optional topic to focus questions on",
    ),
):
    """
    Upload a PDF/text file and get a generated quiz back in one step.

    **Full pipeline:**
    1. Extract text from the uploaded file (PDF or plain text)
    2. Chunk the text into overlapping segments
    3. Embed chunks and store in ChromaDB
    4. Run hybrid retrieval (Dense + BM25 -> RRF -> MMR)
    5. Generate quiz questions via Gemini

    Returns a complete quiz with multiple-choice questions, answers,
    and explanations -- all grounded in your uploaded content.
    """
    assert vector_store is not None
    assert retriever is not None
    assert llm_service is not None

    filename = file.filename or "unknown"
    allowed = (".pdf", ".txt", ".md", ".text")
    if not any(filename.lower().endswith(ext) for ext in allowed):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed)}",
        )

    # -- Step 1: Extract text (page-aware) -------------------------------------
    logger.info("Step 1/5: Extracting text from '%s'", filename)
    try:
        pages, warnings = await extract_text_with_pages(file)
    except Exception as exc:
        logger.exception("Text extraction failed for '%s'", filename)
        raise HTTPException(
            status_code=422,
            detail=f"Failed to extract text from the file: {exc}",
        )

    total_chars = sum(len(p.get("text", "")) for p in pages)
    logger.info(
        "Extraction result: %d pages, %d chars, %d warnings",
        len(pages), total_chars, len(warnings),
    )

    if not pages or total_chars < 30:
        raise HTTPException(
            status_code=422,
            detail=(
                "No extractable text found in the uploaded file. "
                "The PDF may be image-only (scanned). "
                f"Warnings: {'; '.join(warnings) if warnings else 'none'}"
            ),
        )

    # -- Enforce subscription page-limit check for PDFs -----------------------
    if filename.lower().endswith(".pdf") and len(pages) > 50:
        logger.warning("Upload blocked: '%s' has %d pages (>50 page limit)", filename, len(pages))
        raise HTTPException(
            status_code=402,
            detail="Subscription required: This PDF contains more than 50 pages. Please upgrade to our premium subscription plan to process large files.",
        )

    # -- Save file statically for frontend viewing ----------------------------
    try:
        file_path = STATIC_DIR / filename
        await file.seek(0)
        file_bytes = await file.read()
        file_path.write_bytes(file_bytes)
        logger.info("Saved file statically to %s", file_path)
    except Exception as exc:
        logger.error("Failed to write static copy of uploaded file: %s", exc)

    # -- Step 2: Chunk (page-aware) --------------------------------------------
    session_id = uuid.uuid4().hex[:12]
    settings = get_settings()
    chunks = chunk_pages(
        pages,
        session_id=session_id,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    if not chunks:
        raise HTTPException(status_code=422, detail="Text produced zero chunks.")
    logger.info("Step 2/5: Created %d chunks (session=%s)", len(chunks), session_id)

    # -- Step 3: Embed & store -------------------------------------------------
    logger.info("Step 3/5: Embedding and indexing chunks ...")
    vector_store.add_chunks(session_id, chunks)

    # -- Store session metadata for Q&A ----------------------------------------
    session_store[session_id] = {
        "filename": filename,
        "num_chunks": len(chunks),
        "num_pages": len(pages),
    }

    # -- Step 4: Hybrid retrieval ----------------------------------------------
    query = topic or "key concepts and important facts"
    logger.info("Step 4/5: Running hybrid retrieval (query='%s')", query)
    retrieved = retriever.retrieve(session_id=session_id, query=query)

    if not retrieved:
        raise HTTPException(
            status_code=422,
            detail="Retrieval returned no chunks. The document may be too short.",
        )

    # -- Step 5: Generate quiz via LLM ----------------------------------------
    logger.info(
        "Step 5/5: Generating %d %s questions via Gemini ...",
        num_questions, difficulty.value,
    )
    quiz = await llm_service.generate_quiz(
        context_chunks=retrieved,
        difficulty=difficulty,
        num_questions=num_questions,
        session_id=session_id,
        topic=topic,
        total_chunks_searched=len(chunks),
        filename=filename,
    )

    logger.info(
        "Quiz generated: file=%s, session=%s, questions=%d, warnings=%d",
        filename, session_id, len(quiz.questions), len(warnings),
    )

    return quiz


# ── Ask a Question (Q&A) ─────────────────────────────────────────────────────

@app.post("/ask", response_model=AskResponse, tags=["qa"])
async def ask_question(body: AskRequest):
    """
    Ask a question about an uploaded document and get an AI-generated answer
    with page number references.

    The session_id must correspond to a previously uploaded document.
    """
    assert vector_store is not None
    assert retriever is not None
    assert llm_service is not None

    if body.session_id not in session_store:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Session '{body.session_id}' not found. "
                "Please upload a document first."
            ),
        )

    # Step 1: Hybrid retrieval with the student's question
    logger.info(
        "Q&A retrieval for session %s: '%s'",
        body.session_id, body.question[:80],
    )
    retrieved = retriever.retrieve(
        session_id=body.session_id,
        query=body.question,
    )

    if not retrieved:
        raise HTTPException(
            status_code=422,
            detail="No relevant content found for your question.",
        )

    # Step 2: Generate answer via LLM
    logger.info("Generating Q&A answer (%d chunks) ...", len(retrieved))
    answer = await llm_service.answer_question(
        question=body.question,
        context_chunks=retrieved,
        session_id=body.session_id,
    )

    logger.info(
        "Q&A answered: session=%s, sources=%d",
        body.session_id, len(answer.sources),
    )
    return answer


# ── Performance Submission ───────────────────────────────────────────────────

@app.post("/quiz/submit", tags=["adaptive"])
async def submit_answer(body: PerformanceSubmission):
    """
    Submit a single answer for the adaptive engine.

    The engine updates rolling accuracy and may adjust the recommended
    difficulty for the next quiz.
    """
    assert adaptive_engine is not None

    state = adaptive_engine.submit_performance(body)
    return {
        "status": "recorded",
        "current_difficulty": state.current_difficulty.value,
        "recommended_difficulty": state.recommended_difficulty.value,
        "total_answered": state.total_answered,
    }


# ── Adaptive State ───────────────────────────────────────────────────────────

@app.get(
    "/quiz/adaptive-state/{session_id}",
    response_model=AdaptiveState,
    tags=["adaptive"],
)
async def get_adaptive_state(session_id: str):
    """Return the current adaptive learning state for a session."""
    assert adaptive_engine is not None
    return adaptive_engine.get_state(session_id)
